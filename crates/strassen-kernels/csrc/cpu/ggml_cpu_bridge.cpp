// SPDX-License-Identifier: Apache-2.0
//
// Gated MLPs by ggml-cpu. ggml ends the process when an assertion fails, so everything it would assert is checked here.
#include "strassen_kernels_cpu.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

#include "ggml-cpu.h"
#include "ggml.h"

struct StrassenCpuPool {
    ggml_threadpool* threads = nullptr;
    int32_t count = 0;
    std::vector<uint8_t> graph, work;
    std::vector<float> between;
};

namespace {

constexpr int64_t kMost = 1 << 24;
constexpr size_t kTensors = 10, kNodes = 5;

struct ContextFree {
    void operator()(ggml_context* ctx) const { ggml_free(ctx); }
};

const char* refuses(const StrassenCpuMatrix& m, int64_t inputs, int64_t outputs) {
    switch (m.type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            break;
        default:
            return "has a type the processor's kernels don't take";
    }
    const auto type = static_cast<ggml_type>(m.type);
    if (inputs % ggml_blck_size(type) != 0) return "has rows that don't end with a block of its type";
    if (!m.data || m.bytes != ggml_row_size(type, inputs) * static_cast<uint64_t>(outputs)) return "has the wrong size";
    return nullptr;
}

const char* refuses(const StrassenCpuGatedMlp& mlp, const char** part) {
    *part = "the MLP";
    for (const int64_t n : {mlp.dim, mlp.hidden, mlp.rows}) {
        if (n < 1 || n > kMost) return "has a size out of range";
    }
    if (!mlp.x || !mlp.out) return "has no input or output";
    *part = "gate";
    if (const char* why = refuses(mlp.gate, mlp.dim, mlp.hidden)) return why;
    *part = "up";
    if (const char* why = refuses(mlp.up, mlp.dim, mlp.hidden)) return why;
    *part = "down";
    return refuses(mlp.down, mlp.hidden, mlp.dim);
}

int32_t fail(char* error, uint64_t len, uint64_t at, const char* part, const char* why) {
    if (error && len) std::snprintf(error, len, "MLP %llu: %s %s", static_cast<unsigned long long>(at), part, why);
    return -1;
}

StrassenCpuPool* pool_new(int32_t threads, const int32_t* cpus) {
    if (threads < 1 || threads > GGML_MAX_N_THREADS) return nullptr;
    auto params = ggml_threadpool_params_default(threads);
    params.poll = 100;
    params.paused = true;
    for (int32_t i = 0; cpus && i < threads; i++) {
        if (cpus[i] < 0 || cpus[i] >= GGML_MAX_N_THREADS) return nullptr;
        params.cpumask[cpus[i]] = true;
        params.strict_cpu = true;
    }
    auto pool = std::unique_ptr<StrassenCpuPool>(new (std::nothrow) StrassenCpuPool);
    if (!pool) return nullptr;
    pool->threads = ggml_threadpool_new(&params);
    pool->count = threads;
    return pool->threads ? pool.release() : nullptr;
}

void pool_free(StrassenCpuPool* pool) {
    if (pool) ggml_threadpool_free(pool->threads);
    delete pool;
}

void pool_pause(StrassenCpuPool* pool) {
    if (pool) ggml_threadpool_pause(pool->threads);
}

int32_t compute(StrassenCpuPool& pool, const StrassenCpuGatedMlp* mlps, uint64_t count, char* error, uint64_t len) {
    size_t between = 0;
    for (uint64_t i = 0; i < count; i++) {
        const char* part = nullptr;
        if (const char* why = refuses(mlps[i], &part)) return fail(error, len, i, part, why);
        between += 2 * static_cast<size_t>(mlps[i].hidden * mlps[i].rows);
    }
    const size_t nodes = count * kNodes;
    pool.graph.resize(count * kTensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false));
    pool.between.resize(between);

    const std::unique_ptr<ggml_context, ContextFree> ctx(ggml_init({pool.graph.size(), pool.graph.data(), true}));
    if (!ctx) return fail(error, len, 0, "ggml", "gave no context");
    ggml_cgraph* graph = ggml_new_graph_custom(ctx.get(), nodes, false);
    float* next = pool.between.data();
    for (uint64_t i = 0; i < count; i++) {
        const auto& mlp = mlps[i];
        const auto held = [&](const StrassenCpuMatrix& m, int64_t inputs, int64_t outputs) {
            ggml_tensor* t = ggml_new_tensor_2d(ctx.get(), static_cast<ggml_type>(m.type), inputs, outputs);
            t->data = const_cast<void*>(m.data);
            return t;
        };
        const auto product = [&](ggml_tensor* weight, ggml_tensor* in, float* to) {
            ggml_tensor* t = ggml_mul_mat(ctx.get(), weight, in);
            t->data = to;
            return t;
        };
        ggml_tensor* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, mlp.dim, mlp.rows);
        x->data = const_cast<float*>(mlp.x);
        const size_t half = static_cast<size_t>(mlp.hidden * mlp.rows);
        ggml_tensor* gate = product(held(mlp.gate, mlp.dim, mlp.hidden), x, next);
        ggml_tensor* up = product(held(mlp.up, mlp.dim, mlp.hidden), x, next + half);
        next += 2 * half;
        ggml_tensor* gated = ggml_mul_inplace(ctx.get(), ggml_silu_inplace(ctx.get(), gate), up);
        ggml_build_forward_expand(graph, product(held(mlp.down, mlp.hidden, mlp.dim), gated, mlp.out));
    }

    ggml_cplan plan = ggml_graph_plan(graph, pool.count, pool.threads);
    if (pool.work.size() < plan.work_size) pool.work.resize(plan.work_size);
    plan.work_data = pool.work.data();
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) return fail(error, len, 0, "ggml", "couldn't compute it");
    return 0;
}

int32_t gated_mlps(StrassenCpuPool* pool, const StrassenCpuGatedMlp* mlps, uint64_t count, char* error, uint64_t len) {
    if (count == 0) return 0;
    if (!pool || !mlps || count > 1 << 16) return fail(error, len, 0, "the call", "has no pool or MLPs, or too many");
    try {
        return compute(*pool, mlps, count, error, len);
    } catch (const std::bad_alloc&) {
        return fail(error, len, 0, "its scratch", "didn't fit into RAM");
    }
}

}  // namespace

extern "C" KERNEL_TABLE_EXPORT const StrassenCpuKernels* strassen_cpu_kernels(void) {
    static const StrassenCpuKernels kernels = {
        STRASSEN_CPU_ABI_VERSION, sizeof(StrassenCpuKernels), pool_new, pool_free, pool_pause, gated_mlps};
    return &kernels;
}
