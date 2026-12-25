// SPDX-License-Identifier: Apache-2.0
// Lazy `dlopen("libcudnn.so.9")` / `LoadLibraryA("cudnn64_9.dll")` C-API trampoline for
// NVIDIA `cudnn-frontend` v1.35.1 (`csrc/shims/cudnn_fe.cpp`).
//
// Keeps zero link-time `DT_NEEDED` dependency on `libcudnn` or `libnvrtc` and keeps every
// `cudnn*` / `nvrtc*` symbol hidden inside the sidecar shared library (`xs-257` Rule 7).

#include "export.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <glob.h>
#include <unistd.h>
#endif

#include <cuda_runtime.h>

#if !defined(_WIN32)
#pragma GCC visibility push(hidden)
#endif
#include <cudnn.h>
#include <nvrtc.h>
#if !defined(_WIN32)
#pragma GCC visibility pop
#endif

namespace strassen_cudnn_loader {
namespace {

struct LoaderState {
#ifdef _WIN32
    using LibHandle = HMODULE;
#else
    using LibHandle = void*;
#endif
    std::mutex mu;
    LibHandle libs[4] = {nullptr, nullptr, nullptr, nullptr};
    int num_libs = 0;
    LibHandle aux_libs[4] = {nullptr, nullptr, nullptr, nullptr};
    int num_aux_libs = 0;
    bool warned = false;
    bool graph_ready = false;
    size_t version = 0;

    void close_all_locked() {
        for (int i = 0; i < num_libs; ++i) {
            if (libs[i] != nullptr) {
#ifdef _WIN32
                FreeLibrary(libs[i]);
#else
                dlclose(libs[i]);
#endif
                libs[i] = nullptr;
            }
        }
        num_libs = 0;
        for (int i = num_aux_libs - 1; i >= 0; --i) {
            if (aux_libs[i] != nullptr) {
#ifdef _WIN32
                FreeLibrary(aux_libs[i]);
#else
                dlclose(aux_libs[i]);
#endif
                aux_libs[i] = nullptr;
            }
        }
        num_aux_libs = 0;
        version = 0;
        graph_ready = false;
    }

    void try_open(const char* name, bool altered_search = false) {
        if (num_libs >= 4 || name == nullptr || name[0] == '\0') return;
#ifdef _WIN32
        HMODULE h = altered_search
            ? LoadLibraryExA(name, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)
            : LoadLibraryA(name);
#else
        (void)altered_search;
        void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#endif
        if (h != nullptr) libs[num_libs++] = h;
    }

    void* find_sym(const char* name) const {
        for (int i = 0; i < num_libs; ++i) {
#ifdef _WIN32
            if (FARPROC p = GetProcAddress(libs[i], name)) return reinterpret_cast<void*>(p);
#else
            if (void* p = dlsym(libs[i], name)) return p;
#endif
        }
        return nullptr;
    }

    void load_locked() {
        // Short-circuit only once cuDNN 9 graph API is fully loaded; transient lookup failures
        // remain retryable on subsequent calls without permanently wedging the loader.
        if (graph_ready) return;
        close_all_locked();
#ifdef _WIN32
        HMODULE self_mod = nullptr;
        if (GetModuleHandleExA(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCSTR>(&LoaderState::anchor), &self_mod) && self_mod) {
            char buf[MAX_PATH] = {};
            const DWORD len = GetModuleFileNameA(self_mod, buf, MAX_PATH);
            if (len > 0 && len < MAX_PATH) {
                std::string p(buf, len);
                if (auto s = p.find_last_of("\\/"); s != std::string::npos) {
                    std::string d = p.substr(0, s);
                    try_open((d + "\\cudnn64_9.dll").c_str(), true);
                    if (num_libs > 0) {
                        try_open((d + "\\cudnn_graph64_9.dll").c_str(), true);
                        try_open((d + "\\cudnn_ops64_9.dll").c_str(), true);
                        try_open((d + "\\cudnn_cnn64_9.dll").c_str(), true);
                        // Opportunistically preload sibling NVRTC DLLs so `cudnn_graph64_9.dll`
                        // resolves them on driver-only hosts even if `d` is not on `PATH`.
                        auto preload_dir_pattern = [&](const char* pattern) {
                            WIN32_FIND_DATAA fdata{};
                            HANDLE hfind = FindFirstFileA((d + "\\" + pattern).c_str(), &fdata);
                            if (hfind == INVALID_HANDLE_VALUE) return;
                            do {
                                if ((fdata.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0 && num_aux_libs < 4) {
                                    if (HMODULE h = LoadLibraryExA((d + "\\" + fdata.cFileName).c_str(), nullptr,
                                                                   LOAD_WITH_ALTERED_SEARCH_PATH)) {
                                        aux_libs[num_aux_libs++] = h;
                                    }
                                }
                            } while (FindNextFileA(hfind, &fdata));
                            FindClose(hfind);
                        };
                        preload_dir_pattern("nvrtc-builtins64_*.dll");
                        preload_dir_pattern("nvrtc64_*.dll");
                    }
                }
            }
        }
        if (num_libs == 0) {
            for (const char* n : {"cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll"})
                try_open(n);
        }
#else
        auto try_dir = [&](const char* dir) {
            if (!dir || !dir[0] || num_libs > 0) return;
            std::string b(dir);
            while (!b.empty() && b.back() == '/') b.pop_back();
            if (b.empty()) return;
            try_open((b + "/libcudnn.so.9").c_str());
            if (num_libs > 0) {
                try_open((b + "/libcudnn_ops.so.9").c_str());
                try_open((b + "/libcudnn_graph.so.9").c_str());
                try_open((b + "/libcudnn_cnn.so.9").c_str());
                // NVRTC opens its builtins by name alone and has no search path of its own; one already open is found.
                glob_t builtins{};
                if (glob((b + "/libnvrtc-builtins.so.*").c_str(), 0, nullptr, &builtins) == 0) {
                    for (size_t i = 0; i < builtins.gl_pathc && num_aux_libs < 4; ++i) {
                        if (void* h = dlopen(builtins.gl_pathv[i], RTLD_LAZY | RTLD_LOCAL)) aux_libs[num_aux_libs++] = h;
                    }
                }
                globfree(&builtins);
            }
        };
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&LoaderState::anchor), &info) != 0 &&
            info.dli_fname && info.dli_fname[0]) {
            std::string p(info.dli_fname);
            // `abi.rs` opens Linux sidecars via `/proc/self/fd/<fd>` (zero-TOCTOU); resolve the
            // real on-disk sidecar path so sibling cuDNN and NVRTC libraries are found on
            // driver-only hosts even when `LD_LIBRARY_PATH` is unset.
            if (p.rfind("/proc/self/fd/", 0) == 0) {
                char resolved[4096];
                const ssize_t n = readlink(p.c_str(), resolved, sizeof(resolved) - 1);
                if (n > 0 && static_cast<size_t>(n) < sizeof(resolved)) {
                    resolved[n] = '\0';
                    p.assign(resolved, static_cast<size_t>(n));
                }
            }
            if (auto s = p.find_last_of('/'); s != std::string::npos)
                try_dir((s == 0 ? std::string("/") : p.substr(0, s)).c_str());
        }
        if (num_libs == 0) {
            try_open("libcudnn.so.9");
            if (num_libs > 0) {
                try_open("libcudnn_ops.so.9");
                try_open("libcudnn_graph.so.9");
                try_open("libcudnn_cnn.so.9");
            }
        }
        if (num_libs == 0) {
            for (const char* d : {"/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/local/cuda/lib64"}) {
                try_dir(d);
                if (num_libs > 0) break;
            }
        }
        if (num_libs == 0) {
            try_open("libcudnn.so");
            if (num_libs > 0) {
                try_open("libcudnn_graph.so.9");
                try_open("libcudnn_cnn.so.9");
                try_open("libcudnn_ops.so.9");
            }
        }
#endif
        if (num_libs == 0) {
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "[strassen_cudnn] WARNING: cuDNN 9 not found; falling back to Strassen kernels\n");
            }
            return;
        }
        auto get_ver = reinterpret_cast<size_t(CUDNNWINAPI*)()>(find_sym("cudnnGetVersion"));
        if (!get_ver || !find_sym("cudnnCreate") || !find_sym("cudnnDestroy") || !find_sym("cudnnSetStream")) {
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "[strassen_cudnn] WARNING: loaded cuDNN missing core symbols\n");
            }
            close_all_locked();
            return;
        }
        version = get_ver();
        if (version < 90000) {
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "[strassen_cudnn] WARNING: loaded cuDNN %zu < 90000\n", version);
            }
            close_all_locked();
            return;
        }
        graph_ready =
            find_sym("cudnnBackendCreateDescriptor") && find_sym("cudnnBackendDestroyDescriptor") &&
            find_sym("cudnnBackendSetAttribute") && find_sym("cudnnBackendGetAttribute") &&
            find_sym("cudnnBackendFinalize") && find_sym("cudnnBackendExecute");
        if (!graph_ready) {
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "[strassen_cudnn] WARNING: loaded cuDNN %zu missing backend graph API symbols\n", version);
            }
            close_all_locked();
        }
    }

    static void anchor() {}
};

LoaderState& loader() {
    static auto* s = new LoaderState();
    return *s;
}

template <typename Fn>
Fn resolve(const char* sym) {
    auto& l = loader();
    std::lock_guard<std::mutex> lk(l.mu);
    l.load_locked();
    return l.graph_ready ? reinterpret_cast<Fn>(l.find_sym(sym)) : nullptr;
}

}  // namespace

STRASSEN_EXPORT bool ensure_loaded() {
    auto& l = loader();
    std::lock_guard<std::mutex> lk(l.mu);
    l.load_locked();
    return l.graph_ready;
}

STRASSEN_EXPORT size_t loaded_version() {
    auto& l = loader();
    std::lock_guard<std::mutex> lk(l.mu);
    l.load_locked();
    return l.version;
}

}  // namespace strassen_cudnn_loader

#define STRASSEN_CUDNN_CALL(fn, ...)                                                                \
    do {                                                                                            \
        using Fn = decltype(&::fn);                                                                 \
        static std::atomic<Fn> cached{nullptr};                                                     \
        Fn pfn = cached.load(std::memory_order_acquire);                                            \
        if (!pfn) {                                                                                 \
            pfn = strassen_cudnn_loader::resolve<Fn>(#fn);                                          \
            if (pfn) cached.store(pfn, std::memory_order_release);                                  \
        }                                                                                           \
        return pfn ? pfn(__VA_ARGS__) : CUDNN_STATUS_NOT_INITIALIZED;                               \
    } while (0)

extern "C" {

STRASSEN_EXPORT size_t CUDNNWINAPI cudnnGetVersion(void) {
    using Fn = size_t(CUDNNWINAPI*)();
    static std::atomic<Fn> cached{nullptr};
    Fn pfn = cached.load(std::memory_order_acquire);
    if (!pfn) {
        pfn = strassen_cudnn_loader::resolve<Fn>("cudnnGetVersion");
        if (pfn) cached.store(pfn, std::memory_order_release);
    }
    return pfn ? pfn() : 0u;
}

STRASSEN_EXPORT const char* CUDNNWINAPI cudnnGetErrorString(cudnnStatus_t status) {
    using Fn = const char*(CUDNNWINAPI*)(cudnnStatus_t);
    static std::atomic<Fn> cached{nullptr};
    Fn pfn = cached.load(std::memory_order_acquire);
    if (!pfn) {
        pfn = strassen_cudnn_loader::resolve<Fn>("cudnnGetErrorString");
        if (pfn) cached.store(pfn, std::memory_order_release);
    }
    return pfn ? pfn(status) : "cuDNN 9 not loaded";
}

#if !defined(CUDNN_VERSION) || CUDNN_VERSION >= 90000
STRASSEN_EXPORT void CUDNNWINAPI cudnnGetLastErrorString(char* message, size_t max_size) {
    using Fn = void(CUDNNWINAPI*)(char*, size_t);
    static std::atomic<Fn> cached{nullptr};
    Fn pfn = cached.load(std::memory_order_acquire);
    if (!pfn) {
        pfn = strassen_cudnn_loader::resolve<Fn>("cudnnGetLastErrorString");
        if (pfn) cached.store(pfn, std::memory_order_release);
    }
    if (pfn) {
        pfn(message, max_size);
    } else if (message && max_size > 0) {
        message[0] = '\0';
    }
}
#endif

STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreate(cudnnHandle_t* handle) {
    STRASSEN_CUDNN_CALL(cudnnCreate, handle);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroy(cudnnHandle_t handle) {
    STRASSEN_CUDNN_CALL(cudnnDestroy, handle);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetStream(cudnnHandle_t handle, cudaStream_t stream) {
    STRASSEN_CUDNN_CALL(cudnnSetStream, handle, stream);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetStream(cudnnHandle_t handle, cudaStream_t* stream) {
    STRASSEN_CUDNN_CALL(cudnnGetStream, handle, stream);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendCreateDescriptor(
    cudnnBackendDescriptorType_t descriptorType, cudnnBackendDescriptor_t* descriptor) {
    STRASSEN_CUDNN_CALL(cudnnBackendCreateDescriptor, descriptorType, descriptor);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendDestroyDescriptor(cudnnBackendDescriptor_t descriptor) {
    STRASSEN_CUDNN_CALL(cudnnBackendDestroyDescriptor, descriptor);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendSetAttribute(
    cudnnBackendDescriptor_t descriptor, cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType, int64_t elementCount, const void* arrayOfElements) {
    STRASSEN_CUDNN_CALL(cudnnBackendSetAttribute, descriptor, attributeName, attributeType, elementCount, arrayOfElements);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendGetAttribute(
    cudnnBackendDescriptor_t const descriptor, cudnnBackendAttributeName_t attributeName,
    cudnnBackendAttributeType_t attributeType, int64_t requestedElementCount, int64_t* elementCount,
    void* arrayOfElements) {
    STRASSEN_CUDNN_CALL(cudnnBackendGetAttribute, descriptor, attributeName, attributeType, requestedElementCount, elementCount, arrayOfElements);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendFinalize(cudnnBackendDescriptor_t descriptor) {
    STRASSEN_CUDNN_CALL(cudnnBackendFinalize, descriptor);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendExecute(
    cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t variantPack) {
    STRASSEN_CUDNN_CALL(cudnnBackendExecute, handle, executionPlan, variantPack);
}
#if !defined(CUDNN_VERSION) || CUDNN_VERSION >= 90500
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendPopulateCudaGraph(
    cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t variantPack, cudaGraph_t graph) {
    STRASSEN_CUDNN_CALL(cudnnBackendPopulateCudaGraph, handle, executionPlan, variantPack, graph);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnBackendUpdateCudaGraph(
    cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t variantPack, cudaGraph_t graph) {
    STRASSEN_CUDNN_CALL(cudnnBackendUpdateCudaGraph, handle, executionPlan, variantPack, graph);
}
#endif
#if !defined(CUDNN_VERSION) || CUDNN_VERSION >= 92300
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnGetExecutionPlanWorkspaceSize(
    cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan, cudnnBackendDescriptor_t variantPack, size_t* ws) {
    STRASSEN_CUDNN_CALL(cudnnGetExecutionPlanWorkspaceSize, handle, executionPlan, variantPack, ws);
}
#endif
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnCreateFilterDescriptor(cudnnFilterDescriptor_t* filter) {
    STRASSEN_CUDNN_CALL(cudnnCreateFilterDescriptor, filter);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnDestroyFilterDescriptor(cudnnFilterDescriptor_t filter) {
    STRASSEN_CUDNN_CALL(cudnnDestroyFilterDescriptor, filter);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnSetFilterNdDescriptor(
    cudnnFilterDescriptor_t filter, cudnnDataType_t type, cudnnTensorFormat_t format, int nbDims, const int filterDimA[]) {
    STRASSEN_CUDNN_CALL(cudnnSetFilterNdDescriptor, filter, type, format, nbDims, filterDimA);
}
STRASSEN_EXPORT cudnnStatus_t CUDNNWINAPI cudnnReorderFilterAndBias(
    cudnnHandle_t handle, const cudnnFilterDescriptor_t filterDesc, cudnnReorderType_t reorderType,
    const void* filterData, void* reorderedFilterData, int reorderBias, const void* biasData, void* reorderedBiasData) {
    STRASSEN_CUDNN_CALL(cudnnReorderFilterAndBias, handle, filterDesc, reorderType, filterData, reorderedFilterData, reorderBias, biasData, reorderedBiasData);
}

// Hidden NVRTC stubs (`cr-412`): cudnn-frontend v1.35.1 unconditionally compiles its experimental
// `Sm100RmsNormSiluEngine` (only invoked under `HeurMode_t::OPENSOURCE`, which Strassen never
// requests), emitting direct calls to NVRTC symbols when `NV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING`
// is disabled. Defining hidden in-DSO stubs avoids linking ~100 MiB `libnvrtc` while satisfying
// `-Wl,-z,defs` on Linux and MSVC `LNK2019` on Windows.
STRASSEN_EXPORT const char* nvrtcGetErrorString(nvrtcResult /*result*/) {
    return "nvrtc disabled";
}
STRASSEN_EXPORT nvrtcResult nvrtcVersion(int* major, int* minor) {
    if (major) *major = 0;
    if (minor) *minor = 0;
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcCreateProgram(
    nvrtcProgram* prog, const char* /*src*/, const char* /*name*/, int /*numHeaders*/,
    const char* const* /*headers*/, const char* const* /*includeNames*/) {
    if (prog) *prog = nullptr;
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcDestroyProgram(nvrtcProgram* prog) {
    if (prog) *prog = nullptr;
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcCompileProgram(
    nvrtcProgram /*prog*/, int /*numOptions*/, const char* const* /*options*/) {
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcGetPTXSize(nvrtcProgram /*prog*/, size_t* ptxSizeRet) {
    if (ptxSizeRet) *ptxSizeRet = 0;
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcGetPTX(nvrtcProgram /*prog*/, char* /*ptx*/) {
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcGetCUBINSize(nvrtcProgram /*prog*/, size_t* cubinSizeRet) {
    if (cubinSizeRet) *cubinSizeRet = 0;
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcGetCUBIN(nvrtcProgram /*prog*/, char* /*cubin*/) {
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram /*prog*/, size_t* logSizeRet) {
    if (logSizeRet) *logSizeRet = 0;
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcGetProgramLog(nvrtcProgram /*prog*/, char* /*log*/) {
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcAddNameExpression(
    nvrtcProgram /*prog*/, const char* const /*name_expression*/) {
    return NVRTC_ERROR_INTERNAL_ERROR;
}
STRASSEN_EXPORT nvrtcResult nvrtcGetLoweredName(
    nvrtcProgram /*prog*/, const char* const /*name_expression*/, const char** lowered_name) {
    if (lowered_name) *lowered_name = nullptr;
    return NVRTC_ERROR_INTERNAL_ERROR;
}

}  // extern "C"
