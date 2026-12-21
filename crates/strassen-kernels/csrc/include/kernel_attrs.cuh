// SPDX-License-Identifier: Apache-2.0
// One-time module-load CUDA kernel attribute & occupancy registration (`05 P0.39`).
//
// Each CUDA TU whose `__global__` kernels need dynamic shared memory >= 48 KiB or precomputed
// occupancy declares a static `KernelAttrRegistrar`. During `dlopen`/`LoadLibrary`, constructors
// perform ONLY lock-free host-RAM list registration — zero CUDA calls in `.init_array` or Windows
// `DllMain` (avoiding loader-lock deadlocks and NVCC `__cudaRegisterAll` TU ordering hazards).
// `kernel_table()` then runs `init_registered_kernel_attrs_for_current_context()` once per device
// when a CUDA context is already active; steady-state launches do a single atomic bit-test with
// zero `cudaFuncSetAttribute` calls and refuse attribute mutation inside CUDA Graph capture.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strassen::kernels {

constexpr int kMaxAttrDevices = 64;
constexpr int kDefaultDynamicSmemLimit = 48 << 10;

struct KernelAttrEntry {
    const void* func;
    int max_dynamic_smem_bytes;
    int block_threads;
    int (*occupancy_out)[kMaxAttrDevices];
    std::atomic<uint64_t> configured_mask;
    std::atomic<uint64_t> ready_ctx_token[kMaxAttrDevices];
    std::atomic<uint64_t> failed_ctx_token[kMaxAttrDevices];
    std::atomic<int> last_error[kMaxAttrDevices];
    KernelAttrEntry* next;

    KernelAttrEntry(const void* fn, int smem_bytes, int threads, int (*occ_out)[kMaxAttrDevices]) noexcept
        : func(fn),
          max_dynamic_smem_bytes(smem_bytes),
          block_threads(threads),
          occupancy_out(occ_out),
          configured_mask(0ull),
          next(nullptr) {
        for (int i = 0; i < kMaxAttrDevices; ++i) {
            ready_ctx_token[i].store(0ull, std::memory_order_relaxed);
            failed_ctx_token[i].store(0ull, std::memory_order_relaxed);
            last_error[i].store(static_cast<int>(cudaSuccess), std::memory_order_relaxed);
        }
    }
};

struct KernelAttrRegistrar;

void register_kernel_attr(KernelAttrEntry* entry) noexcept;
void init_registered_kernel_attrs_for_current_context() noexcept;
cudaError_t ensure_kernel_attrs_for_current_device(
    KernelAttrRegistrar& registrar, cudaStream_t stream, int* out_device = nullptr) noexcept;
int device_max_optin_smem(int device) noexcept;

struct KernelAttrRegistrar {
    KernelAttrEntry entry;

    KernelAttrRegistrar(const void* func, int max_dynamic_smem_bytes, int block_threads = 0,
                        int (*occupancy_out)[kMaxAttrDevices] = nullptr) noexcept
        : entry(func, max_dynamic_smem_bytes, block_threads, occupancy_out) {
        register_kernel_attr(&entry);
    }

    // Checks per-device configuration and ODR-uses template static registrars at module load.
    bool is_configured(int device) const noexcept {
        if (device < 0 || device >= kMaxAttrDevices) return false;
        const uint64_t bit = uint64_t{1} << static_cast<unsigned>(device);
        return (entry.configured_mask.load(std::memory_order_acquire) & bit) != 0ull;
    }
};

}  // namespace strassen::kernels

#ifdef STRASSEN_KERNEL_ATTRS_IMPL

#include <mutex>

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
#endif

namespace strassen::kernels {
namespace {

constexpr uint64_t kUnconfiguredCtxToken = 0ull;
constexpr uint64_t kNoDriverCtxToken = ~uint64_t{0};

using FnCuCtxGetCurrent = int (*)(void**);
using FnCuCtxGetId = int (*)(void*, unsigned long long*);

std::atomic<KernelAttrEntry*> g_attr_head{nullptr};
std::atomic<uint64_t> g_device_init_ctx_token[kMaxAttrDevices];
uint64_t g_active_ctx_token[kMaxAttrDevices];  // guarded by attr_init_mutex()
std::atomic<int> g_optin_smem[kMaxAttrDevices];
std::atomic<FnCuCtxGetCurrent> g_cu_ctx_get_current{nullptr};
std::atomic<FnCuCtxGetId> g_cu_ctx_get_id{nullptr};

std::mutex& attr_init_mutex() {
    static std::mutex m;
    return m;
}

std::mutex& driver_probe_mutex() {
    static std::mutex m;
    return m;
}

// Probe the active CUDA context identity without loading `libcuda`/`nvcuda.dll` or creating a
// context on CPU-only hosts (`--check-sidecar-abi` / probes). Uses CUDA 12+ `cuCtxGetId` when
// available (monotonic per-process context ID that changes across `cudaDeviceReset()` / context
// recreation even if the `CUcontext` pointer address is reused), falling back to the context
// pointer on older drivers.
uint64_t probe_cuda_context_token(bool* out_driver_loaded) noexcept {
    FnCuCtxGetCurrent get_current = g_cu_ctx_get_current.load(std::memory_order_acquire);
    FnCuCtxGetId get_id = g_cu_ctx_get_id.load(std::memory_order_relaxed);
    if (get_current == nullptr) {
        try {
            std::lock_guard<std::mutex> lock(driver_probe_mutex());
            get_current = g_cu_ctx_get_current.load(std::memory_order_acquire);
            get_id = g_cu_ctx_get_id.load(std::memory_order_relaxed);
            if (get_current == nullptr) {
#ifdef _WIN32
                HMODULE h = GetModuleHandleA("nvcuda.dll");
                if (h != nullptr) {
                    get_current = reinterpret_cast<FnCuCtxGetCurrent>(
                        GetProcAddress(h, "cuCtxGetCurrent"));
                    get_id = reinterpret_cast<FnCuCtxGetId>(GetProcAddress(h, "cuCtxGetId"));
                }
#else
                void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
                if (h == nullptr) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_NOLOAD);
                if (h != nullptr) {
                    get_current =
                        reinterpret_cast<FnCuCtxGetCurrent>(dlsym(h, "cuCtxGetCurrent"));
                    get_id = reinterpret_cast<FnCuCtxGetId>(dlsym(h, "cuCtxGetId"));
                    dlclose(h);
                }
#endif
                if (get_current != nullptr) {
                    g_cu_ctx_get_id.store(get_id, std::memory_order_relaxed);
                    g_cu_ctx_get_current.store(get_current, std::memory_order_release);
                }
            }
        } catch (...) {
            if (out_driver_loaded != nullptr) *out_driver_loaded = false;
            return kUnconfiguredCtxToken;
        }
    }
    if (get_current == nullptr) {
        if (out_driver_loaded != nullptr) *out_driver_loaded = false;
        return kUnconfiguredCtxToken;
    }
    if (out_driver_loaded != nullptr) *out_driver_loaded = true;
    void* ctx = nullptr;
    if (get_current(&ctx) != 0 || ctx == nullptr) {
        return kUnconfiguredCtxToken;
    }
    if (get_id != nullptr) {
        unsigned long long ctx_id = 0;
        if (get_id(ctx, &ctx_id) == 0 && ctx_id != 0ull && ctx_id != kNoDriverCtxToken) {
            return static_cast<uint64_t>(ctx_id);
        }
    }
    const uint64_t ptr_token = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx));
    return (ptr_token != kUnconfiguredCtxToken && ptr_token != kNoDriverCtxToken)
               ? ptr_token
               : uint64_t{1};
}

cudaError_t configure_entry_locked(KernelAttrEntry* e, int dev, uint64_t bit, int optin) noexcept {
    if (e->func == nullptr || e->max_dynamic_smem_bytes > optin) {
        e->configured_mask.fetch_and(~bit, std::memory_order_release);
        return cudaSuccess;
    }
    if ((e->configured_mask.load(std::memory_order_acquire) & bit) != 0ull) return cudaSuccess;
    if (e->max_dynamic_smem_bytes >= kDefaultDynamicSmemLimit) {
        const cudaError_t attr_err = cudaFuncSetAttribute(
            e->func, cudaFuncAttributeMaxDynamicSharedMemorySize, e->max_dynamic_smem_bytes);
        if (attr_err != cudaSuccess) { (void)cudaGetLastError(); return attr_err; }
    }
    if (e->occupancy_out != nullptr && e->block_threads > 0) {
        int blocks = 0;
        const cudaError_t occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            &blocks, e->func, e->block_threads, static_cast<size_t>(e->max_dynamic_smem_bytes),
            cudaOccupancyDisableCachingOverride);
        if (occ_err != cudaSuccess || blocks <= 0) {
            (void)cudaGetLastError();
            return occ_err != cudaSuccess ? occ_err : cudaErrorInvalidConfiguration;
        }
        (*e->occupancy_out)[dev] = blocks;
    }
    e->configured_mask.fetch_or(bit, std::memory_order_release);
    return cudaSuccess;
}

void publish_entry_locked(KernelAttrEntry* e, int dev, uint64_t tok, cudaError_t err) noexcept {
    if (tok == kUnconfiguredCtxToken) return;
    if (err == cudaSuccess) {
        e->ready_ctx_token[dev].store(tok, std::memory_order_release);
        e->failed_ctx_token[dev].store(kUnconfiguredCtxToken, std::memory_order_relaxed);
    } else {
        e->last_error[dev].store(static_cast<int>(err), std::memory_order_relaxed);
        e->ready_ctx_token[dev].store(kUnconfiguredCtxToken, std::memory_order_relaxed);
        e->failed_ctx_token[dev].store(tok, std::memory_order_release);
    }
}

cudaError_t init_registered_kernel_attrs_for_device(int dev, KernelAttrEntry* target = nullptr) {
    if (dev < 0 || dev >= kMaxAttrDevices) return cudaErrorInvalidDevice;
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(dev);

    std::lock_guard<std::mutex> lock(attr_init_mutex());

    bool driver_loaded = false;
    const uint64_t pre_ctx_token = probe_cuda_context_token(&driver_loaded);
    const uint64_t pre_expected = driver_loaded ? pre_ctx_token : kNoDriverCtxToken;
    if (target != nullptr && pre_expected != kUnconfiguredCtxToken &&
        target->ready_ctx_token[dev].load(std::memory_order_acquire) == pre_expected) {
        return cudaSuccess;
    }

    // If `dev` was previously configured (fully or partially) for a different CUDA context, or
    // after a context reset where no context is bound yet, clear per-device and per-entry
    // readiness bits so every eligible kernel is reconfigured on the recreated context.
    if (g_active_ctx_token[dev] != kUnconfiguredCtxToken &&
        (pre_expected == kUnconfiguredCtxToken || g_active_ctx_token[dev] != pre_expected)) {
        g_device_init_ctx_token[dev].store(kUnconfiguredCtxToken, std::memory_order_release);
        g_optin_smem[dev].store(0, std::memory_order_release);
        for (KernelAttrEntry* e = g_attr_head.load(std::memory_order_acquire);
             e != nullptr; e = e->next) {
            e->ready_ctx_token[dev].store(kUnconfiguredCtxToken, std::memory_order_release);
            e->failed_ctx_token[dev].store(kUnconfiguredCtxToken, std::memory_order_release);
            e->last_error[dev].store(static_cast<int>(cudaSuccess), std::memory_order_relaxed);
            e->configured_mask.fetch_and(~bit, std::memory_order_acq_rel);
            if (e->occupancy_out != nullptr) (*e->occupancy_out)[dev] = 0;
        }
        g_active_ctx_token[dev] = kUnconfiguredCtxToken;
    }

    if (pre_expected != kUnconfiguredCtxToken &&
        g_device_init_ctx_token[dev].load(std::memory_order_acquire) == pre_expected) {
        if (target == nullptr) return cudaSuccess;
        const cudaError_t err =
            configure_entry_locked(target, dev, bit, g_optin_smem[dev].load(std::memory_order_acquire));
        publish_entry_locked(target, dev, pre_expected, err);
        return err;
    }

    int optin = 0;
    const cudaError_t optin_err =
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (optin_err != cudaSuccess) return optin_err;
    g_optin_smem[dev].store(optin, std::memory_order_release);

    KernelAttrEntry* const head = g_attr_head.load(std::memory_order_acquire);
    cudaError_t first_err = cudaSuccess, target_err = cudaSuccess;
    for (KernelAttrEntry* e = head; e != nullptr; e = e->next) {
        const cudaError_t err = configure_entry_locked(e, dev, bit, optin);
        e->last_error[dev].store(static_cast<int>(err), std::memory_order_relaxed);
        if (err != cudaSuccess && first_err == cudaSuccess) first_err = err;
        if (e == target) target_err = err;
    }

    // Re-probe after runtime calls (which may lazily create a primary context after reset).
    bool post_driver_loaded = false;
    const uint64_t post_ctx_token = probe_cuda_context_token(&post_driver_loaded);
    const uint64_t post_token = post_driver_loaded ? post_ctx_token : kNoDriverCtxToken;
    if (post_token != kUnconfiguredCtxToken) {
        g_active_ctx_token[dev] = post_token;
        for (KernelAttrEntry* e = head; e != nullptr; e = e->next) {
            publish_entry_locked(
                e, dev, post_token,
                static_cast<cudaError_t>(e->last_error[dev].load(std::memory_order_relaxed)));
        }
        g_device_init_ctx_token[dev].store(post_token, std::memory_order_release);
    }

    return target != nullptr ? target_err : first_err;
}

}  // namespace

void register_kernel_attr(KernelAttrEntry* entry) noexcept {
    if (entry == nullptr) return;
    KernelAttrEntry* old = g_attr_head.load(std::memory_order_relaxed);
    do {
        entry->next = old;
    } while (!g_attr_head.compare_exchange_weak(
        old, entry, std::memory_order_release, std::memory_order_relaxed));
}

void init_registered_kernel_attrs_for_current_context() noexcept {
    if (probe_cuda_context_token(nullptr) == kUnconfiguredCtxToken) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(nullptr, &cap_status);
    if (cap_err != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        (void)cudaGetLastError();
        return;
    }
    try {
        if (init_registered_kernel_attrs_for_device(dev) != cudaSuccess) (void)cudaGetLastError();
    } catch (...) {
        (void)cudaGetLastError();
    }
}

cudaError_t ensure_kernel_attrs_for_current_device(
    KernelAttrRegistrar& registrar, cudaStream_t stream, int* out_device) noexcept {
    int dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess) return dev_err;
    if (out_device != nullptr) *out_device = dev;
    if (dev < 0 || dev >= kMaxAttrDevices) return cudaErrorInvalidDevice;

    KernelAttrEntry& entry = registrar.entry;
    bool driver_loaded = false;
    const uint64_t ctx_token = probe_cuda_context_token(&driver_loaded);
    const uint64_t expected_token = driver_loaded ? ctx_token : kNoDriverCtxToken;
    if (expected_token != kUnconfiguredCtxToken &&
        entry.ready_ctx_token[dev].load(std::memory_order_acquire) == expected_token) {
        return cudaSuccess;
    }

    // Cold fallback (or post-context-recreation setup) for callers that loaded the sidecar
    // before binding a CUDA context on `dev` or recreated the context. Never mutate kernel
    // attributes when stream capture is active or when capture status cannot be determined.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err != cudaSuccess) {
        return cap_err;
    }
    if (cap_status != cudaStreamCaptureStatusNone) {
        if (expected_token != kUnconfiguredCtxToken &&
            entry.failed_ctx_token[dev].load(std::memory_order_acquire) == expected_token) {
            const auto err = static_cast<cudaError_t>(
                entry.last_error[dev].load(std::memory_order_relaxed));
            return err != cudaSuccess ? err : cudaErrorUnknown;
        }
        return cudaErrorStreamCaptureUnsupported;
    }
    try {
        return init_registered_kernel_attrs_for_device(dev, &entry);
    } catch (...) {
        return cudaErrorUnknown;
    }
}

int device_max_optin_smem(int device) noexcept {
    if (device < 0 || device >= kMaxAttrDevices) return 0;
    return g_optin_smem[device].load(std::memory_order_acquire);
}

}  // namespace strassen::kernels

#endif  // STRASSEN_KERNEL_ATTRS_IMPL
