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
    KernelAttrEntry* next;

    KernelAttrEntry(const void* fn, int smem_bytes, int threads, int (*occ_out)[kMaxAttrDevices]) noexcept
        : func(fn),
          max_dynamic_smem_bytes(smem_bytes),
          block_threads(threads),
          occupancy_out(occ_out),
          configured_mask(0ull),
          next(nullptr) {}
};

void register_kernel_attr(KernelAttrEntry* entry) noexcept;
void init_registered_kernel_attrs_for_current_context() noexcept;
cudaError_t ensure_kernel_attrs_for_current_device(cudaStream_t stream, int* out_device = nullptr) noexcept;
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

std::atomic<KernelAttrEntry*> g_attr_head{nullptr};
std::atomic<uint64_t> g_configured_devices{0ull};
std::atomic<int> g_optin_smem[kMaxAttrDevices];

std::mutex& attr_init_mutex() {
    static std::mutex m;
    return m;
}

// Probe whether a CUDA context is already bound without loading `libcuda`/`nvcuda.dll` or creating
// a context on CPU-only hosts (`--check-sidecar-abi` / probes).
bool has_active_cuda_context() noexcept {
    using FnCuCtxGetCurrent = int (*)(void**);
#ifdef _WIN32
    HMODULE h = GetModuleHandleA("nvcuda.dll");
    if (h == nullptr) return false;
    auto fn = reinterpret_cast<FnCuCtxGetCurrent>(GetProcAddress(h, "cuCtxGetCurrent"));
    void* ctx = nullptr;
    return fn != nullptr && fn(&ctx) == 0 && ctx != nullptr;
#else
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (h == nullptr) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_NOLOAD);
    if (h == nullptr) return false;
    auto fn = reinterpret_cast<FnCuCtxGetCurrent>(dlsym(h, "cuCtxGetCurrent"));
    void* ctx = nullptr;
    const bool active = (fn != nullptr && fn(&ctx) == 0 && ctx != nullptr);
    dlclose(h);
    return active;
#endif
}

cudaError_t init_registered_kernel_attrs_for_device(int dev) {
    if (dev < 0 || dev >= kMaxAttrDevices) return cudaErrorInvalidDevice;
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(dev);
    if ((g_configured_devices.load(std::memory_order_acquire) & bit) != 0ull) return cudaSuccess;

    std::lock_guard<std::mutex> lock(attr_init_mutex());
    if ((g_configured_devices.load(std::memory_order_acquire) & bit) != 0ull) return cudaSuccess;

    int optin = 0;
    const cudaError_t optin_err =
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (optin_err != cudaSuccess) return optin_err;
    g_optin_smem[dev].store(optin, std::memory_order_release);

    for (KernelAttrEntry* e = g_attr_head.load(std::memory_order_acquire); e != nullptr; e = e->next) {
        if (e->func == nullptr || e->max_dynamic_smem_bytes > optin) continue;
        bool ok = true;
        if (e->max_dynamic_smem_bytes >= kDefaultDynamicSmemLimit) {
            if (cudaFuncSetAttribute(e->func, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     e->max_dynamic_smem_bytes) != cudaSuccess) {
                ok = false;
                (void)cudaGetLastError();
            }
        }
        if (ok && e->occupancy_out != nullptr && e->block_threads > 0) {
            int blocks = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                    &blocks, e->func, e->block_threads, static_cast<size_t>(e->max_dynamic_smem_bytes),
                    cudaOccupancyDisableCachingOverride) == cudaSuccess &&
                blocks > 0) {
                (*e->occupancy_out)[dev] = blocks;
            } else {
                ok = false;
                (void)cudaGetLastError();
            }
        }
        if (ok) e->configured_mask.fetch_or(bit, std::memory_order_release);
    }

    g_configured_devices.fetch_or(bit, std::memory_order_release);
    return cudaSuccess;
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
    if (!has_active_cuda_context()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    try {
        if (init_registered_kernel_attrs_for_device(dev) != cudaSuccess) (void)cudaGetLastError();
    } catch (...) {
        (void)cudaGetLastError();
    }
}

cudaError_t ensure_kernel_attrs_for_current_device(cudaStream_t stream, int* out_device) noexcept {
    int dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess) return dev_err;
    if (out_device != nullptr) *out_device = dev;
    if (dev < 0 || dev >= kMaxAttrDevices) return cudaErrorInvalidDevice;
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(dev);
    if ((g_configured_devices.load(std::memory_order_acquire) & bit) != 0ull) return cudaSuccess;

    // Cold fallback only for callers that loaded the sidecar before binding a CUDA context on
    // `dev`. Never mutate kernel attributes inside CUDA Graph capture.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return cudaErrorStreamCaptureUnsupported;
    }
    try {
        return init_registered_kernel_attrs_for_device(dev);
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
