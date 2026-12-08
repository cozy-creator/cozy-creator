// SPDX-License-Identifier: Apache-2.0
// Thin C-ABI shim exporting `cozy-runtime/kernels/csrc/` C++ host launchers without
// nanobind, Python, or PyTorch headers. Compiled optionally by `scripts/build_sidecar.sh`
// when `COZY_RUNTIME_DIR` is supplied.

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "gemm/int8.h"

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace {

struct FixedWorkspace {
    void* ptr;
    size_t capacity;
};

void* allocate_fixed_workspace(size_t bytes, void* context) {
    if (bytes == 0 || context == nullptr) {
        return nullptr;
    }
    auto* ws = static_cast<FixedWorkspace*>(context);
    return (ws->ptr != nullptr && bytes <= ws->capacity) ? ws->ptr : nullptr;
}

}  // namespace

extern "C" {

STRASSEN_EXPORT int cozy_int8_rotate_quantize(
    const void* x,
    bool x_half,
    int8_t* q,
    float* scales,
    int m,
    int k,
    const cozy_int8::Prologue* prologue,
    cudaStream_t stream) {
    const cozy_int8::Prologue empty{};
    return static_cast<int>(cozy_int8::rotate_quantize(
        x, x_half, q, scales, m, k, prologue != nullptr ? *prologue : empty, stream));
}

STRASSEN_EXPORT int cozy_fp8_quantize(
    const void* x,
    bool x_half,
    void* q,
    float* scales,
    int m,
    int k,
    const cozy_int8::Prologue* prologue,
    cudaStream_t stream) {
    const cozy_int8::Prologue empty{};
    return static_cast<int>(cozy_int8::fp8_quantize(
        x, x_half, q, scales, m, k, prologue != nullptr ? *prologue : empty, stream));
}

STRASSEN_EXPORT int cozy_int8_mma_sync_gemm(
    const int8_t* q,
    const int8_t* w,
    const float* scales,
    const float* w_scale,
    const void* bias,
    void* out,
    int64_t ldo,
    bool out_half,
    int m,
    int n,
    int k,
    int sms,
    int config,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    FixedWorkspace fixed{workspace, workspace_bytes};
    const cozy_int8::Workspace ws{&allocate_fixed_workspace, &fixed};
    return static_cast<int>(cozy_int8::mma_sync::gemm(
        q, w, scales, w_scale, bias, out, ldo, out_half, m, n, k, sms, config, ws, stream));
}

STRASSEN_EXPORT int cozy_int8_gemv(
    const void* x,
    bool x_half,
    const int8_t* w,
    const float* w_scale,
    const void* bias,
    void* out,
    bool out_half,
    int m,
    int n,
    int k,
    int sms,
    cudaStream_t stream) {
    return static_cast<int>(cozy_int8::gemv(
        x, x_half, w, w_scale, bias, out, out_half, m, n, k, sms, stream));
}

}  // extern "C"
