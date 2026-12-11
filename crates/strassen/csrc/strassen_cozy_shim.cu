// SPDX-License-Identifier: Apache-2.0
// Thin C-ABI shim exporting `cozy-runtime/kernels/csrc/` C++ host launchers without
// nanobind, Python, or PyTorch headers. Compiled optionally by `scripts/build_sidecar.sh`
// and `scripts/build_sidecar.ps1` when `COZY_RUNTIME_DIR` or `COZY_RUNTIME_KERNELS` is supplied.

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "gemm/int8.h"

#ifdef STRASSEN_HAVE_SVDQ
#include "gemm/svdq.h"
#endif

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef STRASSEN_HAVE_CONV8
// Forward declarations for `extern "C"` entrypoints compiled from `conv/conv8.cu`.
// Declared with single-line `extern "C"` so the file keeps a single export block below.
extern "C" int cozy_conv8(
    const int8_t* x, const float* xs, const int8_t* w, const float* ws, const float* bias,
    const void* res, void* out, int n, int d, int h, int wd, int c, int k, int t, int r, int s,
    int pt, int pr, int ps, int z, int p, int q, bool ws_tap, bool half, int config,
    cudaStream_t stream);
extern "C" int cozy_conv8_quant(
    const void* x, const float* a, const float* b, int8_t* q, float* qs, int64_t voxels,
    int64_t per_n, bool silu, bool half, int sms, cudaStream_t stream);
#endif

#ifdef STRASSEN_HAVE_RMS_ROPE
// Forward declaration for `extern "C"` entrypoint compiled from `norm/rms_rope.cu`.
extern "C" void launch_rms_rope_kernel(
    const void* q, const void* k, const void* freqs, const void* q_scale, const void* k_scale,
    void* q_out, void* k_out, int64_t batch, int64_t dim1, int64_t dim2, int64_t head_dim,
    int64_t rot_dim, int64_t freqs_batch, int64_t freqs_dim1, int64_t freqs_dim2, int64_t q_s0,
    int64_t q_s1, int64_t q_s2, int64_t q_s3, int64_t k_s0, int64_t k_s1, int64_t k_s2,
    int64_t k_s3, int64_t qo_s0, int64_t qo_s1, int64_t qo_s2, int64_t qo_s3, int64_t ko_s0,
    int64_t ko_s1, int64_t ko_s2, int64_t ko_s3, int64_t f_s0, int64_t f_s1, int64_t f_s2,
    int64_t f_s3, int64_t f_s4, int64_t f_s5, int64_t qs_stride, int64_t ks_stride, float epsilon,
    int input_dtype_code, int freqs_dtype_code, int scale_dtype_code, bool has_k, bool split_half,
    cudaStream_t stream);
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

STRASSEN_EXPORT int strassen_rotate_quantize_prologue(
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

STRASSEN_EXPORT int strassen_fp8_quantize(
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

#ifndef STRASSEN_NO_MMA_SYNC_GEMM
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
#endif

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

STRASSEN_EXPORT int strassen_int8_gemv(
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

#ifdef STRASSEN_HAVE_FP8_GEMM
STRASSEN_EXPORT int strassen_fp8_gemm(
    const void* q,
    const void* w,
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
    cudaStream_t stream) {
    return static_cast<int>(cozy_int8::COZY_FAMILY::fp8_gemm(
        q, w, scales, w_scale, bias, out, ldo, out_half, m, n, k, sms, config, stream));
}
#endif

#ifdef STRASSEN_HAVE_TMA_GEMM
STRASSEN_EXPORT int strassen_int8_tma_gemm(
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
#if defined(COZY_TCGEN05)
    return static_cast<int>(cozy_int8::tcgen05::gemm(
        q, w, scales, w_scale, bias, out, ldo, out_half, m, n, k, sms, config, ws, stream));
#elif defined(COZY_WGMMA)
    return static_cast<int>(cozy_int8::wgmma::gemm(
        q, w, scales, w_scale, bias, out, ldo, out_half, m, n, k, sms, config, ws, stream));
#else
    (void)q;
    (void)w;
    (void)scales;
    (void)w_scale;
    (void)bias;
    (void)out;
    (void)ldo;
    (void)out_half;
    (void)m;
    (void)n;
    (void)k;
    (void)sms;
    (void)config;
    (void)ws;
    (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}
#endif

#ifdef STRASSEN_HAVE_SVDQ
STRASSEN_EXPORT int strassen_svdq_quantize(
    const void* x,
    bool x_half,
    const float* p,
    const float* g,
    const void* down,
    void* act,
    void* ascales,
    void* la,
    int m,
    int k,
    int r,
    cudaStream_t stream) {
    return static_cast<int>(cozy_svdq::quantize(
        x, x_half, p, g, down, act, ascales, la, m, k, r, stream));
}

STRASSEN_EXPORT int strassen_svdq_gemm(
    const void* act,
    const void* ascales,
    const void* w,
    const void* wscales,
    const float* gx,
    const float* gw,
    const float* c,
    const void* la,
    const void* up,
    const void* bias,
    void* out,
    bool out_half,
    int m,
    int n,
    int k,
    int r,
    cudaStream_t stream) {
    return static_cast<int>(cozy_svdq::gemm(
        act, ascales, w, wscales, gx, gw, c, la, up, bias, out, out_half, m, n, k, r, stream));
}
#endif

#ifdef STRASSEN_HAVE_W4A8
STRASSEN_EXPORT int strassen_w4a8_gemm(
    const int8_t* q,
    const uint8_t* w,
    const uint8_t* s,
    const float* codebook,
    const float* scales,
    const float* w_scale,
    const void* bias,
    void* out,
    bool out_half,
    int m,
    int n,
    int k,
    int config,
    cudaStream_t stream) {
    if (m < 1 || n < 8 || (n % 8) != 0 || k < 256 || (k % 256) != 0 || k > 32768 ||
        (reinterpret_cast<uintptr_t>(out) % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cozy_int8::w4a8_gemm(
        q, w, s, codebook, scales, w_scale, bias, out, out_half, m, n, k, config, stream));
}

STRASSEN_EXPORT int strassen_w4a8_unpack(
    const uint8_t* w,
    const uint8_t* s,
    const float* codebook,
    int8_t* out,
    int n,
    int k,
    int sms,
    cudaStream_t stream) {
    if (n < 8 || (n % 8) != 0 || k < 256 || (k % 256) != 0 || k > 32768 ||
        (reinterpret_cast<uintptr_t>(w) % 16) != 0 ||
        (reinterpret_cast<uintptr_t>(s) % 4) != 0 ||
        (reinterpret_cast<uintptr_t>(out) % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cozy_int8::w4a8_unpack(w, s, codebook, out, n, k, sms, stream));
}
#endif

#ifdef STRASSEN_HAVE_CONV8
STRASSEN_EXPORT int strassen_conv8(
    const int8_t* x,
    const float* xs,
    const int8_t* w,
    const float* ws,
    const float* bias,
    const void* res,
    void* out,
    int n,
    int d,
    int h,
    int wd,
    int c,
    int k,
    int t,
    int r,
    int s,
    int pt,
    int pr,
    int ps,
    int z,
    int p,
    int q,
    bool ws_tap,
    bool half,
    int config,
    cudaStream_t stream) {
    return cozy_conv8(
        x, xs, w, ws, bias, res, out, n, d, h, wd, c, k, t, r, s, pt, pr, ps, z, p, q, ws_tap,
        half, config, stream);
}

STRASSEN_EXPORT int strassen_conv8_quant(
    const void* x,
    const float* a,
    const float* b,
    int8_t* q,
    float* qs,
    int64_t voxels,
    int64_t per_n,
    bool silu,
    bool half,
    int sms,
    cudaStream_t stream) {
    return cozy_conv8_quant(x, a, b, q, qs, voxels, per_n, silu, half, sms, stream);
}
#endif

#ifdef STRASSEN_HAVE_RMS_ROPE
STRASSEN_EXPORT int strassen_rms_rope(
    const void* q,
    const void* k,
    const void* freqs,
    const void* q_scale,
    const void* k_scale,
    void* q_out,
    void* k_out,
    int64_t batch,
    int64_t dim1,
    int64_t dim2,
    int64_t head_dim,
    int64_t rot_dim,
    int64_t freqs_batch,
    int64_t freqs_dim1,
    int64_t freqs_dim2,
    int64_t q_s0,
    int64_t q_s1,
    int64_t q_s2,
    int64_t q_s3,
    int64_t k_s0,
    int64_t k_s1,
    int64_t k_s2,
    int64_t k_s3,
    int64_t qo_s0,
    int64_t qo_s1,
    int64_t qo_s2,
    int64_t qo_s3,
    int64_t ko_s0,
    int64_t ko_s1,
    int64_t ko_s2,
    int64_t ko_s3,
    int64_t f_s0,
    int64_t f_s1,
    int64_t f_s2,
    int64_t f_s3,
    int64_t f_s4,
    int64_t f_s5,
    int64_t qs_stride,
    int64_t ks_stride,
    float epsilon,
    int input_dtype_code,
    int freqs_dtype_code,
    int scale_dtype_code,
    bool has_k,
    bool split_half,
    cudaStream_t stream) {
    // Pre-validate dtype codes and head/rotary dimensions before entering `rms_rope.cu`,
    // whose `DISPATCH_*_DTYPE` / `CUDA_CHECK` macros may throw `std::runtime_error`.
    if ((input_dtype_code != 1 && input_dtype_code != 2) ||
        freqs_dtype_code < 0 || freqs_dtype_code > 2 ||
        scale_dtype_code < 0 || scale_dtype_code > 2 ||
        head_dim < 32 || (head_dim % 32) != 0 ||
        rot_dim <= 0 || rot_dim > head_dim || (rot_dim % 2) != 0 ||
        q == nullptr || freqs == nullptr || q_scale == nullptr || q_out == nullptr ||
        (has_k && (k == nullptr || k_scale == nullptr || k_out == nullptr))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    try {
        launch_rms_rope_kernel(
            q, k, freqs, q_scale, k_scale, q_out, k_out, batch, dim1, dim2, head_dim, rot_dim,
            freqs_batch, freqs_dim1, freqs_dim2, q_s0, q_s1, q_s2, q_s3, k_s0, k_s1, k_s2, k_s3,
            qo_s0, qo_s1, qo_s2, qo_s3, ko_s0, ko_s1, ko_s2, ko_s3, f_s0, f_s1, f_s2, f_s3, f_s4,
            f_s5, qs_stride, ks_stride, epsilon, input_dtype_code, freqs_dtype_code,
            scale_dtype_code, has_k, split_half, stream);
        return static_cast<int>(cudaGetLastError());
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}
#endif

}  // extern "C"
