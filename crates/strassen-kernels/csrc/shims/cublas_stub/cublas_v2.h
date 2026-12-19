#pragma once

// Minimal compile-time stub for <cublas_v2.h> used ONLY on toolchains (e.g. Windows CI
// CUDA redistrib) that omit the `libcublas` headers. Vendored `ggml-cuda` headers
// (`vendors/cuda.h`, `common.cuh`) include `<cublas_v2.h>` for the unused
// `ggml_backend_cuda_context::cublas_handle()` inline helper; Strassen never calls cuBLAS
// from `sk_ggml_cuda` and `verify_sidecar.cmake` forbids any cuBLAS linkage.

#include <cuda_runtime.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef CUBLAS_VER_MAJOR
#define CUBLAS_VER_MAJOR 12
#define CUBLAS_VER_MINOR 0
#endif

typedef enum {
    CUBLAS_STATUS_SUCCESS          = 0,
    CUBLAS_STATUS_NOT_INITIALIZED  = 1,
    CUBLAS_STATUS_ALLOC_FAILED     = 3,
    CUBLAS_STATUS_INVALID_VALUE    = 7,
    CUBLAS_STATUS_ARCH_MISMATCH    = 8,
    CUBLAS_STATUS_MAPPING_ERROR    = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR   = 14,
    CUBLAS_STATUS_NOT_SUPPORTED    = 15,
    CUBLAS_STATUS_LICENSE_ERROR    = 16
} cublasStatus_t;

typedef enum {
    CUBLAS_DEFAULT_MATH           = 0,
    CUBLAS_TENSOR_OP_MATH         = 1,
    CUBLAS_PEDANTIC_MATH          = 2,
    CUBLAS_TF32_TENSOR_OP_MATH    = 3
} cublasMath_t;

typedef enum {
    CUBLAS_COMPUTE_16F = 64,
    CUBLAS_COMPUTE_32F = 68
} cublasComputeType_t;

struct cublasContext;
typedef struct cublasContext * cublasHandle_t;

static inline const char * cublasGetStatusString(cublasStatus_t status) {
    return (status == CUBLAS_STATUS_SUCCESS) ? "CUBLAS_STATUS_SUCCESS" : "CUBLAS_STATUS_NOT_SUPPORTED";
}

static inline cublasStatus_t cublasCreate(cublasHandle_t * handle) {
    if (handle) { *handle = NULL; }
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

static inline cublasStatus_t cublasDestroy(cublasHandle_t handle) {
    (void) handle;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

static inline cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
    (void) handle;
    (void) mode;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

static inline cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t streamId) {
    (void) handle;
    (void) streamId;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

static inline cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void * workspace, size_t workspaceSizeInBytes) {
    (void) handle;
    (void) workspace;
    (void) workspaceSizeInBytes;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

#ifdef __cplusplus
}
#endif
