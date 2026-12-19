#pragma once

// Minimal compile-time stub for <cublasLt.h> paired with `cublas_stub/cublas_v2.h`.
// Used ONLY when the CUDA toolkit include path omits `cublasLt.h` (Windows CI redistrib).

#include "cublas_v2.h"

#ifdef __cplusplus
extern "C" {
#endif

struct cublasLtContext;
typedef struct cublasLtContext * cublasLtHandle_t;

static inline cublasStatus_t cublasLtCreate(cublasLtHandle_t * lightHandle) {
    if (lightHandle) { *lightHandle = NULL; }
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

static inline cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle) {
    (void) lightHandle;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

#ifdef __cplusplus
}
#endif
