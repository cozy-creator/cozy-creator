// SPDX-License-Identifier: Apache-2.0
// Minimal fallback <nvrtc.h> used ONLY when the build host's CUDA toolkit omits `cuda_nvrtc`
// (e.g., Windows CI redistrib builds that skip the ~100 MiB NVRTC package).
//
// `cudnn-frontend` v1.35.1 unconditionally includes `<nvrtc.h>` from its experimental OSS engine
// (`experimental/nvrtc_shim.h`), which is only invoked under `HeurMode_t::OPENSOURCE` (never
// requested by Strassen). Hidden stubs in `cudnn_dlopen_trampoline.cpp` satisfy every NVRTC
// symbol at link time with zero `libnvrtc` / `nvrtc.lib` dependency.
//
// When the host CUDA toolkit provides `<nvrtc.h>` (e.g., Linux CUDA devel containers), CMake
// does NOT add this directory to the include path so the real NVIDIA `<nvrtc.h>` is used.

#ifndef __NVRTC_H__
#define __NVRTC_H__

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    NVRTC_SUCCESS = 0,
    NVRTC_ERROR_OUT_OF_MEMORY = 1,
    NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2,
    NVRTC_ERROR_INVALID_INPUT = 3,
    NVRTC_ERROR_INVALID_PROGRAM = 4,
    NVRTC_ERROR_INVALID_OPTION = 5,
    NVRTC_ERROR_COMPILATION = 6,
    NVRTC_ERROR_BUILTIN_OPERATION_FAILURE = 7,
    NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = 8,
    NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = 9,
    NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID = 10,
    NVRTC_ERROR_INTERNAL_ERROR = 11,
    NVRTC_ERROR_TIME_FILE_WRITE_FAILED = 12
} nvrtcResult;

typedef struct _nvrtcProgram* nvrtcProgram;

const char* nvrtcGetErrorString(nvrtcResult result);
nvrtcResult nvrtcVersion(int* major, int* minor);
nvrtcResult nvrtcCreateProgram(
    nvrtcProgram* prog,
    const char* src,
    const char* name,
    int numHeaders,
    const char* const* headers,
    const char* const* includeNames);
nvrtcResult nvrtcDestroyProgram(nvrtcProgram* prog);
nvrtcResult nvrtcCompileProgram(
    nvrtcProgram prog,
    int numOptions,
    const char* const* options);
nvrtcResult nvrtcGetPTXSize(nvrtcProgram prog, size_t* ptxSizeRet);
nvrtcResult nvrtcGetPTX(nvrtcProgram prog, char* ptx);
nvrtcResult nvrtcGetCUBINSize(nvrtcProgram prog, size_t* cubinSizeRet);
nvrtcResult nvrtcGetCUBIN(nvrtcProgram prog, char* cubin);
nvrtcResult nvrtcGetProgramLogSize(nvrtcProgram prog, size_t* logSizeRet);
nvrtcResult nvrtcGetProgramLog(nvrtcProgram prog, char* log);
nvrtcResult nvrtcAddNameExpression(nvrtcProgram prog, const char* const name_expression);
nvrtcResult nvrtcGetLoweredName(
    nvrtcProgram prog,
    const char* const name_expression,
    const char** lowered_name);

#ifdef __cplusplus
}
#endif

#endif /* __NVRTC_H__ */
