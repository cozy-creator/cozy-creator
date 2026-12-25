// SPDX-License-Identifier: Apache-2.0
// Launches that may start before the previous kernel has ended (sm_90 and later, `cr-522`).
//
// The runtime says with `strassen_stream_tail` what stands last on the stream. Only right after a
// kernel of this library does a launch made here carry `cudaLaunchAttributeProgrammaticStreamSerialization`.
// (Three launchers of CUTLASS products always set it themselves: `ATTRIBUTE_SET_IN` in the check.)
// A kernel launched here
//   - calls `wait_for_previous_kernel()` before its first global read or write, on every path,
//   - waits in at least one thread of every launch: the kernel after it waits only for this one, so this one
//     must not end while the kernel before it still runs,
//   - takes its pointers as `STRASSEN_RESTRICT`: `__restrict__` lets the compiler move a read above the wait,
//   - is in `EARLY_START_KERNELS` (`codegen/src/early_start.rs`): every kernel build reads its machine code.
// An export that launches here puts nothing but kernels on the stream.
#pragma once

#include <cuda_runtime.h>

#include "strassen_kernels_abi.h"

#ifndef STRASSEN_SM
#error "STRASSEN_SM (the card generation this library is built for) is not defined"
#endif

// by STRASSEN_SM and not __CUDA_ARCH__: the host's view of a kernel must have the same parameters
#if STRASSEN_SM >= 90
#define STRASSEN_RESTRICT
#else
#define STRASSEN_RESTRICT __restrict__
#endif

namespace strassen {

inline int& stream_tail() noexcept {
    static thread_local int tail = STRASSEN_TAIL_UNKNOWN;
    return tail;
}

// Whether the kernel launched next may start early. That kernel then stands last on the stream.
inline bool next_kernel_may_start_early() noexcept {
    int& tail = stream_tail();
    if (tail == STRASSEN_TAIL_UNKNOWN) {
        return false;
    }
    const bool after_kernel = tail == STRASSEN_TAIL_KERNEL;
    tail = STRASSEN_TAIL_KERNEL;
    return after_kernel && STRASSEN_SM >= 90;
}

template <typename... Params, typename... Args>
int launch(void (*kernel)(Params...), unsigned int blocks, int threads, cudaStream_t stream, Args... args) {
    cudaLaunchAttribute early{};
    early.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    early.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(static_cast<unsigned int>(threads));
    config.stream = stream;
    config.attrs = &early;
    config.numAttrs = next_kernel_may_start_early() ? 1 : 0;
    cudaLaunchKernelEx(&config, kernel, static_cast<Params>(args)...);
    return static_cast<int>(cudaGetLastError());
}

__device__ __forceinline__ void wait_for_previous_kernel() {
#if __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

// What this kernel still writes is covered: the next one waits until this one has ended.
__device__ __forceinline__ void let_next_kernel_start() {
#if __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace strassen
