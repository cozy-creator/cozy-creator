// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

#include "export.h"

#define STRASSEN_CPU_ABI_VERSION 1u

// A matrix in GGML's own layout and type numbers, `inputs` wide, one row per output.
typedef struct StrassenCpuMatrix {
    const void* data;
    uint64_t bytes;
    int32_t type;
} StrassenCpuMatrix;

// `out = down(silu(gate(x)) * up(x))` for `rows` rows. An expert is one of these too.
typedef struct StrassenCpuGatedMlp {
    StrassenCpuMatrix gate, up, down;
    int64_t dim, hidden, rows;
    const float* x;
    float* out;
} StrassenCpuGatedMlp;

typedef struct StrassenCpuPool StrassenCpuPool;

// Functions that can fail return 0, or -1 and a sentence in `error` (`error_len` bytes with its zero).
typedef struct StrassenCpuKernels {
    uint32_t abi_version;
    uint32_t struct_size;

    // `threads` counts the caller of `gated_mlps`. `cpus` names one processor for each, or is null.
    StrassenCpuPool* (*pool_new)(int32_t threads, const int32_t* cpus);
    void (*pool_free)(StrassenCpuPool* pool);
    // Lets the threads sleep until the next call. Before that they spin for a while, since waking up takes longer.
    void (*pool_pause)(StrassenCpuPool* pool);

    int32_t (*gated_mlps)(
        StrassenCpuPool* pool, const StrassenCpuGatedMlp* mlps, uint64_t count, char* error, uint64_t error_len);
} StrassenCpuKernels;

#ifdef __cplusplus
extern "C"
#endif
KERNEL_TABLE_EXPORT const StrassenCpuKernels* strassen_cpu_kernels(void);
