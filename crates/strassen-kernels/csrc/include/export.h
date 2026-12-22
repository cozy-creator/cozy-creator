// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// Individual kernel launchers stay hidden inside the sidecar shared library so plain ML names
// cannot clash with cuDNN, cuBLASLt, or NCCL in the same process (`xs-257` Rule 7).
// Each sidecar exports a single versioned `kernel_table()` symbol via `KERNEL_TABLE_EXPORT`.
#ifdef _WIN32
#define STRASSEN_EXPORT
#define KERNEL_TABLE_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("hidden")))
#define KERNEL_TABLE_EXPORT __attribute__((visibility("default")))
#endif

#define SIDECAR_ABI_VERSION 4u
