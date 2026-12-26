// SPDX-License-Identifier: Apache-2.0
// Clean C-ABI for Strassen quantized & Sol block-sparse attention kernels (`crates/strassen/csrc/attn/`).
// Zero Python, zero Triton, zero CuTeDSL, zero PyTorch dependencies.

#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "export.h"
#include "kernel_table.hpp"

#ifdef __cplusplus
extern "C" {
#endif

// `StrassenAttnDesc::q_key_offset`: the key that is query row 0's own. Sol always reads a query's own key block and the one
// on either side. `seq_k - seq_q` if the queries are the last keys; a range of the queries begins further on.

// Kernel execution mode for `StrassenAttnDesc::mode` (values verified against `strassen_kernels_abi.h`).
typedef enum StrassenAttnMode {
    STRASSEN_ATTN_INT8_DENSE = 0,  // Class A (sm_80/86/89/120/121): INT8 QK + INT8 PV dense
    STRASSEN_ATTN_SOL_INT8 = 1,    // Class A (sm_80/86/89/120/121): INT8 QK + INT8 PV Sol sparse
    STRASSEN_ATTN_SAGE2_FP8 = 2,   // Class B (sm_90a WGMMA): INT8 QK + FP8 E4M3 PV dense
    STRASSEN_ATTN_SOL_WGMMA = 3,   // Class B (sm_90a WGMMA): WGMMA Sol sparse + TC approx merge
    STRASSEN_ATTN_FP8_DENSE = 4,   // Class C (sm_100a/103a tcgen05): Hadamard-128 FP8 E4M3 dense
    STRASSEN_ATTN_SOL_FP8 = 5,     // Class C (sm_100a/103a tcgen05): 256x128 super-tile Sol FP8
} StrassenAttnMode;

#ifdef __cplusplus
}  // extern "C"

static_assert(STRASSEN_ATTN_INT8_DENSE == StrassenAttnDesc::MODE_INT8_DENSE);
static_assert(STRASSEN_ATTN_SOL_INT8 == StrassenAttnDesc::MODE_SOL_INT8);
static_assert(STRASSEN_ATTN_SAGE2_FP8 == StrassenAttnDesc::MODE_SAGE2_FP8);
static_assert(STRASSEN_ATTN_SOL_WGMMA == StrassenAttnDesc::MODE_SOL_WGMMA);
static_assert(STRASSEN_ATTN_FP8_DENSE == StrassenAttnDesc::MODE_FP8_DENSE);
static_assert(STRASSEN_ATTN_SOL_FP8 == StrassenAttnDesc::MODE_SOL_FP8);
#endif
