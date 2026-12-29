// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

// Where cuBLASLt reads the scale of block `blk` (16 values) of `row`: tiles of 128 rows x 4 blocks, each row of a weight or an input taking
// `num_blocks`. The same as comfy-kitchen's `scale_factor_swizzled_offset` and as `nvfp4_scale_at` in `crates/strassen/src/exec/graph.rs`.
__host__ __device__ __forceinline__ int64_t nvfp4_scale_at(int64_t row, int32_t blk, int32_t num_blocks) {
    const int64_t tile = (row / 128) * ((num_blocks + 3) / 4) + blk / 4;
    const int32_t r = static_cast<int32_t>(row % 128);
    return (tile * 32 + r % 32) * 16 + (r / 32) * 4 + blk % 4;
}
