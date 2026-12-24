// SPDX-License-Identifier: Apache-2.0
//
// Single-inclusion wrapper for unmodified upstream `ggml/src/ggml-cuda/top-k.cu`.

#include "kernel_table.hpp"
#include "argsort.cuh"
// `ggml_cuda_op_top_k` may choose CUB, whose scratch can't be planned. Only the radix selection is used.
#undef GGML_CUDA_USE_CUB
#include "ggml-cuda/top-k.cu"
#include "ggml/internal.cuh"

namespace strassen_ggml {

void launch_top_k(ggml_cuda_pool & pool, const float * x, int32_t * ids, int ncols, int nrows, int k, cudaStream_t stream) {
    top_k_radix_cuda(pool, x, ids, ncols, nrows, k, stream);
}

} // namespace strassen_ggml
