// SPDX-License-Identifier: Apache-2.0
//
// Single-inclusion wrapper for unmodified upstream `ggml/src/ggml-cuda/mmvf.cu`.

#include "kernel_table.hpp"
#include "ggml-cuda/mmvf.cu"
#include "ggml/internal.cuh"

// Asked only by `ggml_cuda_should_use_mmvf`, which Cozy doesn't call: `mmf.cu` isn't built.
bool ggml_cuda_should_use_mmf(ggml_type, int, int, const int64_t *, const size_t *, const int, bool) {
    return false;
}

namespace strassen_ggml {

template <typename T, typename T_x>
static void launch(const void * weight, const void * x, float * out, int cols, int rows, int batch, cudaStream_t stream) {
    mul_mat_vec_f_cuda(
        static_cast<const T *>(weight), static_cast<const T_x *>(x), nullptr, ggml_cuda_mm_fusion_args_device{}, out,
        cols, rows, batch, cols, cols, rows, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, GGML_PREC_F32, stream);
}

int launch_mul_mat_vec_f(
        const void * weight, ggml_type weight_type, const void * x, ggml_type x_type, float * out,
        int cols, int rows, int batch, cudaStream_t stream) {
    if (weight_type == GGML_TYPE_BF16 && x_type == GGML_TYPE_BF16) {
        launch<nv_bfloat16, nv_bfloat16>(weight, x, out, cols, rows, batch, stream);
    } else if (weight_type == GGML_TYPE_BF16 && x_type == GGML_TYPE_F32) {
        launch<nv_bfloat16, float>(weight, x, out, cols, rows, batch, stream);
    } else if (weight_type == GGML_TYPE_F16 && x_type == GGML_TYPE_F32) {
        launch<half, float>(weight, x, out, cols, rows, batch, stream);
    } else if (weight_type == GGML_TYPE_F32 && x_type == GGML_TYPE_F32) {
        launch<float, float>(weight, x, out, cols, rows, batch, stream);
    } else {
        return static_cast<int>(cudaErrorNotSupported);
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace strassen_ggml
