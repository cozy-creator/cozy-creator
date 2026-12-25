// SPDX-License-Identifier: Apache-2.0
//
// Single-inclusion wrapper for unmodified upstream `ggml/src/ggml-cuda/norm.cu`.

#include "kernel_table.hpp"
#include "ggml-cuda/norm.cu"
#include "ggml/internal.cuh"

namespace strassen_ggml {

static ggml_tensor packed(const void * data, size_t row_bytes, int rows, int batch) {
    ggml_tensor t{};
    t.data = const_cast<void *>(data);
    t.nb[1] = row_bytes;
    t.nb[2] = row_bytes * rows;
    t.nb[3] = row_bytes * rows * batch;
    return t;
}

template <typename T>
static void launch(const void * x, const float * weight, int weight_rows, void * out, int cols, int rows, int batch, float eps, cudaStream_t stream) {
    const ggml_tensor x_t = packed(x, cols * sizeof(T), rows, batch);
    const ggml_tensor w_t = packed(weight, cols * sizeof(float), weight_rows, 1);
    const int64_t row = cols, step = row * rows;
    rms_norm_mul_f32_cuda<T>(
        &x_t, weight ? &w_t : nullptr, nullptr, static_cast<T *>(out), cols, rows, batch, 1,
        row, step, step * batch, row, 0, 0, cols, weight_rows, 1, 1,
        0, 0, 0, 0, 0, 0, 0, eps, stream);
}

int launch_rms_norm(
        const void * x, ggml_type type, const float * weight, int weight_rows, void * out,
        int cols, int rows, int batch, float eps, cudaStream_t stream) {
    if (type == GGML_TYPE_BF16) {
        launch<nv_bfloat16>(x, weight, weight_rows, out, cols, rows, batch, eps, stream);
    } else if (type == GGML_TYPE_F32) {
        launch<float>(x, weight, weight_rows, out, cols, rows, batch, eps, stream);
    } else {
        return static_cast<int>(cudaErrorNotSupported);
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace strassen_ggml
