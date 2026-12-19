// SPDX-License-Identifier: Apache-2.0
#include "kernel_table.hpp"
#include "ggml/mmq_launcher.cuh"

namespace strassen_ggml {
int launch_mmq_q4_k(const StrassenGgmlMmqDesc & d, int j_best, bool fallback, int ntj, cudaStream_t stream) {
    return launch_mmq_typed<GGML_TYPE_Q4_K>(d, j_best, fallback, ntj, stream);
}
} // namespace strassen_ggml
