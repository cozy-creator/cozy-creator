// SPDX-License-Identifier: Apache-2.0
#include "kernel_table.hpp"
#include "ggml/mmq_launcher.cuh"

namespace strassen_ggml {
int launch_mmq_q8_0(const StrassenGgmlMmqDesc & d, int j_best, bool fallback, int ntj, cudaStream_t stream) {
    return launch_mmq_typed<GGML_TYPE_Q8_0>(d, j_best, fallback, ntj, stream);
}
} // namespace strassen_ggml
