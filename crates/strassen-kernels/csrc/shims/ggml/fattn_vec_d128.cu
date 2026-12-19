// SPDX-License-Identifier: Apache-2.0
#include "kernel_table.hpp"
#include "ggml/fattn_vec_launcher.cuh"

namespace strassen_ggml {
int fattn_vec_max_blocks_per_sm_d128(ggml_type kv_type, int ncols, bool softcap, int * out_blocks) {
    return fattn_vec_max_blocks_per_sm_typed<128>(kv_type, ncols, softcap, out_blocks);
}
int launch_fattn_vec_d128(const StrassenGgmlFattnVecDesc & d, int parallel_blocks, cudaStream_t stream) {
    return launch_fattn_vec_typed<128>(d, parallel_blocks, stream);
}
} // namespace strassen_ggml
