// SPDX-License-Identifier: Apache-2.0
#include "kernel_table.hpp"
#include "ggml/fattn_vec_launcher.cuh"

namespace strassen_ggml {
int fattn_vec_max_blocks_per_sm_d256(ggml_type kv_type, int ncols, bool softcap, bool listed, int * out_blocks) {
    return fattn_vec_max_blocks_per_sm_typed<256>(kv_type, ncols, softcap, listed, out_blocks);
}
int launch_fattn_vec_d256(const StrassenGgmlFattnVecDesc & d, int parallel_blocks, cudaStream_t stream) {
    return launch_fattn_vec_typed<256>(d, parallel_blocks, stream);
}
} // namespace strassen_ggml
