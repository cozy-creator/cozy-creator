#pragma once

// Internal hidden-visibility dispatch declarations linking `csrc/shims/ggml_cuda_bridge.cu`
// to the parallel vendored `ggml-cuda` instantiation TUs under `csrc/shims/ggml/`.

#include "kernel_table.hpp"
#include "ggml.h"

#include <cuda_runtime.h>
#include <cstdint>

struct ggml_backend_cuda_context;
struct ggml_cuda_pool;

namespace strassen_ggml {

// MMVQ (`mmvq_inst.cu`, wraps upstream `mmvq.cu`)
int mmvq_mmid_max_batch(ggml_type type, int cc);
int launch_mmvq(const StrassenGgmlMmvqDesc & desc, cudaStream_t stream);

// MMQ per-type parallel instantiation TUs (`mmq_<type>.cu`, wraps upstream `mmq.cuh`)
int launch_mmq_q4_0(const StrassenGgmlMmqDesc & desc, int j_best, bool fallback, int ntj, cudaStream_t stream);
int launch_mmq_q4_1(const StrassenGgmlMmqDesc & desc, int j_best, bool fallback, int ntj, cudaStream_t stream);
int launch_mmq_q5_0(const StrassenGgmlMmqDesc & desc, int j_best, bool fallback, int ntj, cudaStream_t stream);
int launch_mmq_q5_1(const StrassenGgmlMmqDesc & desc, int j_best, bool fallback, int ntj, cudaStream_t stream);
int launch_mmq_q8_0(const StrassenGgmlMmqDesc & desc, int j_best, bool fallback, int ntj, cudaStream_t stream);
int launch_mmq_q4_k(const StrassenGgmlMmqDesc & desc, int j_best, bool fallback, int ntj, cudaStream_t stream);
int launch_mmq_q5_k(const StrassenGgmlMmqDesc & desc, int j_best, bool fallback, int ntj, cudaStream_t stream);
int launch_mmq_q6_k(const StrassenGgmlMmqDesc & desc, int j_best, bool fallback, int ntj, cudaStream_t stream);

// Decode FlashAttention (`fattn_vec_d{64,128,256}.cu`, wraps upstream `fattn-vec.cuh`)
int fattn_vec_max_blocks_per_sm_d64 (ggml_type kv_type, int ncols, bool softcap, bool listed, int * out_blocks);
int fattn_vec_max_blocks_per_sm_d128(ggml_type kv_type, int ncols, bool softcap, bool listed, int * out_blocks);
int fattn_vec_max_blocks_per_sm_d256(ggml_type kv_type, int ncols, bool softcap, bool listed, int * out_blocks);
int launch_fattn_vec_d64 (const StrassenGgmlFattnVecDesc & desc, int parallel_blocks, cudaStream_t stream);
int launch_fattn_vec_d128(const StrassenGgmlFattnVecDesc & desc, int parallel_blocks, cudaStream_t stream);
int launch_fattn_vec_d256(const StrassenGgmlFattnVecDesc & desc, int parallel_blocks, cudaStream_t stream);

// Attention over listed rows (`fattn_rows_inst.cu`, wraps upstream `fattn-mma-f16.cuh`). Its scratch comes from the context's pool.
void launch_fattn_rows(ggml_backend_cuda_context & ctx, const StrassenGgmlFattnRowsDesc & desc);
size_t fattn_rows_scratch_bytes(const StrassenGgmlFattnRowsDesc & desc);

// Gated Delta Net & SSM Conv (`gdn_ssm_inst.cu`, wraps upstream `gated_delta_net.cu` + `ssm-conv.cu`)
int launch_gdn(const StrassenGgmlGdnDesc & desc, cudaStream_t stream);
int launch_ssm_conv(const StrassenGgmlSsmConvDesc & desc, cudaStream_t stream);
int launch_ssm_conv_state(const StrassenGgmlSsmConvStateDesc & desc, cudaStream_t stream);

// Top-K MoE & RoPE / M-RoPE (`moe_rope_inst.cu`, wraps upstream `topk-moe.cu` + `rope.cu`)
int launch_topk_moe(const StrassenGgmlTopkMoeDesc & desc, cudaStream_t stream);
int launch_rope(const StrassenGgmlRopeDesc & desc, cudaStream_t stream);

// Dense weights with up to 8 rows (`mmvf_inst.cu`, wraps upstream `mmvf.cu`)
int launch_mul_mat_vec_f(
    const void * weight, ggml_type weight_type, const void * x, ggml_type x_type, float * out,
    int cols, int rows, int batch, cudaStream_t stream);

// RMS norm and its weight (`norm_inst.cu`, wraps upstream `norm.cu`)
int launch_rms_norm(
    const void * x, ggml_type type, const float * weight, int weight_rows, void * out,
    int cols, int rows, int batch, float eps, cudaStream_t stream);

// The k largest of each row (`top_k_inst.cu`, wraps upstream `top-k.cu`)
void launch_top_k(ggml_cuda_pool & pool, const float * x, int32_t * ids, int ncols, int nrows, int k, cudaStream_t stream);

} // namespace strassen_ggml
