// SPDX-License-Identifier: Apache-2.0
// Clean C-ABI for Strassen quantized & Sol block-sparse attention kernels (`crates/strassen/csrc/attn/`).
// Zero Python, zero Triton, zero CuTeDSL, zero PyTorch dependencies.

#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Kernel execution mode for `StrassenAttnDesc::mode`.
typedef enum StrassenAttnMode {
    STRASSEN_ATTN_INT8_DENSE = 0,  // Class A (sm_80/86/89/120/121): INT8 QK + INT8 PV dense
    STRASSEN_ATTN_SOL_INT8 = 1,    // Class A (sm_80/86/89/120/121): INT8 QK + INT8 PV Sol sparse
    STRASSEN_ATTN_SAGE2_FP8 = 2,   // Class B (sm_90a WGMMA): INT8 QK + FP8 E4M3 PV dense
    STRASSEN_ATTN_SOL_WGMMA = 3,   // Class B (sm_90a WGMMA): WGMMA Sol sparse + TC approx merge
    STRASSEN_ATTN_FP8_DENSE = 4,   // Class C (sm_100a/103a tcgen05): Hadamard-128 FP8 E4M3 dense
    STRASSEN_ATTN_SOL_FP8 = 5,     // Class C (sm_100a/103a tcgen05): 256x128 super-tile Sol FP8
} StrassenAttnMode;

// Unified C-ABI descriptor for Strassen quantized dense & Sol block-sparse attention.
typedef struct StrassenAttnDesc {
    const void* q;
    const void* k;
    const void* v;
    void* out;
    float* lse_out;             // Optional [B, S_q, H] natural-log FP32 LSE
    const float* prev_k_mean;   // Optional [B, H, D] FP32
    float* next_k_mean;         // Optional [B, H, D] FP32
    int32_t batch;
    int32_t heads;
    int32_t seq_q;
    int32_t seq_k;
    int32_t head_dim;
    int32_t mode;               // StrassenAttnMode
    int32_t q_start_row;        // Native prefix-skip: rows [0..q_start_row) skipped
    int32_t sink_q_tokens;      // Forced-exact query prefix tokens when q_start_row == 0
    int32_t sink_k_tokens;      // Forced-exact key prefix tokens (protected prefix P)
    int64_t q_seq_stride;       // BF16 elements between consecutive query tokens
    int64_t k_seq_stride;       // BF16 elements between consecutive key tokens
    int64_t v_seq_stride;       // BF16 elements between consecutive value tokens
    int64_t o_seq_stride;       // BF16 elements between consecutive output tokens
    float scale;                // Softmax scale (1 / sqrt(D))
    float tau;                  // Sol threshold multiplier (mu + tau * sigma)
} StrassenAttnDesc;

STRASSEN_EXPORT int strassen_attn_workspace_bytes(
    const StrassenAttnDesc* desc,
    size_t* out_bytes);

STRASSEN_EXPORT int strassen_attn_fwd(
    const StrassenAttnDesc* desc,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream);

STRASSEN_EXPORT int strassen_attn_sol_workspace_bytes(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int sparse_mode,
    int reserved_int8_pv,  // ABI slot, pass 1. Class A uses INT8 PV.
    int return_lse,
    size_t* out_bytes);

STRASSEN_EXPORT int strassen_attn_int8_dense_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    float* lse_out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    int reserved_int8_pv,  // ABI slot, pass 1. Class A uses INT8 PV.
    const float* prev_k_mean,
    float* next_k_mean,
    cudaStream_t stream);

STRASSEN_EXPORT int strassen_attn_sol_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    float* lse_out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    float tau,
    int sink_q_tokens,
    int sink_k_tokens,
    int reserved_int8_pv,  // ABI slot, pass 1. Class A uses INT8 PV.
    const float* prev_k_mean,
    float* next_k_mean,
    cudaStream_t stream);

STRASSEN_EXPORT int strassen_sol_merge_prefix_keys_bf16(
    const void* q,
    const void* k_prefix,
    const void* v_prefix,
    void* out,
    float* lse,
    int batch,
    int heads,
    int seq_q,
    int seq_prefix,
    int head_dim,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    cudaStream_t stream);

STRASSEN_EXPORT int strassen_sol_approx_merge_bf16(
    const void* q,
    const void* k_c,
    const void* v_m,
    const int8_t* pooled_mask,
    void* out,
    const float* lse,
    int heads,
    int tokens,
    int num_blocks,
    int q_tiles,
    int k_tiles,
    int tile_q_blocks,
    int tile_k_blocks,
    int head_dim,
    float scale,
    cudaStream_t stream);

STRASSEN_EXPORT int strassen_attn_fp8_hadamard_quant_bf16(
    const void* x,
    void* out_fp8,
    float* out_descale,
    int batch,
    int heads,
    int seq_len,
    int head_dim,
    int64_t x_seq_stride,
    cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif
