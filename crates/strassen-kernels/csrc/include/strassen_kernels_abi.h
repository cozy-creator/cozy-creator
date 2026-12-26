/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Single-source-of-truth C/C++20 ABI header for `crates/strassen-kernels/` (`cr-440`).
 *
 * Directly `#include`d by `kernel_table.hpp`, `kernel_table.cu`, and every first-party CUDA
 * `.cu` / C++ `.cpp` compilation unit so `nvcc` / `clang` / `msvc` enforce exact struct layout
 * and function signature parity at compile time.
 *
 * Parsed directly (zero external crates) by `crates/strassen-kernels/codegen` (`c_header.rs`)
 * during both Cargo (`build.rs` -> `$OUT_DIR/abi_generated.rs`) and CMake (`sk_codegen` ->
 * `kernel_table.hpp`, `kernel_table.cu`, `required_symbols.cmake`).
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__has_include)
#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#else
struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;
#endif
#else
#include <cuda_runtime.h>
#endif

#include "export.h"

/* Codegen metadata macros (expand to empty in C/C++, parsed by strassen-kernels-codegen). */
#define STRASSEN_SCHEMA_VERSION(v)
#define STRASSEN_ABI_VERSION(v)
#define STRASSEN_STRUCT(...)
#define STRASSEN_KERNEL(...)
#define STRASSEN_BUNDLE(...)
#define STRASSEN_BUNDLE_FIELD(field_name, kernel_name, required)
#define STRASSEN_BUNDLE_END()

#ifdef __cplusplus
#define STRASSEN_CONST(ty, name, val) static constexpr ty name = val;
#define STRASSEN_DEFAULT(expr) = expr
#define STRASSEN_NAMESPACE_BEGIN(ns) namespace ns {
#define STRASSEN_NAMESPACE_END(ns) }
#define STRASSEN_TYPEDEF_NS(ns, tag, alias) typedef ns::tag alias;
#else
#define STRASSEN_CONST(ty, name, val)
#define STRASSEN_DEFAULT(expr)
#define STRASSEN_NAMESPACE_BEGIN(ns)
#define STRASSEN_NAMESPACE_END(ns)
#define STRASSEN_TYPEDEF_NS(ns, tag, alias) typedef struct tag alias;
#endif

/* Canonical CUDA Driver / Strassen status code (`0 == CUDA_SUCCESS`). Identical to `int`. */
typedef int CuResult;

/* Self-reporting sidecar capability manifest flags (`strassen_kernel_manifest()`). */
#define STRASSEN_MANIFEST_FLAG_ACTIVE          (1u << 0)
#define STRASSEN_MANIFEST_FLAG_OPTIONAL        (1u << 1)
#define STRASSEN_MANIFEST_FLAG_REQUIRED_SYMBOL (1u << 2)

STRASSEN_SCHEMA_VERSION(1)
STRASSEN_ABI_VERSION(4)

/* ============================================================================
 * Self-reporting sidecar capability manifest (exposed via KernelTable::manifest)
 * ============================================================================ */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct StrassenKernelManifestEntry {
    const char* name;
    const char* group;
    const char* precision;
    const char* sm;
    const char* domain;
    const char* head_dims;
    uint32_t flags;
    uint32_t max_spill_bytes;
} StrassenKernelManifestEntry;

typedef struct StrassenKernelManifest {
    uint32_t abi_version;
    uint32_t struct_size;
    uint64_t schema_hash;
    uint32_t built_sm;
    uint32_t built_os;
    uint32_t kernel_count;
    uint32_t active_kernel_count;
    const StrassenKernelManifestEntry* kernels;
} StrassenKernelManifest;

STRASSEN_EXPORT const StrassenKernelManifest* strassen_kernel_manifest(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

/* ============================================================================
 * C-ABI parameter structs (13 structs)
 * ============================================================================ */

STRASSEN_NAMESPACE_BEGIN(cozy_int8)
STRASSEN_STRUCT(name = "CozyInt8Prologue", c_name = "cozy_int8::Prologue", default = true)
struct Prologue {
    STRASSEN_CONST(int, NORM_NONE, 0)
    STRASSEN_CONST(int, NORM_LAYER, 1)
    STRASSEN_CONST(int, NORM_RMS, 2)
    STRASSEN_CONST(int, ACT_NONE, 0)
    STRASSEN_CONST(int, ACT_GELU, 1)
    STRASSEN_CONST(int, ACT_GELU_TANH, 2)
    STRASSEN_CONST(int, ACT_SITU, 3)
    STRASSEN_CONST(int, ACT_SWIGLU, 4)
    const void* scale STRASSEN_DEFAULT(nullptr);
    const void* shift STRASSEN_DEFAULT(nullptr);
    int64_t scale_stride STRASSEN_DEFAULT(0);
    int64_t shift_stride STRASSEN_DEFAULT(0);
    int rows_per_entry STRASSEN_DEFAULT(1);
    int norm STRASSEN_DEFAULT(0);
    float eps STRASSEN_DEFAULT(0.0f);
    int activation STRASSEN_DEFAULT(0);
    const void* up STRASSEN_DEFAULT(nullptr);
};
STRASSEN_NAMESPACE_END(cozy_int8)
STRASSEN_TYPEDEF_NS(cozy_int8, Prologue, CozyInt8Prologue)

STRASSEN_STRUCT(name = "StrassenLoraBakeDelta", default = true)
typedef struct StrassenLoraBakeDelta {
    STRASSEN_CONST(int32_t, ROUND_NEAREST, 0)
    STRASSEN_CONST(int32_t, ROUND_FEEDBACK, 1)
    STRASSEN_CONST(int32_t, ROUND_STOCHASTIC, 2)
    STRASSEN_CONST(int32_t, GRID_REFIT, 0)
    STRASSEN_CONST(int32_t, GRID_KEEP, 1)
    const float* up STRASSEN_DEFAULT(nullptr);
    const float* down STRASSEN_DEFAULT(nullptr);
    int32_t rank STRASSEN_DEFAULT(0);
    float alpha STRASSEN_DEFAULT(1.0f);
    const float* lokr_w1 STRASSEN_DEFAULT(nullptr);
    const float* lokr_w2 STRASSEN_DEFAULT(nullptr);
    const int32_t* lokr_row_idx STRASSEN_DEFAULT(nullptr);
    int32_t lokr_w1_rows STRASSEN_DEFAULT(0);
    int32_t lokr_w1_cols STRASSEN_DEFAULT(0);
    int32_t lokr_w2_rows STRASSEN_DEFAULT(0);
    int32_t lokr_w2_cols STRASSEN_DEFAULT(0);
    float lokr_scale STRASSEN_DEFAULT(1.0f);
    const void* dense_delta STRASSEN_DEFAULT(nullptr);
    int32_t dense_delta_is_bf16 STRASSEN_DEFAULT(0);
    float dense_scale STRASSEN_DEFAULT(1.0f);
    const float* row_gain STRASSEN_DEFAULT(nullptr);
    int32_t rounding_mode STRASSEN_DEFAULT(ROUND_FEEDBACK);
    int32_t grid_mode STRASSEN_DEFAULT(GRID_REFIT);
    uint32_t seed STRASSEN_DEFAULT(0);
} StrassenLoraBakeDelta;

STRASSEN_STRUCT(name = "StrassenAttnDesc")
typedef struct StrassenAttnDesc {
    STRASSEN_CONST(int32_t, MODE_INT8_DENSE, 0)
    STRASSEN_CONST(int32_t, MODE_SOL_INT8, 1)
    STRASSEN_CONST(int32_t, MODE_SAGE2_FP8, 2)
    STRASSEN_CONST(int32_t, MODE_SOL_WGMMA, 3)
    STRASSEN_CONST(int32_t, MODE_FP8_DENSE, 4)
    STRASSEN_CONST(int32_t, MODE_SOL_FP8, 5)
    const void* q;
    const void* k;
    const void* v;
    void* out;
    float* lse_out;
    const float* prev_k_mean;
    float* next_k_mean;
    int32_t batch;
    int32_t heads;
    int32_t seq_q;
    int32_t seq_k;
    int32_t head_dim;
    int32_t mode;
    int32_t q_start_row;
    int32_t sink_q_tokens;
    int32_t sink_k_tokens;
    int64_t q_seq_stride;
    int64_t k_seq_stride;
    int64_t v_seq_stride;
    int64_t o_seq_stride;
    float scale;
    float tau;
} StrassenAttnDesc;

STRASSEN_STRUCT(name = "StrassenCudnnSdpaDesc", default = true)
typedef struct StrassenCudnnSdpaDesc {
    STRASSEN_CONST(int32_t, DTYPE_F16, 2)
    STRASSEN_CONST(int32_t, DTYPE_BF16, 9)
    int32_t dtype STRASSEN_DEFAULT(DTYPE_BF16);
    int32_t batch STRASSEN_DEFAULT(0);
    int32_t h_q STRASSEN_DEFAULT(0);
    int32_t h_kv STRASSEN_DEFAULT(0);
    int32_t seq_q STRASSEN_DEFAULT(0);
    int32_t seq_k STRASSEN_DEFAULT(0);
    int32_t head_dim STRASSEN_DEFAULT(0);
    int32_t causal STRASSEN_DEFAULT(0);
    int64_t q_batch_stride STRASSEN_DEFAULT(-1);
    int64_t q_seq_stride STRASSEN_DEFAULT(0);
    int64_t k_batch_stride STRASSEN_DEFAULT(-1);
    int64_t k_seq_stride STRASSEN_DEFAULT(0);
    int64_t v_batch_stride STRASSEN_DEFAULT(-1);
    int64_t v_seq_stride STRASSEN_DEFAULT(0);
    int64_t o_batch_stride STRASSEN_DEFAULT(-1);
    int64_t o_seq_stride STRASSEN_DEFAULT(0);
    int32_t has_bias STRASSEN_DEFAULT(0);
    int32_t bias_b STRASSEN_DEFAULT(0);
    int32_t bias_h STRASSEN_DEFAULT(0);
    int32_t bias_q STRASSEN_DEFAULT(0);
    int32_t bias_k STRASSEN_DEFAULT(0);
    int32_t bias_is_f32 STRASSEN_DEFAULT(0);
} StrassenCudnnSdpaDesc;

STRASSEN_STRUCT(name = "StrassenGgmlMmvqDesc", default = true)
typedef struct StrassenGgmlMmvqDesc {
    const void* vx STRASSEN_DEFAULT(nullptr);
    const void* vy_q8_1 STRASSEN_DEFAULT(nullptr);
    const int32_t* ids STRASSEN_DEFAULT(nullptr);
    float* dst STRASSEN_DEFAULT(nullptr);
    const void* gate STRASSEN_DEFAULT(nullptr);
    const float* x_bias STRASSEN_DEFAULT(nullptr);
    const float* gate_bias STRASSEN_DEFAULT(nullptr);
    int32_t weight_type STRASSEN_DEFAULT(12);
    int32_t glu_op STRASSEN_DEFAULT(2);
    float glu_limit STRASSEN_DEFAULT(0.0f);
    int32_t ncols_x STRASSEN_DEFAULT(0);
    int32_t nrows_x STRASSEN_DEFAULT(0);
    int32_t ncols_dst STRASSEN_DEFAULT(0);
    int32_t stride_row_x STRASSEN_DEFAULT(0);
    int32_t stride_col_y STRASSEN_DEFAULT(0);
    int32_t stride_col_dst STRASSEN_DEFAULT(0);
    int32_t nchannels_x STRASSEN_DEFAULT(1);
    int32_t nchannels_y STRASSEN_DEFAULT(1);
    int32_t nchannels_dst STRASSEN_DEFAULT(1);
    int32_t stride_channel_x STRASSEN_DEFAULT(0);
    int32_t stride_channel_y STRASSEN_DEFAULT(0);
    int32_t stride_channel_dst STRASSEN_DEFAULT(0);
    int32_t nsamples_x STRASSEN_DEFAULT(1);
    int32_t nsamples_dst STRASSEN_DEFAULT(1);
    int32_t stride_sample_x STRASSEN_DEFAULT(0);
    int32_t stride_sample_y STRASSEN_DEFAULT(0);
    int32_t stride_sample_dst STRASSEN_DEFAULT(0);
    int32_t ids_stride STRASSEN_DEFAULT(0);
} StrassenGgmlMmvqDesc;

STRASSEN_STRUCT(name = "StrassenGgmlMmqDesc", default = true)
typedef struct StrassenGgmlMmqDesc {
    const void* vx STRASSEN_DEFAULT(nullptr);
    const void* vy_mmq_q8_1 STRASSEN_DEFAULT(nullptr);
    const int32_t* ids_dst STRASSEN_DEFAULT(nullptr);
    const void* tile_spec STRASSEN_DEFAULT(nullptr);
    float* dst STRASSEN_DEFAULT(nullptr);
    float* tmp_fixup STRASSEN_DEFAULT(nullptr);
    const void* gate STRASSEN_DEFAULT(nullptr);
    size_t tmp_fixup_bytes STRASSEN_DEFAULT(0);
    int32_t weight_type STRASSEN_DEFAULT(12);
    int32_t glu_op STRASSEN_DEFAULT(2);
    float glu_limit STRASSEN_DEFAULT(0.0f);
    int32_t ncols_x STRASSEN_DEFAULT(0);
    int32_t nrows_x STRASSEN_DEFAULT(0);
    int32_t ncols_dst STRASSEN_DEFAULT(0);
    int32_t stride_row_x STRASSEN_DEFAULT(0);
    int32_t ncols_y STRASSEN_DEFAULT(0);
    int32_t nrows_dst STRASSEN_DEFAULT(0);
    int32_t nchannels_x STRASSEN_DEFAULT(1);
    int32_t nchannels_y STRASSEN_DEFAULT(1);
    int32_t stride_channel_x STRASSEN_DEFAULT(0);
    int32_t stride_channel_y STRASSEN_DEFAULT(0);
    int32_t stride_channel_dst STRASSEN_DEFAULT(0);
    int32_t nsamples_x STRASSEN_DEFAULT(1);
    int32_t nsamples_y STRASSEN_DEFAULT(1);
    int32_t stride_sample_x STRASSEN_DEFAULT(0);
    int32_t stride_sample_y STRASSEN_DEFAULT(0);
    int32_t stride_sample_dst STRASSEN_DEFAULT(0);
    int32_t ntj STRASSEN_DEFAULT(0);
    int32_t j_best STRASSEN_DEFAULT(0);
} StrassenGgmlMmqDesc;

STRASSEN_STRUCT(name = "StrassenGgmlFattnVecDesc", default = true)
typedef struct StrassenGgmlFattnVecDesc {
    const float* q STRASSEN_DEFAULT(nullptr);
    const void* k STRASSEN_DEFAULT(nullptr);
    const void* v STRASSEN_DEFAULT(nullptr);
    const void* mask STRASSEN_DEFAULT(nullptr);
    const float* sinks STRASSEN_DEFAULT(nullptr);
    const int32_t* kv_max STRASSEN_DEFAULT(nullptr);
    float* dst STRASSEN_DEFAULT(nullptr);
    void* workspace STRASSEN_DEFAULT(nullptr);
    size_t workspace_bytes STRASSEN_DEFAULT(0);
    int64_t q_nb1 STRASSEN_DEFAULT(0);
    int64_t q_nb2 STRASSEN_DEFAULT(0);
    int64_t q_nb3 STRASSEN_DEFAULT(0);
    int64_t k_nb1 STRASSEN_DEFAULT(0);
    int64_t k_nb2 STRASSEN_DEFAULT(0);
    int64_t k_nb3 STRASSEN_DEFAULT(0);
    int64_t v_nb1 STRASSEN_DEFAULT(0);
    int64_t v_nb2 STRASSEN_DEFAULT(0);
    int64_t v_nb3 STRASSEN_DEFAULT(0);
    int64_t mask_nb1 STRASSEN_DEFAULT(0);
    int64_t mask_nb2 STRASSEN_DEFAULT(0);
    int64_t mask_nb3 STRASSEN_DEFAULT(0);
    float scale STRASSEN_DEFAULT(1.0f);
    float max_bias STRASSEN_DEFAULT(0.0f);
    float logit_softcap STRASSEN_DEFAULT(0.0f);
    int32_t head_dim STRASSEN_DEFAULT(128);
    int32_t type_k STRASSEN_DEFAULT(1);
    int32_t type_v STRASSEN_DEFAULT(1);
    int32_t n_q STRASSEN_DEFAULT(1);
    int32_t n_head_q STRASSEN_DEFAULT(0);
    int32_t n_head_kv STRASSEN_DEFAULT(0);
    int32_t n_seqs STRASSEN_DEFAULT(1);
    int32_t kv_capacity STRASSEN_DEFAULT(0);
    int32_t mask_ne1 STRASSEN_DEFAULT(0);
    int32_t mask_ne2 STRASSEN_DEFAULT(1);
    int32_t mask_ne3 STRASSEN_DEFAULT(1);
    int32_t parallel_blocks STRASSEN_DEFAULT(0);
} StrassenGgmlFattnVecDesc;

STRASSEN_STRUCT(name = "StrassenGgmlGdnDesc", default = true)
typedef struct StrassenGgmlGdnDesc {
    const float* q STRASSEN_DEFAULT(nullptr);
    const float* k STRASSEN_DEFAULT(nullptr);
    const float* v STRASSEN_DEFAULT(nullptr);
    const float* g STRASSEN_DEFAULT(nullptr);
    const float* beta STRASSEN_DEFAULT(nullptr);
    const float* state_in STRASSEN_DEFAULT(nullptr);
    float* dst STRASSEN_DEFAULT(nullptr);
    float* state_out STRASSEN_DEFAULT(nullptr);
    int64_t sq1 STRASSEN_DEFAULT(0);
    int64_t sq2 STRASSEN_DEFAULT(0);
    int64_t sq3 STRASSEN_DEFAULT(0);
    int64_t sv1 STRASSEN_DEFAULT(0);
    int64_t sv2 STRASSEN_DEFAULT(0);
    int64_t sv3 STRASSEN_DEFAULT(0);
    int64_t sb1 STRASSEN_DEFAULT(0);
    int64_t sb2 STRASSEN_DEFAULT(0);
    int64_t sb3 STRASSEN_DEFAULT(0);
    float scale STRASSEN_DEFAULT(0.0f);
    int32_t s_v STRASSEN_DEFAULT(128);
    int32_t h_v STRASSEN_DEFAULT(0);
    int32_t h_qk STRASSEN_DEFAULT(0);
    int32_t n_tokens STRASSEN_DEFAULT(0);
    int32_t n_seqs STRASSEN_DEFAULT(1);
    int32_t rq3 STRASSEN_DEFAULT(1);
    int32_t kda STRASSEN_DEFAULT(0);
    int32_t allow_mma_prefill STRASSEN_DEFAULT(1);
} StrassenGgmlGdnDesc;

STRASSEN_STRUCT(name = "StrassenGgmlSsmConvDesc", default = true)
typedef struct StrassenGgmlSsmConvDesc {
    const float* src0 STRASSEN_DEFAULT(nullptr);
    const float* src1 STRASSEN_DEFAULT(nullptr);
    const float* bias STRASSEN_DEFAULT(nullptr);
    float* dst STRASSEN_DEFAULT(nullptr);
    int32_t src0_nb0 STRASSEN_DEFAULT(4);
    int32_t src0_nb1 STRASSEN_DEFAULT(0);
    int32_t src0_nb2 STRASSEN_DEFAULT(0);
    int32_t src1_nb1 STRASSEN_DEFAULT(0);
    int32_t dst_nb0 STRASSEN_DEFAULT(4);
    int32_t dst_nb1 STRASSEN_DEFAULT(0);
    int32_t dst_nb2 STRASSEN_DEFAULT(0);
    int32_t nc STRASSEN_DEFAULT(4);
    int32_t nr STRASSEN_DEFAULT(0);
    int32_t n_t STRASSEN_DEFAULT(0);
    int32_t n_s STRASSEN_DEFAULT(1);
    int32_t apply_silu STRASSEN_DEFAULT(1);
} StrassenGgmlSsmConvDesc;

STRASSEN_STRUCT(name = "StrassenGgmlSsmConvStateDesc", default = true)
typedef struct StrassenGgmlSsmConvStateDesc {
    const float* state STRASSEN_DEFAULT(nullptr);
    const int32_t* cols STRASSEN_DEFAULT(nullptr);
    const float* x STRASSEN_DEFAULT(nullptr);
    const float* conv_w STRASSEN_DEFAULT(nullptr);
    float* store STRASSEN_DEFAULT(nullptr);
    float* silu_dst STRASSEN_DEFAULT(nullptr);
    int64_t state_sc STRASSEN_DEFAULT(0);
    int64_t state_sj STRASSEN_DEFAULT(0);
    int64_t state_ss STRASSEN_DEFAULT(0);
    int64_t cols_ss STRASSEN_DEFAULT(0);
    int64_t x_st STRASSEN_DEFAULT(0);
    int64_t x_ss STRASSEN_DEFAULT(0);
    int64_t store_sc STRASSEN_DEFAULT(0);
    int64_t store_sj STRASSEN_DEFAULT(0);
    int64_t store_ss STRASSEN_DEFAULT(0);
    int64_t n_dst STRASSEN_DEFAULT(0);
    int32_t conv_w_nb1 STRASSEN_DEFAULT(0);
    int32_t silu_dst_nb1 STRASSEN_DEFAULT(0);
    int32_t silu_dst_nb2 STRASSEN_DEFAULT(0);
    int32_t nr STRASSEN_DEFAULT(0);
    int32_t n_t STRASSEN_DEFAULT(0);
    int32_t n_s STRASSEN_DEFAULT(1);
    int32_t d_conv STRASSEN_DEFAULT(4);
} StrassenGgmlSsmConvStateDesc;

STRASSEN_STRUCT(name = "StrassenGgmlRopeDesc", default = true)
typedef struct StrassenGgmlRopeDesc {
    STRASSEN_CONST(int32_t, MODE_NORM, 0)
    STRASSEN_CONST(int32_t, MODE_NEOX, 2)
    STRASSEN_CONST(int32_t, MODE_MROPE, 8)
    STRASSEN_CONST(int32_t, MODE_VISION, 24)
    STRASSEN_CONST(int32_t, MODE_IMROPE, 40)
    const void* src STRASSEN_DEFAULT(nullptr);
    const int32_t* pos STRASSEN_DEFAULT(nullptr);
    const float* freq_factors STRASSEN_DEFAULT(nullptr);
    const int64_t* row_indices STRASSEN_DEFAULT(nullptr);
    void* dst STRASSEN_DEFAULT(nullptr);
    int32_t src_type STRASSEN_DEFAULT(0);
    int32_t dst_type STRASSEN_DEFAULT(0);
    int32_t mode STRASSEN_DEFAULT(2);
    int32_t ne00 STRASSEN_DEFAULT(0);
    int32_t ne01 STRASSEN_DEFAULT(0);
    int32_t ne02 STRASSEN_DEFAULT(0);
    int32_t ne03 STRASSEN_DEFAULT(1);
    int32_t s01 STRASSEN_DEFAULT(0);
    int32_t s02 STRASSEN_DEFAULT(0);
    int32_t s03 STRASSEN_DEFAULT(0);
    int32_t s1 STRASSEN_DEFAULT(0);
    int32_t s2 STRASSEN_DEFAULT(0);
    int32_t s3 STRASSEN_DEFAULT(0);
    int32_t n_dims STRASSEN_DEFAULT(0);
    int32_t n_ctx_orig STRASSEN_DEFAULT(0);
    float freq_base STRASSEN_DEFAULT(10000.0f);
    float freq_scale STRASSEN_DEFAULT(1.0f);
    float ext_factor STRASSEN_DEFAULT(0.0f);
    float attn_factor STRASSEN_DEFAULT(1.0f);
    float beta_fast STRASSEN_DEFAULT(32.0f);
    float beta_slow STRASSEN_DEFAULT(1.0f);
    int32_t truncate STRASSEN_DEFAULT(1);
    int32_t section0 STRASSEN_DEFAULT(0);
    int32_t section1 STRASSEN_DEFAULT(0);
    int32_t section2 STRASSEN_DEFAULT(0);
    int32_t section3 STRASSEN_DEFAULT(0);
    int32_t set_rows_stride STRASSEN_DEFAULT(0);
    int32_t inplace STRASSEN_DEFAULT(0);
} StrassenGgmlRopeDesc;

STRASSEN_STRUCT(name = "StrassenGgmlTopkMoeDesc", default = true)
typedef struct StrassenGgmlTopkMoeDesc {
    const float* logits STRASSEN_DEFAULT(nullptr);
    const float* bias STRASSEN_DEFAULT(nullptr);
    float* weights_out STRASSEN_DEFAULT(nullptr);
    int32_t* ids_out STRASSEN_DEFAULT(nullptr);
    int32_t n_rows STRASSEN_DEFAULT(0);
    int32_t n_experts STRASSEN_DEFAULT(0);
    int32_t n_expert_used STRASSEN_DEFAULT(0);
    int32_t use_sigmoid STRASSEN_DEFAULT(0);
    int32_t use_sqrt_softplus STRASSEN_DEFAULT(0);
    int32_t with_norm STRASSEN_DEFAULT(1);
    int32_t delayed_softmax STRASSEN_DEFAULT(0);
    int32_t n_groups STRASSEN_DEFAULT(0);
    int32_t n_group_used STRASSEN_DEFAULT(0);
    float clamp_val STRASSEN_DEFAULT(-3.4028234e38f);
    float norm_bias STRASSEN_DEFAULT(0.0f);
    float scale_val STRASSEN_DEFAULT(1.0f);
} StrassenGgmlTopkMoeDesc;

STRASSEN_STRUCT(name = "StrassenQsaSparseAttnDesc", default = true)
typedef struct StrassenQsaSparseAttnDesc {
    STRASSEN_CONST(int32_t, DTYPE_F32, 0)
    STRASSEN_CONST(int32_t, DTYPE_BF16, 1)
    STRASSEN_CONST(int32_t, DTYPE_F16, 2)
    const void* q STRASSEN_DEFAULT(nullptr);
    const void* k STRASSEN_DEFAULT(nullptr);
    const void* v STRASSEN_DEFAULT(nullptr);
    const int32_t* block_indices STRASSEN_DEFAULT(nullptr);
    void* out STRASSEN_DEFAULT(nullptr);
    void* workspace STRASSEN_DEFAULT(nullptr);
    size_t workspace_bytes STRASSEN_DEFAULT(0);
    float scale STRASSEN_DEFAULT(0.0f);
    int32_t q_dtype STRASSEN_DEFAULT(DTYPE_F32);
    int32_t kv_dtype STRASSEN_DEFAULT(DTYPE_BF16);
    int32_t out_dtype STRASSEN_DEFAULT(DTYPE_F32);
    int32_t batch STRASSEN_DEFAULT(1);
    int32_t seq_q STRASSEN_DEFAULT(1);
    int32_t phys_seq_q STRASSEN_DEFAULT(1);
    int32_t kv_cap STRASSEN_DEFAULT(0);
    int32_t n_head_q STRASSEN_DEFAULT(1);
    int32_t n_head_kv STRASSEN_DEFAULT(1);
    int32_t head_dim STRASSEN_DEFAULT(256);
    int32_t kpool STRASSEN_DEFAULT(4);
    int32_t top_k_blocks STRASSEN_DEFAULT(512);
    int32_t split_k STRASSEN_DEFAULT(1);
} StrassenQsaSparseAttnDesc;

/* ============================================================================
 * C-ABI kernel prototypes (257 slots)
 * ============================================================================ */

#ifdef __cplusplus
extern "C" {
#endif

STRASSEN_KERNEL(fn_type = "FnStrassenFusedAdalnLayerNormBf16", unit = "custom/adaln.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult adaln_layer_norm_bf16(void* out, const void* x, const void* weight_opt, const void* bias_opt, const void* shift, const void* scale, int64_t rows, int cols, int64_t rows_per_mod, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedAdalnLayerNormBf16", unit = "custom/adaln.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult adaln_layer_norm_f16(void* out, const void* x, const void* weight_opt, const void* bias_opt, const void* shift, const void* scale, int64_t rows, int cols, int64_t rows_per_mod, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedAdalnRmsNormBf16", unit = "custom/adaln.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult adaln_rms_norm_bf16(void* out, const void* x, const void* weight_opt, const void* shift, const void* scale, int64_t rows, int cols, int64_t rows_per_mod, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedAdalnRmsNormBf16", unit = "custom/adaln.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult adaln_rms_norm_f16(void* out, const void* x, const void* weight_opt, const void* shift, const void* scale, int64_t rows, int cols, int64_t rows_per_mod, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddResidualBf16", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult add_bf16(void* dst, const void* a, const void* b, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddBiasBf16", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult add_bias_bf16(void* y, const void* bias, int64_t rows, int dim, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddBiasBf16", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult add_bias_f16(void* y, const void* bias, int64_t rows, int dim, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddBiasF32", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult add_bias_f32(float* y, const float* bias, int64_t rows, int cols, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddNchwBiasBf16", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult add_bias_nchw_bf16(void* y, const void* bias, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddNchwBiasBf16", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult add_bias_nchw_f16(void* y, const void* bias, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddNchwBiasF32", unit = "custom/elementwise.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult add_bias_nchw_f32(float* y, const float* bias, int batch, int channels, int64_t spatial, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddResidualBf16", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult add_f16(void* dst, const void* a, const void* b, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAddF32Inplace", unit = "custom/elementwise.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult add_f32(float* x, const float* y, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBroadcastTimeEmbAddBf16", unit = "custom/sampling.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult add_timestep_embedding_bf16(void* x, const void* temb, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAttnFwd", unit = "custom/attention_int8_mma.cu", group = "attn_sol", precision = "ieee", sm = "all", os = "all", head_dims = "64,128,256")
STRASSEN_EXPORT CuResult attention_forward(const StrassenAttnDesc* desc, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAttnHeadGateBf16", unit = "custom/residual.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult attention_head_gate_f16(void* attn_out, const void* gate_logits, int64_t tokens, int heads, int head_dim, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAttnInt8DenseBf16", unit = "custom/attention_int8_mma.cu", group = "attn_sol", precision = "ieee", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "int8", head_dims = "64,128,256", required_symbol = true)
STRASSEN_EXPORT CuResult attention_int8_mma(const void* q, const void* k, const void* v, void* out, float* lse_out, void* workspace, size_t workspace_bytes, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, int reserved_int8_pv, const float* prev_k_mean, float* next_k_mean, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAttnWorkspaceBytes", unit = "custom/attention_int8_mma.cu", group = "attn_sol", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult attention_workspace_bytes(const StrassenAttnDesc* desc, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenBatchNormEvalNchw", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult batch_norm_eval_bf16(const void* x, const float* weight, const float* bias, const float* running_mean, const float* running_var, void* out, int batch, int channels, int64_t hw, float eps, int abs_var, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBatchNormEvalNchw", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult batch_norm_eval_f16(const void* x, const float* weight, const float* bias, const float* running_mean, const float* running_var, void* out, int batch, int channels, int64_t hw, float eps, int abs_var, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBatchNormEvalNchw", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult batch_norm_eval_f32(const void* x, const float* weight, const float* bias, const float* running_mean, const float* running_var, void* out, int batch, int channels, int64_t hw, float eps, int abs_var, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAttnSolBf16", unit = "custom/attention_int8_mma.cu", group = "attn_sol", precision = "ieee", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "int8", head_dims = "128", required_symbol = true)
STRASSEN_EXPORT CuResult block_sparse_attention_int8_mma(const void* q, const void* k, const void* v, void* out, float* lse_out, void* workspace, size_t workspace_bytes, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, float tau, int sink_q_tokens, int sink_k_tokens, int reserved_int8_pv, const float* prev_k_mean, float* next_k_mean, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAttnSolWorkspaceBytes", unit = "custom/attention_int8_mma.cu", group = "attn_sol", precision = "ieee", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", required_symbol = true)
STRASSEN_EXPORT CuResult block_sparse_attention_workspace_bytes(int batch, int heads, int seq_q, int seq_k, int head_dim, int sparse_mode, int reserved_int8_pv, int return_lse, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenCastDtype", unit = "custom/layout.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult cast(const void* src, void* dst, int64_t count, int src_dtype, int dst_dtype, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCausalPad3dBf16F32", unit = "custom/conv3d.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult causal_pad3d(const void* src, void* dst, int n, int c, int t_in, int h_in, int w_in, int pad_t_left, int pad_l, int pad_r, int pad_t, int pad_b, int is_fp32, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCfgBlendBf16", unit = "custom/sampling.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cfg_blend_bf16(const void* uncond, const void* cond, void* out, float guidance, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCkAdalnBf16", unit = "shims/comfy_kitchen.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16", optional = true, guard = "COMFY_KITCHEN_ADALN", required_symbol = true)
STRASSEN_EXPORT CuResult ck_adaln_layer_norm_bf16(const void* x, const void* scale, const void* shift, void* out, int64_t n_rows, int64_t dim, int64_t scale_group, int64_t shift_group, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCkAdalnBf16", unit = "shims/comfy_kitchen.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16", optional = true, guard = "COMFY_KITCHEN_ADALN", required_symbol = true)
STRASSEN_EXPORT CuResult ck_adaln_rms_norm_bf16(const void* x, const void* scale, const void* shift, void* out, int64_t n_rows, int64_t dim, int64_t scale_group, int64_t shift_group, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenComfyKitchenSageInt8Bf16", unit = "shims/comfy_kitchen.cu", group = "attn_sol", precision = "comfy_kitchen", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "int8", head_dims = "64,128,256", optional = true, guard = "COMFY_KITCHEN_SAGE_SOL", required_symbol = true)
STRASSEN_EXPORT CuResult ck_attention_int8_mma(const void* q, const void* k, const void* v, void* out, void* workspace, size_t workspace_bytes, int batch, int heads, int kv_heads, int seq_q, int seq_k, int head_dim, int q_start_row, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenComfyKitchenSageWorkspaceBytes", unit = "shims/comfy_kitchen.cu", group = "attn_sol", precision = "comfy_kitchen", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "int8", head_dims = "64,128,256", optional = true, guard = "COMFY_KITCHEN_SAGE_SOL")
STRASSEN_EXPORT CuResult ck_attention_int8_workspace_bytes(int batch, int heads, int kv_heads, int seq_q, int seq_k, int head_dim, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenComfyKitchenSolInt8Bf16", unit = "shims/comfy_kitchen.cu", group = "attn_sol", precision = "comfy_kitchen", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "bf16,int8", head_dims = "128", optional = true, guard = "COMFY_KITCHEN_SAGE_SOL", required_symbol = true)
STRASSEN_EXPORT CuResult ck_block_sparse_attention_int8_mma(const void* q, const void* k, const void* v, void* out, void* workspace, size_t workspace_bytes, int batch, int heads, int seq_q, int seq_k, int head_dim, int q_start_row, int sink_q_tokens, int sink_k_tokens, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, float tau, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenComfyKitchenSolWorkspaceBytes", unit = "shims/comfy_kitchen.cu", group = "attn_sol", precision = "comfy_kitchen", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "bf16,int8", head_dims = "128", optional = true, guard = "COMFY_KITCHEN_SAGE_SOL", required_symbol = true)
STRASSEN_EXPORT CuResult ck_block_sparse_attention_workspace_bytes(int batch, int heads, int seq_q, int seq_k, int head_dim, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenCkCutlassConv3dFp16", unit = "shims/comfy_kitchen.cu", group = "quant", precision = "comfy_kitchen", sm = "all", os = "all", domain = "f16", optional = true, guard = "COMFY_KITCHEN_CUTLASS_CONV3D")
STRASSEN_EXPORT CuResult ck_conv3d_fp16(const void* x, const void* w, const void* bias, const void* resid, int resid_full, void* out, int n, int d, int h, int w_in, int c, int k, int t, int r, int s, int z, int p, int q, int sd, int sh, int sw, int config, int xs_w, int xs_h, int xs_d, int xs_n, int os_w, int os_h, int os_d, int os_n, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCkInt8Gemm", unit = "shims/comfy_kitchen.cu", group = "quant", precision = "comfy_kitchen", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "int8", optional = true, guard = "COMFY_KITCHEN_CUTLASS_INT8")
STRASSEN_EXPORT CuResult ck_gemm_int8_mma(const int8_t* q, const int8_t* w, const float* scales, const float* w_scale, const void* bias, void* out, int64_t ldo, bool out_half, int m, int n, int k, int config, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenClampBf16Inplace", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult clamp_bf16(void* x, float min_val, float max_val, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenClampBf16Inplace", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult clamp_f16(void* x, float min_val, float max_val, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenClampF32Inplace", unit = "custom/elementwise.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult clamp_f32(float* x, float min_val, float max_val, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCol2Im1dF32", unit = "custom/conv1d.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult col2im_1d_f32(const float* col, const float* bias, float* out, int c_out, int l_in, int l_out, int batch_idx, int c_out_start, int cout_g, int kernel, int stride, int padding, int dilation, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenChannelConcatBf16", unit = "custom/layout.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult concat_channels_bf16(const void* a, const void* b, void* out, int batch, int c_a, int c_b, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenConv1dDepthwiseF32", unit = "custom/conv1d.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult conv1d_depthwise_f32(const float* x, const float* weight, const float* bias, float* out, int batch, int channels, int l_in, int kernel, int stride, int pad_left, int pad_right, int dilation, int pad_mode, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenConv1dF32", unit = "custom/conv1d.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult conv1d_f32(const float* x, const float* weight, const float* bias, float* out, int batch, int c_in, int l_in, int c_out, int kernel, int stride, int pad_left, int pad_right, int dilation, int groups, int pad_mode, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenDepthwiseConv2d", unit = "custom/conv2d.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult conv2d_depthwise_bf16(const void* x, const void* weight, const void* bias, void* out, int batch, int channels, int h_in, int w_in, int k_h, int k_w, int pad_h, int pad_w, int stride_h, int stride_w, int dil_h, int dil_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenDepthwiseConv2d", unit = "custom/conv2d.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult conv2d_depthwise_f16(const void* x, const void* weight, const void* bias, void* out, int batch, int channels, int h_in, int w_in, int k_h, int k_w, int pad_h, int pad_w, int stride_h, int stride_w, int dil_h, int dil_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenDepthwiseConv2d", unit = "custom/conv2d.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult conv2d_depthwise_f32(const void* x, const void* weight, const void* bias, void* out, int batch, int channels, int h_in, int w_in, int k_h, int k_w, int pad_h, int pad_w, int stride_h, int stride_w, int dil_h, int dil_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenConv3dBf16", unit = "custom/conv3d.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult conv3d_bf16(const void* x, const void* weight, const void* bias, void* out, int n, int c_in, int t_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenConv3dBf16", unit = "custom/conv3d.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult conv3d_f16(const void* x, const void* weight, const void* bias, void* out, int n, int c_in, int t_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenConv3dF32", unit = "custom/conv3d.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult conv3d_f32(const float* x, const float* weight, const float* bias, float* out, int n, int c_in, int t_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenConv8", unit = "custom/conv3d_int8_mma.cu", group = "quant", precision = "fast_math", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "int8", optional = true, guard = "CONV3D_INT8_MMA", required_symbol = true)
STRASSEN_EXPORT CuResult conv3d_int8_mma(const int8_t* x, const float* xs, const int8_t* w, const float* ws, const float* bias, const void* res, void* out, int n, int d, int h, int wd, int c, int k, int t, int r, int s, int pt, int pr, int ps, int z, int p, int q, bool ws_tap, bool half, int config, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenConvTranspose1dF32", unit = "custom/conv1d.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult conv_transpose1d_f32(const float* x, const float* weight, const float* bias, float* out, int batch, int c_in, int l_in, int c_out, int kernel, int stride, int padding, int output_padding, int dilation, int groups, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCopyStrided", unit = "custom/layout.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult copy_strided(const void* src, void* dst, int ndim, const int64_t* shape, const int64_t* strides, int elem_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnCompileStats", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT CuResult cudnn_compile_stats(int thread_local_only, int64_t* out_compile_us, int64_t* out_compiles, int64_t* out_cache_hits, int64_t* out_disk_hits);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnAvailable", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT int cudnn_conv2d_available(void);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dBf16Ex", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cudnn_conv2d_bf16_ex(const void* x, const void* w, void* y, int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, void* nhwc_scratch, size_t nhwc_scratch_bytes, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dBf16", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cudnn_conv2d_bf16(const void* x, const void* w, void* y, int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dBf16Ex", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult cudnn_conv2d_f16_ex(const void* x, const void* w, void* y, int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, void* nhwc_scratch, size_t nhwc_scratch_bytes, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dBf16", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult cudnn_conv2d_f16(const void* x, const void* w, void* y, int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dWorkspaceBytes", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT int64_t cudnn_conv2d_f16_workspace_bytes(int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, int is_nhwc, size_t* out_nhwc_scratch_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dBf16", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cudnn_conv2d_nhwc_bf16(const void* x, const void* w, void* y, int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dBf16", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult cudnn_conv2d_nhwc_f16(const void* x, const void* w, void* y, int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dPrepare", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT CuResult cudnn_conv2d_nhwc_prepare(int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dPrepare", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT CuResult cudnn_conv2d_prepare(int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv2dWorkspaceBytes", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT int64_t cudnn_conv2d_workspace_bytes(int n, int c_in, int h_in, int w_in, int c_out, int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, int is_nhwc, size_t* out_nhwc_scratch_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv3dEx", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cudnn_conv3d_bf16_ex(const void* x, const void* w, void* y, int n, int c_in, int d_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, int dilation_t, int dilation_h, int dilation_w, void* ndhwc_scratch, size_t ndhwc_scratch_bytes, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv3dEx", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult cudnn_conv3d_f16_ex(const void* x, const void* w, void* y, int n, int c_in, int d_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, int dilation_t, int dilation_h, int dilation_w, void* ndhwc_scratch, size_t ndhwc_scratch_bytes, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv3dEx", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult cudnn_conv3d_f32_ex(const void* x, const void* w, void* y, int n, int c_in, int d_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, int dilation_t, int dilation_h, int dilation_w, void* ndhwc_scratch, size_t ndhwc_scratch_bytes, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv3dNdhwc", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cudnn_conv3d_ndhwc_bf16(const void* x_ndhwc, const void* w_ndhwc, void* y_ndhwc, int n, int c_in, int d_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, int dilation_t, int dilation_h, int dilation_w, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv3dNdhwc", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult cudnn_conv3d_ndhwc_f16(const void* x_ndhwc, const void* w_ndhwc, void* y_ndhwc, int n, int c_in, int d_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, int dilation_t, int dilation_h, int dilation_w, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv3dNdhwc", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult cudnn_conv3d_ndhwc_f32(const void* x_ndhwc, const void* w_ndhwc, void* y_ndhwc, int n, int c_in, int d_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, int dilation_t, int dilation_h, int dilation_w, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnConv3dWorkspaceBytes", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT int64_t cudnn_conv3d_workspace_bytes(int n, int c_in, int d_in, int h_in, int w_in, int c_out, int kt, int kh, int kw, int stride_t, int stride_h, int stride_w, int pad_t_left, int pad_t_right, int pad_h, int pad_w, int dilation_t, int dilation_h, int dilation_w, int is_f32, int is_ndhwc, size_t* out_ndhwc_scratch_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnAvailable", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT int cudnn_sdpa_available(void);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpaBf16Ex", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cudnn_sdpa_bf16_ex(const void* q, const void* k, const void* v, void* out, int batch, int h_q, int h_kv, int seq_q, int seq_k, int head_dim, int64_t q_batch_stride, int64_t q_seq_stride, int64_t k_batch_stride, int64_t k_seq_stride, int64_t v_batch_stride, int64_t v_seq_stride, int64_t o_batch_stride, int64_t o_seq_stride, float scale, int causal, const void* bias, int bias_b, int bias_h, int bias_q, int bias_k, int bias_is_f32, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpa", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cudnn_sdpa_bf16(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpa", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult cudnn_sdpa_causal_bf16(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpa", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult cudnn_sdpa_causal_f16(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpaPrepare", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT CuResult cudnn_sdpa_causal_prepare(int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpaBf16Ex", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult cudnn_sdpa_f16_ex(const void* q, const void* k, const void* v, void* out, int batch, int h_q, int h_kv, int seq_q, int seq_k, int head_dim, int64_t q_batch_stride, int64_t q_seq_stride, int64_t k_batch_stride, int64_t k_seq_stride, int64_t v_batch_stride, int64_t v_seq_stride, int64_t o_batch_stride, int64_t o_seq_stride, float scale, int causal, const void* bias, int bias_b, int bias_h, int bias_q, int bias_k, int bias_is_f32, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpa", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult cudnn_sdpa_f16(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpaWorkspaceBytes", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT int64_t cudnn_sdpa_f16_workspace_bytes(int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, int causal);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpaPrepare", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT CuResult cudnn_sdpa_prepare(int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpaPrepareDesc", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all", required_symbol = true)
STRASSEN_EXPORT CuResult cudnn_sdpa_prepare_desc(const StrassenCudnnSdpaDesc* desc, size_t* out_workspace_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSdpaWorkspaceBytes", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT int64_t cudnn_sdpa_workspace_bytes(int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, int causal);

STRASSEN_KERNEL(fn_type = "FnStrassenCudnnSetCacheDir", unit = "shims/cudnn_fe.cpp", group = "cudnn", precision = "cudnn", sm = "all", os = "all")
STRASSEN_EXPORT CuResult cudnn_set_cache_dir(const uint8_t* path_utf8, size_t path_len);

STRASSEN_KERNEL(fn_type = "FnStrassenDeformIm2Col", unit = "custom/conv2d.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult deformable_im2col_bf16(const void* input, const void* offset, const void* mask, void* col, int batch, int c_in, int h_in, int w_in, int k_h, int k_w, int pad_h, int pad_w, int stride_h, int stride_w, int dil_h, int dil_w, int offset_groups, int h_out, int w_out, int h_out_start, int strip_h, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenDeformIm2Col", unit = "custom/conv2d.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult deformable_im2col_f32(const void* input, const void* offset, const void* mask, void* col, int batch, int c_in, int h_in, int w_in, int k_h, int k_w, int pad_h, int pad_w, int stride_h, int stride_w, int dil_h, int dil_w, int offset_groups, int h_out, int w_out, int h_out_start, int strip_h, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenEulerStepBf16", unit = "custom/sampling.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult euler_step_bf16(void* x, const void* pred, float dt, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFlashSdpaBf16", unit = "custom/flash_attention.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult flash_attention_bf16(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFlashSdpaBf16", unit = "custom/flash_attention.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "head_dim_128")
STRASSEN_EXPORT CuResult flash_attention_d128(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFlashSdpaBf16", unit = "custom/flash_attention.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16,head_dim_128,causal")
STRASSEN_EXPORT CuResult flash_attention_d128_causal(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFlashSdpaHd512Bf16", unit = "custom/flash_attention.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16,head_dim_512")
STRASSEN_EXPORT CuResult flash_attention_d512_bf16(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFlashSdpaHd512Bf16", unit = "custom/flash_attention.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16,head_dim_512")
STRASSEN_EXPORT CuResult flash_attention_d512_f16(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFlashSdpaBf16", unit = "custom/flash_attention.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult flash_attention_f16(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFlashSdpaBf16", unit = "custom/flash_attention_fp16acc.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult flash_attention_fp16acc(const void* q, const void* k, const void* v, void* out, int batch, int heads, int seq_q, int seq_k, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int64_t v_seq_stride, int64_t o_seq_stride, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedGateResidualBf16", unit = "custom/residual.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult gated_residual_bf16(void* out, const void* residual, const void* x, const void* gate, int64_t rows, int cols, int64_t rows_per_gate, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedGateResidualBf16", unit = "custom/residual.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult gated_residual_f16(void* out, const void* residual, const void* x, const void* gate, int64_t rows, int cols, int64_t rows_per_gate, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGatherRowsBf16", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult gather_rows_bf16(const void* src, const int32_t* indices, void* out, int64_t num_out_rows, int cols, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGegluBf16", unit = "custom/activation.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult geglu_bf16(const void* proj, void* out, int64_t rows, int inner_dim, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGeluTanhBf16", unit = "custom/activation.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult gelu_tanh_bf16(const void* x, void* out, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCutlassFp8GemmEvtResGateSm120", unit = "custom/gemm_fp8_gated_residual_tma.cu", group = "quant", precision = "cutlass", sm = "sm120,sm121", os = "all", domain = "fp8_e4m3", optional = true, guard = "GEMM_FP8_GATED_RESIDUAL_TMA")
STRASSEN_EXPORT CuResult gemm_fp8_gated_residual_tma(const void* a_fp8, const void* b_fp8, const float* scale_a, const float* scale_b, const void* bias, const void* gate, const void* residual, void* out, int64_t ldr, int64_t ldo, bool out_half, bool tanh_gate, int m, int n, int k, int sms, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCutlassFp8GemmEvtWorkspaceBytes", unit = "custom/gemm_fp8_gated_residual_tma.cu", group = "quant", precision = "cutlass", sm = "sm120,sm121", os = "all", domain = "fp8_e4m3", optional = true, guard = "GEMM_FP8_GATED_RESIDUAL_TMA")
STRASSEN_EXPORT CuResult gemm_fp8_gated_residual_tma_workspace_bytes(int m, int n, int k, bool out_half, bool has_residual, bool tanh_gate, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenFp8Gemm", unit = "adapted/gemm_fp8_tma.cu", group = "quant", precision = "cutlass", sm = "sm90,sm100,sm103,sm120,sm121", os = "all", domain = "fp8_e4m3", optional = true, guard = "GEMM_FP8_TMA", required_symbol = true)
STRASSEN_EXPORT CuResult gemm_fp8_tma(const void* q, const void* w, const float* scales, const float* w_scale, const void* bias, void* out, int64_t ldo, bool out_half, int m, int n, int k, int sms, int config, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnCozyInt8MmaSyncGemm", unit = "adapted/gemm_int8_mma.cu", group = "quant", precision = "cutlass", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "int8", optional = true, guard = "GEMM_INT8_MMA", required_symbol = true)
STRASSEN_EXPORT CuResult gemm_int8_mma(const int8_t* q, const int8_t* w, const float* scales, const float* w_scale, const void* bias, void* out, int64_t ldo, bool out_half, int m, int n, int k, int sms, int config, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenInt8TmaGemm", unit = "adapted/gemm_int8_tma.cu", group = "quant", precision = "cutlass", sm = "sm90,sm100", os = "linux", domain = "int8", optional = true, guard = "GEMM_INT8_TMA", required_symbol = true)
STRASSEN_EXPORT CuResult gemm_int8_tma(const int8_t* q, const int8_t* w, const float* scales, const float* w_scale, const void* bias, void* out, int64_t ldo, bool out_half, int m, int n, int k, int sms, int config, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenNvfp4Gemm", unit = "custom/gemm_nvfp4.cu", group = "quant", precision = "ieee", sm = "sm100,sm103,sm120,sm121", os = "all", domain = "nvfp4_e2m1", required_symbol = true)
STRASSEN_EXPORT CuResult gemm_nvfp4(const void* x, bool x_half, const uint8_t* w, const uint8_t* w_scale, const float* w_scale_2, const void* bias, void* out, bool out_half, int m, int n, int k, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenNvfp4Sm100Available", unit = "custom/gemm_nvfp4_tcgen05.cu", group = "quant", precision = "cutlass", sm = "sm100,sm103", os = "all", domain = "nvfp4_e2m1")
STRASSEN_EXPORT int gemm_nvfp4_tcgen05_available(void);

STRASSEN_KERNEL(fn_type = "FnStrassenNvfp4Sm100Gemm", unit = "custom/gemm_nvfp4_tcgen05.cu", group = "quant", precision = "cutlass", sm = "sm100,sm103", os = "all", domain = "nvfp4_e2m1")
STRASSEN_EXPORT CuResult gemm_nvfp4_tcgen05(const void* x, bool x_half, const uint8_t* w, const uint8_t* w_scale, const float* w_scale_2, const void* bias, void* out, bool out_half, bool w_scale_preswizzled, int m, int n, int k, void* workspace, size_t workspace_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenNvfp4Sm100SwizzledScaleBytes", unit = "custom/gemm_nvfp4_tcgen05.cu", group = "quant", precision = "cutlass", sm = "sm100,sm103", os = "all", domain = "nvfp4_e2m1")
STRASSEN_EXPORT CuResult gemm_nvfp4_tcgen05_swizzled_scale_bytes(int rows, int k, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenNvfp4Sm100SwizzleScales", unit = "custom/gemm_nvfp4_tcgen05.cu", group = "quant", precision = "cutlass", sm = "sm100,sm103", os = "all", domain = "nvfp4_e2m1")
STRASSEN_EXPORT CuResult gemm_nvfp4_tcgen05_swizzle_scales(const uint8_t* src_linear, uint8_t* dst_swizzled, int rows, int k, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenNvfp4Sm100WorkspaceBytes", unit = "custom/gemm_nvfp4_tcgen05.cu", group = "quant", precision = "cutlass", sm = "sm100,sm103", os = "all", domain = "nvfp4_e2m1")
STRASSEN_EXPORT CuResult gemm_nvfp4_tcgen05_workspace_bytes(int m, int n, int k, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenW4A8Gemm", unit = "custom/gemm_w4a8_mma.cu", group = "quant", precision = "ieee", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "w4a8_group16", optional = true, guard = "GEMM_W4A8_MMA", required_symbol = true)
STRASSEN_EXPORT CuResult gemm_w4a8_mma(const int8_t* q, const uint8_t* w, const uint8_t* s, const float* codebook, const float* scales, const float* w_scale, const void* bias, void* out, bool out_half, int m, int n, int k, int config, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnCozyInt8Gemv", unit = "custom/quantize_activations.cu", group = "quant", precision = "ieee", sm = "all", os = "all", domain = "int8", required_symbol = true)
STRASSEN_EXPORT CuResult gemv_int8_hadamard(const void* x, bool x_half, const int8_t* w, const float* w_scale, const void* bias, void* out, bool out_half, int m, int n, int k, int sms, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAdaptiveAvgPool2d1x1", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult global_avg_pool2d_bf16(const void* x, void* out, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAdaptiveAvgPool2d1x1", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult global_avg_pool2d_f16(const void* x, void* out, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAdaptiveAvgPool2d1x1", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult global_avg_pool2d_f32(const void* x, void* out, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGroupNormBf16", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult group_norm_bf16(const void* x, const void* weight, const void* bias, void* out, int batch, int channels, int64_t hw, int groups, float eps, int apply_silu, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGroupNormBf16", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult group_norm_f16(const void* x, const void* weight, const void* bias, void* out, int batch, int channels, int64_t hw, int groups, float eps, int apply_silu, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGroupNormBf16", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult group_norm_f32(const void* x, const void* weight, const void* bias, void* out, int batch, int channels, int64_t hw, int groups, float eps, int apply_silu, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCkGroupNormPad3d", unit = "shims/comfy_kitchen.cu", group = "quant", precision = "comfy_kitchen", sm = "all", os = "all", optional = true, guard = "COMFY_KITCHEN_GROUP_NORM_PAD3D", required_symbol = true)
STRASSEN_EXPORT CuResult group_norm_silu_pad3d(const void* x, const void* gamma, const void* beta, void* out, void* workspace, size_t workspace_bytes, const void* stats_in, int batch, int channels, int t_in, int h_in, int w_in, int groups, float eps, int pad_left, int pad_right, int pad_top, int pad_bottom, int pad_front, int silu, int zero_pad, int64_t row_stride, int dtype_code, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCkGroupNormPad3dWorkspaceBytes", unit = "shims/comfy_kitchen.cu", group = "quant", precision = "comfy_kitchen", sm = "all", os = "all", optional = true, guard = "COMFY_KITCHEN_GROUP_NORM_PAD3D", required_symbol = true)
STRASSEN_EXPORT CuResult group_norm_silu_pad3d_workspace_bytes(int batch, int channels, int t_in, int h_in, int w_in, int groups, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenConv8Quant", unit = "custom/conv3d_int8_mma.cu", group = "quant", precision = "fast_math", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "int8", optional = true, guard = "CONV3D_INT8_MMA")
STRASSEN_EXPORT CuResult group_norm_silu_quantize_int8(const void* x, const float* a, const float* b, int8_t* q, float* qs, int64_t voxels, int64_t per_n, bool silu, bool half, int sms, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenCkGroupNormStats3d", unit = "shims/comfy_kitchen.cu", group = "quant", precision = "comfy_kitchen", sm = "all", os = "all", optional = true, guard = "COMFY_KITCHEN_GROUP_NORM_PAD3D", required_symbol = true)
STRASSEN_EXPORT CuResult group_norm_stats_3d(const void* x, void* workspace, size_t workspace_bytes, void* stats, int batch, int channels, int t_in, int h_in, int w_in, int groups, float eps, int64_t row_stride, int dtype_code, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenIm2Col1dF32", unit = "custom/conv1d.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult im2col_1d_f32(const float* x, float* col, int c_in, int l_in, int batch_idx, int c_in_start, int cin_g, int ox_start, int l_tile, int kernel, int stride, int pad_left, int dilation, int pad_mode, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenIm2ColNchwStripBf16", unit = "custom/conv2d.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult im2col_bf16(const void* x, void* col, int batch, int c_in, int h_in, int w_in, int k_h, int k_w, int pad_h, int pad_w, int stride_h, int stride_w, int h_out_start, int strip_h, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenIm2ColNchwStripBf16", unit = "custom/conv2d.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult im2col_f16(const void* x, void* col, int batch, int c_in, int h_in, int w_in, int k_h, int k_w, int pad_h, int pad_w, int stride_h, int stride_w, int h_out_start, int strip_h, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenIm2ColNchwStripF32", unit = "custom/conv2d.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult im2col_f32(const void* x, void* col, int batch, int c_in, int h_in, int w_in, int k_h, int k_w, int pad_h, int pad_w, int stride_h, int stride_w, int dil_h, int dil_w, int h_out_start, int strip_h, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBilinearInterpolateNchw", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult interpolate_bicubic_bf16(const void* src, void* dst, int batch, int channels, int in_h, int in_w, int out_h, int out_w, int align_corners, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBilinearInterpolateNchw", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult interpolate_bicubic_f16(const void* src, void* dst, int batch, int channels, int in_h, int in_w, int out_h, int out_w, int align_corners, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBilinearInterpolateNchw", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult interpolate_bicubic_f32(const void* src, void* dst, int batch, int channels, int in_h, int in_w, int out_h, int out_w, int align_corners, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBilinearInterpolateNchw", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult interpolate_bilinear_bf16(const void* src, void* dst, int batch, int channels, int in_h, int in_w, int out_h, int out_w, int align_corners, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBilinearInterpolateNchw", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult interpolate_bilinear_f16(const void* src, void* dst, int batch, int channels, int in_h, int in_w, int out_h, int out_w, int align_corners, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBilinearInterpolateNchw", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult interpolate_bilinear_f32(const void* src, void* dst, int batch, int channels, int in_h, int in_w, int out_h, int out_w, int align_corners, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenKvDequantizeFp8E4m3", unit = "custom/kv_fp8.cu", group = "quant", precision = "ieee", sm = "all", os = "all", domain = "fp8_e4m3")
STRASSEN_EXPORT CuResult kv_dequantize_fp8_e4m3(const uint8_t* src_fp8, const float* src_scales, void* dst, int32_t dst_dtype, int64_t outer_count, int64_t seq_len, int64_t heads, int64_t head_dim, int32_t layout_bhsd, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenKvQuantizeFp8E4m3", unit = "custom/kv_fp8.cu", group = "quant", precision = "ieee", sm = "all", os = "all", domain = "fp8_e4m3")
STRASSEN_EXPORT CuResult kv_quantize_fp8_e4m3(const void* src, uint8_t* dst_fp8, float* dst_scales, int32_t src_dtype, int64_t outer_count, int64_t seq_len, int64_t heads, int64_t head_dim, int32_t layout_bhsd, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenL2NormalizeRowsF32", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult l2_normalize_f32(const void* src, void* dst, int64_t rows, int cols, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLayerNormAffineBf16", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult layer_norm_bf16(const void* x, const void* weight, const void* bias, void* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLayerNormAffineBf16", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult layer_norm_f16(const void* x, const void* weight, const void* bias, void* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLayerNormAffineF32", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult layer_norm_f32(const void* x, const void* weight, const void* bias, void* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLayerScaleResidualBf16F32", unit = "custom/residual.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all", domain = "bf16,f32")
STRASSEN_EXPORT CuResult layer_scale_residual_bf16_f32(void* x, const void* y, const float* scale, int64_t rows, int dim, int act_is_fp32, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLayerScaleResidualF16F32", unit = "custom/residual.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all", domain = "f16,f32")
STRASSEN_EXPORT CuResult layer_scale_residual_f16_f32(void* x, const void* y, const float* scale, int64_t rows, int dim, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLokrExpandChunk", unit = "custom/lora_bake.cu", group = "quant", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult lokr_expand_chunk(const float* w1, const float* w2, const int32_t* row_indices, void* out, int32_t out_is_bf16, int32_t accumulate, int32_t row_start, int32_t chunk_rows, int32_t w1_rows, int32_t w1_cols, int32_t w2_rows, int32_t w2_cols, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLoraBakeFp8Rowwise", unit = "custom/lora_bake.cu", group = "quant", precision = "ieee", sm = "all", os = "all", domain = "fp8_e4m3")
STRASSEN_EXPORT CuResult lora_bake_fp8_rowwise(const uint8_t* src_weight, const float* src_scale, uint8_t* dst_weight, float* dst_scale, int32_t rows, int32_t cols, const StrassenLoraBakeDelta* delta, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLoraBakeInt8Convrot", unit = "custom/lora_bake.cu", group = "quant", precision = "ieee", sm = "all", os = "all", domain = "int8")
STRASSEN_EXPORT CuResult lora_bake_int8_hadamard(const int8_t* src_weight, const float* src_scale, int8_t* dst_weight, float* dst_scale, int32_t rows, int32_t cols, const StrassenLoraBakeDelta* delta, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLoraBakeNvfp4", unit = "custom/lora_bake.cu", group = "quant", precision = "ieee", sm = "all", os = "all", domain = "nvfp4_e2m1")
STRASSEN_EXPORT CuResult lora_bake_nvfp4(const uint8_t* src_weight, const uint8_t* src_scale, const float* src_scale_2, uint8_t* dst_weight, uint8_t* dst_scale, float* dst_scale_2, float* global_amax_scratch, int32_t rows, int32_t cols, const StrassenLoraBakeDelta* delta, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenAffineModulateBf16", unit = "custom/adaln.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult modulate_f16(const void* x, const void* shift, const void* scale, void* out, int64_t rows, int dim, int64_t rows_per_frame, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMoeCombineBf16", unit = "custom/moe.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult moe_combine(const void* expert_out, const int32_t* tok_pos, const float* tok_weight, void* out, int64_t num_tokens, int top_k, int cols, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMoeGroupedGemmBf16", unit = "custom/moe.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult moe_grouped_gemm(const void* x_sorted, const void* weights_stacked, const void* const* weight_ptrs, const void* biases_stacked, const void* const* bias_ptrs, const int32_t* expert_offsets, void* y_sorted, int num_experts, int total_tokens, int n_out, int k_in, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMoeGroupedGemmSwigluBf16", unit = "custom/moe.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult moe_grouped_gemm_swiglu(const void* x_sorted, const void* weights_stacked, const void* const* weight_ptrs, const void* biases_stacked, const void* const* bias_ptrs, const int32_t* expert_offsets, void* y_sorted, int num_experts, int total_tokens, int inter_dim, int k_in, int gate_first, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMoePermuteIndicesI32", unit = "custom/moe.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult moe_permute(const int32_t* topk_indices, const float* topk_weights, const int32_t* expert_counts, int32_t* expert_offsets, int32_t* sorted_token_indices, float* sorted_weights, int32_t* inv_pos, int num_tokens, int num_experts, int top_k, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMoeRouteTopkF32", unit = "custom/moe.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult moe_topk_softmax(const float* logits, int32_t* topk_indices, float* topk_weights, int32_t* expert_counts, int num_tokens, int num_experts, int top_k, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMul", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult mul_bf16(const void* a, const void* b, void* out, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMul", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult mul_f16(const void* a, const void* b, void* out, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMul", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult mul_f32(const void* a, const void* b, void* out, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLayoutPermuteBf16", unit = "custom/layout.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult nchw_to_nhwc_bf16(const void* src, void* dst, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenNchwToRgb8", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult nchw_to_rgb8_bf16(const void* src, void* dst, int batch, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenNchwToRgb8", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult nchw_to_rgb8_f16(const void* src, void* dst, int batch, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenNchwToRgb8", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult nchw_to_rgb8_f32(const void* src, void* dst, int batch, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenTransposePack1dF32", unit = "custom/layout.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult ncl_to_nlc_f32(const float* x, float* x_t, int c_in, int l_in, int batch_idx, int c_in_start, int cin_g, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenNa3d", unit = "shims/comfy_kitchen.cu", group = "attn_sol", precision = "comfy_kitchen", sm = "all", os = "all", head_dims = "16,32,48,64,128", optional = true, guard = "COMFY_KITCHEN_NA3D", required_symbol = true)
STRASSEN_EXPORT CuResult neighborhood_attention_3d(const void* q, const void* k, const void* v, void* out, int batch, int t_size, int h_size, int w_size, int num_heads, int head_dim, int kt, int kh, int kw, int causal_t, int causal_h, int causal_w, float scale, int dtype_code, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBiasNhwcToNchwStripBf16", unit = "custom/layout.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult nhwc_to_nchw_add_bias_bf16(const void* src_nhwc, const void* bias, void* dst_nchw, int batch, int c_out, int h_out, int w_out, int h_out_start, int strip_h, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBiasNhwcToNchwStripBf16", unit = "custom/layout.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult nhwc_to_nchw_add_bias_f16(const void* src_nhwc, const void* bias, void* dst_nchw, int batch, int c_out, int h_out, int w_out, int h_out_start, int strip_h, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenBiasNhwcToNchwStripF32", unit = "custom/layout.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult nhwc_to_nchw_add_bias_f32(const void* src_nhwc, const void* bias, void* dst_nchw, int batch, int c_out, int h_out, int w_out, int h_out_start, int strip_h, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenLayoutPermuteBf16", unit = "custom/layout.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult nhwc_to_nchw_bf16(const void* src, void* dst, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenTransposeAddBias1dF32", unit = "custom/layout.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult nlc_to_ncl_add_bias_f32(const float* y_t, const float* bias, float* out, int c_out, int l_out, int batch_idx, int c_out_start, int cout_g, int ox_start, int l_tile, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenPad1dReplicate", unit = "custom/layout.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult pad_replicate_1d(const void* src, void* dst, int batch, int channels, int l_in, int pad_left, int pad_right, int elem_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedQkRmsNormRopeBf16", unit = "custom/rope.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult qk_norm_rope_bf16(void* q, void* k, const void* q_weight, const void* k_weight, const float* cos_table, const float* sin_table, int batch, int seq, int heads, int head_dim, int rotary_dim, int64_t q_seq_stride, int64_t k_seq_stride, int interleaved, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedQkRmsNormRopeBf16WF32", unit = "custom/rope.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult qk_norm_rope_bf16_w_f32(void* q, void* k, const float* q_weight, const float* k_weight, const float* cos_table, const float* sin_table, int batch, int seq, int heads, int head_dim, int rotary_dim, int64_t q_seq_stride, int64_t k_seq_stride, int interleaved, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedRmsNormRopeSplitPerHeadBf16", unit = "custom/rope.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult qk_norm_rope_split_per_head_bf16(void* q, void* k, const void* q_weight, const void* k_weight, const float* cos_table, const float* sin_table, int batch, int seq, int heads, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenQkRmsNormBf16", unit = "custom/norm.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult qk_rms_norm_bf16(const void* x, const void* weight, void* out, int64_t tokens, int heads, int head_dim, int64_t token_stride, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedQkvNormRopeBf16", unit = "custom/qkv_norm_rope_quantize.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult qkv_norm_rope_bf16(const void* qkv, const void* q_norm_w, const void* k_norm_w, const float* cos_table, const float* sin_table, void* q_out, void* k_out, void* v_out, int batch, int seq, int heads_q, int heads_kv, int head_dim, int rotary_dim, int64_t qkv_seq_stride, int norm_mode, int interleaved, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedQkvNormRopeQuantInt8", unit = "custom/qkv_norm_rope_quantize.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "int8")
STRASSEN_EXPORT CuResult qkv_norm_rope_quantize_int8(const void* qkv, const void* q_norm_w, const void* k_norm_w, const float* cos_table, const float* sin_table, const float* k_mean, int8_t* q_i8_out, float* q_scale_out, int8_t* k_i8_out, float* k_scale_out, void* v_out, int batch, int seq, int heads_q, int heads_kv, int head_dim, int rotary_dim, int64_t qkv_seq_stride, int norm_mode, int interleaved, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedBlocksWorkspaceBytes", unit = "custom/qkv_norm_rope_quantize.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult qkv_norm_rope_quantize_workspace_bytes(int op_kind, int batch, int seq, int heads_q, int heads_kv, int head_dim, int cols, size_t* out_bytes);

STRASSEN_KERNEL(fn_type = "FnCozyFp8Quantize", unit = "custom/quantize_activations.cu", group = "quant", precision = "ieee", sm = "all", os = "all", domain = "fp8_e4m3", required_symbol = true)
STRASSEN_EXPORT CuResult quantize_fp8_rowwise(const void* x, bool x_half, void* q, float* scales, int m, int k, const CozyInt8Prologue* prologue, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnCozyInt8RotateQuantize", unit = "custom/quantize_activations.cu", group = "quant", precision = "ieee", sm = "all", os = "all", domain = "int8", required_symbol = true)
STRASSEN_EXPORT CuResult quantize_int8_hadamard(const void* x, bool x_half, int8_t* q, float* scales, int m, int k, const CozyInt8Prologue* prologue, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenKaiserSincResample1dF32", unit = "custom/resample.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult resample_1d_sinc_f32(const float* x, const float* filter, float* out, int batch, int channels, int l_in, int filter_len, int ratio, int upsample, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedResidualRmsNormAdalnBf16", unit = "custom/residual_rms_norm_adaln_quantize.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult residual_rms_norm_adaln_bf16(void* updated_res_out, void* out, const void* residual, const void* x, const void* gate, const void* weight, const void* shift, const void* scale, int64_t rows, int cols, int64_t rows_per_gate, int64_t rows_per_mod, int gate_mode, int zero_center, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedResidualRmsNormAdalnFp8", unit = "custom/residual_rms_norm_adaln_quantize.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "fp8_e4m3")
STRASSEN_EXPORT CuResult residual_rms_norm_adaln_quantize_fp8(void* updated_res_out, void* fp8_out, float* row_scales_out, void* bf16_out_opt, const void* residual, const void* x, const void* gate, const void* weight, const void* shift, const void* scale, int64_t rows, int cols, int64_t rows_per_gate, int64_t rows_per_mod, int gate_mode, int zero_center, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedResidualRmsNormAdalnInt8", unit = "custom/residual_rms_norm_adaln_quantize.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "int8", required_symbol = true)
STRASSEN_EXPORT CuResult residual_rms_norm_adaln_quantize_int8(void* updated_res_out, int8_t* int8_out, float* row_scales_out, void* bf16_out_opt, const void* residual, const void* x, const void* gate, const void* weight, const void* shift, const void* scale, int64_t rows, int cols, int64_t rows_per_gate, int64_t rows_per_mod, int gate_mode, int zero_center, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedRmsNormAdalnInt8", unit = "custom/residual_rms_norm_adaln_quantize.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "int8", required_symbol = true)
STRASSEN_EXPORT CuResult rms_norm_adaln_quantize_int8(int8_t* int8_out, float* row_scales_out, void* bf16_out_opt, const void* x, const void* weight, const void* shift, const void* scale, int64_t rows, int cols, int64_t rows_per_mod, int zero_center, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenRmsNormBf16", unit = "custom/norm.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult rms_norm_bf16(const void* x, const void* weight, void* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenRmsNormBf16", unit = "custom/norm.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult rms_norm_f16(const void* x, const void* weight, void* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenRmsNormFp32", unit = "custom/norm.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult rms_norm_f32(const float* x, const float* weight, float* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenZeroCenterRmsNormBf16", unit = "custom/norm.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult rms_norm_zero_centered_bf16(const void* x, const void* weight, void* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenZeroCenterRmsNormBf16", unit = "custom/norm.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult rms_norm_zero_centered_f16(const void* x, const void* weight, void* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenZeroCenterRmsNormF32", unit = "custom/norm.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult rms_norm_zero_centered_f32(const float* x, const float* weight, float* out, int64_t rows, int dim, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenRope4dBf16", unit = "custom/rope.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult rope_4d_bf16(void* q, void* k, const float* cos_table, const float* sin_table, int batch, int seq, int heads, int head_dim, int64_t q_seq_stride, int64_t k_seq_stride, int interleaved, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenVitRopeNdF32Bf16", unit = "custom/rope.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT CuResult rope_nd(void* q, void* k, const float* cos_table, const float* sin_table, int batch, int seq, int num_suffix_tokens, int heads, int head_dim, int rot_dim, int64_t q_seq_stride, int64_t k_seq_stride, int interleaved, int is_fp32, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenVitRopeNdF16", unit = "custom/rope.cu", group = "vae_3d", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult rope_nd_f16(void* q, void* k, const float* cos_table, const float* sin_table, int batch, int seq, int num_suffix_tokens, int heads, int head_dim, int rot_dim, int64_t q_seq_stride, int64_t k_seq_stride, int interleaved, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenScaleBf16", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult scale_bf16(const void* src, void* dst, float scale, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenScaleSoftmaxRowsF32", unit = "custom/norm.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult scaled_softmax_f32(void* x, const float* scales, int batch, int num_heads, int rows_per_head, int cols, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenScaleBf16", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult scale_f16(const void* src, void* dst, float scale, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenScaleF32Inplace", unit = "custom/elementwise.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult scale_f32(float* x, float scale, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenSigmoidMulBf16", unit = "custom/activation.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult sigmoid_gate_bf16(const void* x, const void* gate, void* out, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenSiluBf16", unit = "custom/activation.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult silu_bf16(const void* x, void* out, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenSiluBf16", unit = "custom/activation.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult silu_f16(const void* x, void* out, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenSiluF32", unit = "custom/activation.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult silu_f32(const float* x, float* out, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenSituBf16", unit = "custom/activation.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult situ_bf16(const void* gate_up, const void* up, void* out, int64_t rows, int inner_dim, int64_t in_row_stride, int64_t out_row_stride, int gate_first, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenSnakeBetaF32", unit = "custom/activation.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult snake_beta_f32(const float* x, const float* alpha, const float* beta, float* out, int batch, int channels, int64_t length, int alpha_logscale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenSnake1dF32", unit = "custom/activation.cu", group = "audio_f32", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult snake_f32(const float* x, const float* alpha, float* out, int batch, int channels, int64_t length, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenRowSoftmaxBf16", unit = "custom/norm.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult softmax_bf16(void* data, int64_t rows, int cols, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenRowSoftmaxBf16", unit = "custom/norm.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult softmax_f16(void* data, int64_t rows, int cols, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMulSpatialGateNchw", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult spatial_gate_bf16(const void* x, const void* gate, void* out, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMulSpatialGateNchw", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult spatial_gate_f16(const void* x, const void* gate, void* out, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMulSpatialGateNchw", unit = "custom/elementwise.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult spatial_gate_f32(const void* x, const void* gate, void* out, int batch, int channels, int64_t hw, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenArgmaxF32", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f32,i32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_argmax_f32(const float* logits, int32_t vocab_size, int32_t* dst_token_id, float* scratch_vals, int32_t* scratch_idxs, int32_t max_blocks, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGdnDecayGate", unit = "custom/activation.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f32,bf16,f16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_gdn_decay_gate(const float* a, const void* a_log, const void* dt_bias, const float* b_opt, float* g_out, float* beta_out_opt, int64_t rows, int32_t num_v_heads, int32_t a_log_dtype, int32_t dt_bias_dtype, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlFattnVec", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,f16,bf16,q8_0,q4_0,f8_e4m3", head_dims = "64,128,256", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_fattn_vec(const StrassenGgmlFattnVecDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlFattnVecWorkspaceBytes", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,f16,bf16,q8_0,q4_0,f8_e4m3", head_dims = "64,128,256", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_fattn_vec_workspace_bytes(const StrassenGgmlFattnVecDesc* desc, size_t* out_bytes, int32_t* out_parallel_blocks);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlGdn", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32", head_dims = "16,32,64,128", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_gdn(const StrassenGgmlGdnDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlGetRows", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,f16,bf16,q4_k,q5_k,q6_k,q8_0,q5_0,q5_1,q4_0,q4_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_get_rows(const void* src0, int32_t src0_type, const int32_t* ids, void* dst, int32_t dst_type, int64_t ne00, size_t nb01, size_t nb02, size_t nb03, int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12, size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlKvScatter", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,f16,bf16,q8_0,q4_0,f8_e4m3", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_kv_scatter(const float* k_src, const float* v_src, const int32_t* d_pos, void* k_cache, void* v_cache, int32_t kv_type, int32_t n_seqs, int32_t n_q, int32_t n_head_kv, int32_t head_dim, int32_t kv_capacity, int32_t is_ring, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlMmidPlan", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "i32,f32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_mmid_plan(const int32_t* ids, int32_t* ids_src1, int32_t* ids_dst, void* tile_spec, int32_t n_experts, int32_t n_tokens, int32_t n_expert_used, int32_t nchannels_y, int32_t tile_width, int32_t si1, int32_t sis1, int32_t write_inverse, float* dst, int32_t nrows, int64_t stride_channel_dst, int64_t stride_col_dst, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlMmq", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "q4_k,q5_k,q6_k,q8_0,q5_0,q5_1,q4_0,q4_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_mmq(const StrassenGgmlMmqDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlMmqWorkspaceBytes", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "q4_k,q5_k,q6_k,q8_0,q5_0,q5_1,q4_0,q4_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_mmq_workspace_bytes(int32_t weight_type, int32_t ncols_x, int32_t nrows_x, int32_t ncols_opt, int32_t ntj_override, int32_t nchannels_y, int32_t nsamples_y, int32_t has_fusion, size_t* out_fixup_bytes, int32_t* out_j_best, size_t* out_src1_pad_bytes);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlMmvq", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "q4_k,q5_k,q6_k,q8_0,q5_0,q5_1,q4_0,q4_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_mmvq(const StrassenGgmlMmvqDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlGroupedRmsNormQ81", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "ieee", sm = "all", os = "all", domain = "f32,f16,bf16,q8_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_grouped_rms_norm_q8_1(const void* x, int32_t x_dtype, const void* weight, int32_t weight_dtype, float eps, int32_t add_one, int32_t n_tokens, int32_t hc, int32_t d, int32_t nblocks_padded, void* dst_q8_1_opt, void* dst_norm_opt, int32_t dst_norm_dtype, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlHcPreGated", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,bf16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_hc_pre_gated(const void* x, const void* gate, void* dst, int32_t dtype, int32_t n_embd, int32_t hc, int32_t n_tokens, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlHcPostAdd", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,bf16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_hc_post_add(const void* block_out, const void* residual, const void* raw_inject, void* dst, int32_t dtype, int32_t n_embd, int32_t hc, int32_t n_tokens, float gate_scale_out, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlLightningIndexer", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,i32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_lightning_indexer(const float* q, const float* k_pooled, const int32_t* d_pos, float* scores_out, int32_t n_tokens, int32_t n_idx_heads, int32_t idx_dim, int32_t n_pools, int32_t kpool, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlQsaScatterAndPoolNorm", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "ieee", sm = "all", os = "all", domain = "f32,f16,bf16,i32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_qsa_scatter_and_pool_norm(const float* k_raw, const int32_t* d_pos, const void* k_norm_w, int32_t k_norm_dtype, float eps, int32_t add_one, float* key_cache, float* new_pool_scratch, int32_t* new_pool_ids_out, int32_t* new_pool_pos4_out, int32_t m, int32_t idx_dim, int32_t kpool, int32_t kv_capacity, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlQsaScatterPooled", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "ieee", sm = "all", os = "all", domain = "f32,i32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_qsa_scatter_pooled(const float* new_pool_scratch, const int32_t* new_pool_ids, float* pooled_keys, int32_t m, int32_t idx_dim, int32_t max_pools, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlQsaPackTopkBlocks", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "ieee", sm = "all", os = "all", domain = "f32,i32", max_spill_bytes = 0, required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_qsa_pack_topk_blocks(const int32_t* top_k_ids, const float* scores, const int32_t* d_pos, int32_t* blocks_out, int32_t m, int32_t n_pools, int32_t top_k_blocks, int32_t top_k_stride, int32_t kpool, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenQsaSparseAttention", unit = "custom/qsa_sparse_attention.cu", group = "attention", precision = "ieee", sm = "all", os = "all", domain = "bf16,f16,f32,i32", head_dims = "64,128,256", max_spill_bytes = 0, required_symbol = true)
STRASSEN_EXPORT CuResult strassen_qsa_sparse_attention(const StrassenQsaSparseAttnDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlQuantizeMmqQ81", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,bf16,q8_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_quantize_mmq_q8_1(const void* x, int32_t x_type, const int32_t* ids, void* vy, int32_t weight_type, int64_t ne00, int64_t s01, int64_t s02, int64_t s03, int64_t ne0_padded, int64_t ne1, int64_t ne2, int64_t ne3, int32_t scatter_dedup, int32_t n_expert_used, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlQuantizeQ81", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,bf16,q8_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_quantize_q8_1(const void* x, int32_t x_type, void* vy, int64_t ne00, int64_t s01, int64_t s02, int64_t s03, int64_t ne0_padded, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlRmsNormQ81", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,f16,bf16,q8_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_rms_norm_q8_1(const float* x, const void* weight, int32_t weight_dtype, float eps, int32_t add_one_offset, int32_t nrows, int32_t ncols, void* dst_q8_1, float* dst_norm_opt, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlAddRmsNormQ81", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,f16,bf16,q8_1", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_add_rms_norm_q8_1(float* hidden_inout, const float* residual, const void* weight, int32_t weight_dtype, float eps, int32_t add_one_offset, int32_t nrows, int32_t ncols, void* dst_q8_1, float* dst_norm_opt, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlRope", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,f16,bf16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_rope(const StrassenGgmlRopeDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlSetKvMax", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "i32,f16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_set_kv_max(const int32_t* d_seq_len, int32_t* kv_max_out, void* mask_f16_out, int32_t n_seqs, int32_t ntiles_x, int32_t n_q, int32_t kv_capacity, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlSsmConv", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_ssm_conv(const StrassenGgmlSsmConvDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlSsmConvState", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_ssm_conv_state(const StrassenGgmlSsmConvStateDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlMulMatVecF", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,f16,bf16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_mul_mat_vec_f(const void* weight, int32_t weight_type, const void* x, int32_t x_type, float* out, int32_t cols, int32_t rows, int32_t batch, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlRmsNorm", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,bf16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_rms_norm(const void* x, int32_t x_type, const float* weight_opt, int32_t weight_rows, void* out, int32_t cols, int32_t rows, int32_t batch, float eps, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlTopKF32", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,i32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_top_k_f32(const float* x, int32_t* ids, int32_t ncols, int32_t nrows, int32_t k, void* scratch, size_t scratch_bytes, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenGgmlTopkMoe", unit = "shims/ggml_cuda_bridge.cu", group = "ggml", precision = "fast_math", sm = "all", os = "all", domain = "f32,i32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ggml_topk_moe(const StrassenGgmlTopkMoeDesc* desc, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMoeWeightedSumF32", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_moe_weighted_sum_f32(const float* expert_out, const float* weights, float* dst, int32_t m, int32_t top_k, int32_t hidden, int32_t accumulate, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMoeExpertAssign", unit = "custom/moe_expert_slots.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "i32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_moe_expert_assign(int32_t* ids, int32_t* table, int32_t* without_slot, int32_t tokens, int32_t top_k, int32_t ids_stride, int32_t experts, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenMoeExpertFill", unit = "custom/moe_expert_slots.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "i32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_moe_expert_fill(const void* host, void* slots, const int32_t* table, int64_t slot_bytes, int32_t experts, int32_t blocks, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenPleGateValueF32", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f32", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ple_gate_value_f32(const float* key, const float* query, const float* value, float* gated_out, int32_t n_tokens, int32_t hc, int32_t d, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenDilatedCausalConv1dSiluF32", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f32,bf16,f16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_dilated_causal_conv1d_silu_f32(const float* x, const void* conv_w, int32_t conv_w_dtype, const float* hist_in_opt, float* out, float* hist_out_opt, int32_t n_tokens, int32_t channels, int32_t kernel_size, int32_t dilation, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenPleGatherConvF32", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f32,bf16,f16", required_symbol = true)
STRASSEN_EXPORT CuResult strassen_ple_gather_conv_f32(const void* table, const int32_t* hash_rows, const void* conv_w, const float* hist_in, float* conved_out, float* hist_out, int32_t table_rows, int32_t table_dtype, int32_t conv_w_dtype, int32_t m, int32_t num_heads, int32_t d_ple, int32_t kernel_size, int32_t dilation, int32_t hist_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnCozySvdqGemm", unit = "custom/svdquant.cu", group = "quant", precision = "ieee", sm = "sm120,sm121", os = "all", domain = "nvfp4_e2m1", optional = true, guard = "SVDQUANT", required_symbol = true)
STRASSEN_EXPORT CuResult svdquant_gemm(const void* act, const void* ascales, const void* w, const void* wscales, const float* gx, const float* gw, const float* c, const void* la, const void* up, const void* bias, void* out, bool out_half, int m, int n, int k, int r, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnCozySvdqQuantize", unit = "custom/svdquant.cu", group = "quant", precision = "ieee", sm = "sm120,sm121", os = "all", domain = "nvfp4_e2m1", optional = true, guard = "SVDQUANT", required_symbol = true)
STRASSEN_EXPORT CuResult svdquant_quantize(const void* x, bool x_half, const float* p, const float* g, const void* down, void* act, void* ascales, void* la, int m, int k, int r, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenSiluMulBf16", unit = "custom/activation.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult swiglu_bf16(const void* gate_up, const void* up, void* out, int64_t rows, int inner_dim, int64_t in_row_stride, int64_t out_row_stride, int gate_first, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedTanhGateResidualBf16", unit = "custom/residual.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult tanh_gated_residual_bf16(void* out, const void* residual, const void* x, const void* gate, int64_t rows, int cols, int64_t rows_per_gate, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenFusedTanhGateResidualBf16", unit = "custom/residual.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult tanh_gated_residual_f16(void* out, const void* residual, const void* x, const void* gate, int64_t rows, int cols, int64_t rows_per_gate, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenUnary", unit = "custom/activation.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult unary_activation_bf16(const void* src, void* dst, int op, float param, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenUnary", unit = "custom/activation.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f16")
STRASSEN_EXPORT CuResult unary_activation_f16(const void* src, void* dst, int op, float param, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenUnary", unit = "custom/activation.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult unary_activation_f32(const void* src, void* dst, int op, float param, int64_t count, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenUpsampleNearest2xBf16", unit = "custom/resample.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult upsample_nearest_2x_bf16(const void* src, void* dst, int batch, int channels, int h_in, int w_in, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenW4A8Unpack", unit = "custom/gemm_w4a8_mma.cu", group = "quant", precision = "ieee", sm = "sm80,sm86,sm89,sm90,sm100,sm120,sm121", os = "all", domain = "w4a8_group16", optional = true, guard = "GEMM_W4A8_MMA")
STRASSEN_EXPORT CuResult w4a8_unpack(const uint8_t* w, const uint8_t* s, const float* codebook, int8_t* out, int n, int k, int sms, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenWindowAttentionNa3d", unit = "shims/comfy_kitchen.cu", group = "attn_sol", precision = "comfy_kitchen", sm = "all", os = "all", head_dims = "16,32,48,64,128", optional = true, guard = "COMFY_KITCHEN_NA3D", required_symbol = true)
STRASSEN_EXPORT CuResult window_attention_3d(const void* q, const void* k, const void* v, void* out, int batch, int tq, int tk, int h_size, int w_size, int num_heads, int kv_heads, int head_dim, const int* kh, const int* kw, int n_windows, int temporal_window, int clamp, float scale, int dtype_code, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenWindowAttn", unit = "custom/window_attention.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult window_attention_bf16(const void* qkv, const float* rpb_table, void* out, int b_win, int num_heads, int head_dim, int h_sp, int w_sp, int hp, int wp, int shift_h, int shift_w, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenWindowAttn", unit = "custom/window_attention.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult window_attention_f32(const void* qkv, const float* rpb_table, void* out, int b_win, int num_heads, int head_dim, int h_sp, int w_sp, int hp, int wp, int shift_h, int shift_w, float scale, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenWindowPartitionShift", unit = "custom/window_attention.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult window_partition_bf16(const void* src, void* dst, int batch, int h, int w, int hp, int wp, int c, int h_sp, int w_sp, int shift_h, int shift_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenWindowPartitionShift", unit = "custom/window_attention.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult window_partition_f32(const void* src, void* dst, int batch, int h, int w, int hp, int wp, int c, int h_sp, int w_sp, int shift_h, int shift_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenWindowPartitionShift", unit = "custom/window_attention.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "bf16")
STRASSEN_EXPORT CuResult window_reverse_bf16(const void* src, void* dst, int batch, int h, int w, int hp, int wp, int c, int h_sp, int w_sp, int shift_h, int shift_w, cudaStream_t stream);

STRASSEN_KERNEL(fn_type = "FnStrassenWindowPartitionShift", unit = "custom/window_attention.cu", group = "conv_vae", precision = "ieee", sm = "all", os = "all", domain = "f32")
STRASSEN_EXPORT CuResult window_reverse_f32(const void* src, void* dst, int batch, int h, int w, int hp, int wp, int c, int h_sp, int w_sp, int shift_h, int shift_w, cudaStream_t stream);

/* What stands last on the stream the calling thread is about to launch on (`csrc/include/launch.cuh`). */
#define STRASSEN_TAIL_UNKNOWN 0  /* outside a launch that was announced: nothing may start early */
#define STRASSEN_TAIL_OTHER 1    /* a copy, an event, a library call, or nothing */
#define STRASSEN_TAIL_KERNEL 2   /* a kernel of this library */

/* Sets it and returns the value before. A launch in between leaves STRASSEN_TAIL_KERNEL behind. */
STRASSEN_KERNEL(fn_type = "FnStrassenStreamTail", unit = "custom/elementwise.cu", group = "elementwise", precision = "ieee", sm = "all", os = "all")
STRASSEN_EXPORT int strassen_stream_tail(int tail);

#ifdef __cplusplus
}  /* extern "C" */
#endif

/* ============================================================================
 * Rust sub-bundle projections (8 bundles)
 * ============================================================================ */

STRASSEN_BUNDLE(name = "StrassenConvVaeBundle", all_optional = false)
STRASSEN_BUNDLE_FIELD(group_norm_bf16, group_norm_bf16, true)
STRASSEN_BUNDLE_FIELD(im2col_nchw_strip_bf16, im2col_bf16, true)
STRASSEN_BUNDLE_FIELD(bias_nhwc_to_nchw_strip_bf16, nhwc_to_nchw_add_bias_bf16, true)
STRASSEN_BUNDLE_FIELD(nchw_to_nhwc_bf16, nchw_to_nhwc_bf16, true)
STRASSEN_BUNDLE_FIELD(nhwc_to_nchw_bf16, nhwc_to_nchw_bf16, true)
STRASSEN_BUNDLE_FIELD(add_bias_bf16, add_bias_bf16, true)
STRASSEN_BUNDLE_FIELD(add_nchw_bias_bf16, add_bias_nchw_bf16, false)
STRASSEN_BUNDLE_FIELD(layer_norm_affine_bf16, layer_norm_bf16, true)
STRASSEN_BUNDLE_FIELD(geglu_bf16, geglu_bf16, true)
STRASSEN_BUNDLE_FIELD(broadcast_time_emb_add_bf16, add_timestep_embedding_bf16, true)
STRASSEN_BUNDLE_FIELD(upsample_nearest_2x_bf16, upsample_nearest_2x_bf16, true)
STRASSEN_BUNDLE_FIELD(channel_concat_bf16, concat_channels_bf16, true)
STRASSEN_BUNDLE_FIELD(add_residual_bf16, add_bf16, true)
STRASSEN_BUNDLE_FIELD(scale_bf16, scale_bf16, true)
STRASSEN_BUNDLE_FIELD(cfg_blend_bf16, cfg_blend_bf16, true)
STRASSEN_BUNDLE_FIELD(flash_sdpa_hd512_bf16, flash_attention_d512_bf16, true)
STRASSEN_BUNDLE_FIELD(add_bias_f32, add_bias_f32, false)
STRASSEN_BUNDLE_FIELD(layer_norm_affine_f32, layer_norm_f32, false)
STRASSEN_BUNDLE_FIELD(im2col_nchw_strip_f32, im2col_f32, false)
STRASSEN_BUNDLE_FIELD(bias_nhwc_to_nchw_strip_f32, nhwc_to_nchw_add_bias_f32, false)
STRASSEN_BUNDLE_FIELD(depthwise_conv2d_bf16, conv2d_depthwise_bf16, false)
STRASSEN_BUNDLE_FIELD(depthwise_conv2d_f32, conv2d_depthwise_f32, false)
STRASSEN_BUNDLE_FIELD(deform_im2col_bf16, deformable_im2col_bf16, false)
STRASSEN_BUNDLE_FIELD(deform_im2col_f32, deformable_im2col_f32, false)
STRASSEN_BUNDLE_FIELD(window_attn_bf16, window_attention_bf16, false)
STRASSEN_BUNDLE_FIELD(window_attn_f32, window_attention_f32, false)
STRASSEN_BUNDLE_FIELD(window_partition_shift_bf16, window_partition_bf16, false)
STRASSEN_BUNDLE_FIELD(window_partition_shift_f32, window_partition_f32, false)
STRASSEN_BUNDLE_FIELD(window_unpartition_unshift_bf16, window_reverse_bf16, false)
STRASSEN_BUNDLE_FIELD(window_unpartition_unshift_f32, window_reverse_f32, false)
STRASSEN_BUNDLE_FIELD(unary_bf16, unary_activation_bf16, false)
STRASSEN_BUNDLE_FIELD(unary_f32, unary_activation_f32, false)
STRASSEN_BUNDLE_FIELD(batch_norm_eval_nchw_bf16, batch_norm_eval_bf16, false)
STRASSEN_BUNDLE_FIELD(batch_norm_eval_nchw_f32, batch_norm_eval_f32, false)
STRASSEN_BUNDLE_FIELD(bilinear_interpolate_nchw_bf16, interpolate_bilinear_bf16, false)
STRASSEN_BUNDLE_FIELD(bilinear_interpolate_nchw_f32, interpolate_bilinear_f32, false)
STRASSEN_BUNDLE_FIELD(bicubic_interpolate_nchw_bf16, interpolate_bicubic_bf16, false)
STRASSEN_BUNDLE_FIELD(bicubic_interpolate_nchw_f32, interpolate_bicubic_f32, false)
STRASSEN_BUNDLE_FIELD(nchw_to_rgb8_bf16, nchw_to_rgb8_bf16, false)
STRASSEN_BUNDLE_FIELD(nchw_to_rgb8_f32, nchw_to_rgb8_f32, false)
STRASSEN_BUNDLE_FIELD(mul_spatial_gate_nchw_bf16, spatial_gate_bf16, false)
STRASSEN_BUNDLE_FIELD(mul_spatial_gate_nchw_f32, spatial_gate_f32, false)
STRASSEN_BUNDLE_FIELD(adaptive_avg_pool2d_1x1_bf16, global_avg_pool2d_bf16, false)
STRASSEN_BUNDLE_FIELD(adaptive_avg_pool2d_1x1_f32, global_avg_pool2d_f32, false)
STRASSEN_BUNDLE_FIELD(mul_bf16, mul_bf16, false)
STRASSEN_BUNDLE_FIELD(mul_f32, mul_f32, false)
STRASSEN_BUNDLE_FIELD(l2_normalize_rows_f32, l2_normalize_f32, false)
STRASSEN_BUNDLE_FIELD(scale_softmax_rows_f32, scaled_softmax_f32, false)
STRASSEN_BUNDLE_FIELD(group_norm_f16, group_norm_f16, false)
STRASSEN_BUNDLE_FIELD(group_norm_f32, group_norm_f32, false)
STRASSEN_BUNDLE_FIELD(im2col_nchw_strip_f16, im2col_f16, false)
STRASSEN_BUNDLE_FIELD(bias_nhwc_to_nchw_strip_f16, nhwc_to_nchw_add_bias_f16, false)
STRASSEN_BUNDLE_FIELD(add_bias_f16, add_bias_f16, false)
STRASSEN_BUNDLE_FIELD(add_nchw_bias_f16, add_bias_nchw_f16, false)
STRASSEN_BUNDLE_FIELD(layer_norm_affine_f16, layer_norm_f16, false)
STRASSEN_BUNDLE_FIELD(add_residual_f16, add_f16, false)
STRASSEN_BUNDLE_FIELD(scale_f16, scale_f16, false)
STRASSEN_BUNDLE_FIELD(flash_sdpa_hd512_f16, flash_attention_d512_f16, false)
STRASSEN_BUNDLE_FIELD(depthwise_conv2d_f16, conv2d_depthwise_f16, false)
STRASSEN_BUNDLE_FIELD(unary_f16, unary_activation_f16, false)
STRASSEN_BUNDLE_FIELD(batch_norm_eval_nchw_f16, batch_norm_eval_f16, false)
STRASSEN_BUNDLE_FIELD(bilinear_interpolate_nchw_f16, interpolate_bilinear_f16, false)
STRASSEN_BUNDLE_FIELD(bicubic_interpolate_nchw_f16, interpolate_bicubic_f16, false)
STRASSEN_BUNDLE_FIELD(nchw_to_rgb8_f16, nchw_to_rgb8_f16, false)
STRASSEN_BUNDLE_FIELD(mul_spatial_gate_nchw_f16, spatial_gate_f16, false)
STRASSEN_BUNDLE_FIELD(adaptive_avg_pool2d_1x1_f16, global_avg_pool2d_f16, false)
STRASSEN_BUNDLE_FIELD(mul_f16, mul_f16, false)
STRASSEN_BUNDLE_END()

STRASSEN_BUNDLE(name = "StrassenElementwiseBundle", all_optional = false)
STRASSEN_BUNDLE_FIELD(stream_tail, strassen_stream_tail, true)
STRASSEN_BUNDLE_FIELD(rms_norm_bf16, rms_norm_bf16, true)
STRASSEN_BUNDLE_FIELD(qk_rms_norm_bf16, qk_rms_norm_bf16, true)
STRASSEN_BUNDLE_FIELD(silu_bf16, silu_bf16, true)
STRASSEN_BUNDLE_FIELD(silu_mul_bf16, swiglu_bf16, true)
STRASSEN_BUNDLE_FIELD(gelu_tanh_bf16, gelu_tanh_bf16, true)
STRASSEN_BUNDLE_FIELD(rope_4d_bf16, rope_4d_bf16, true)
STRASSEN_BUNDLE_FIELD(flash_sdpa_bf16, flash_attention_d128, true)
STRASSEN_BUNDLE_FIELD(flash_sdpa_d128_causal, flash_attention_d128_causal, false)
STRASSEN_BUNDLE_FIELD(flash_sdpa_bf16_scalar, flash_attention_bf16, false)
STRASSEN_BUNDLE_FIELD(flash_sdpa_bf16_fp16acc, flash_attention_fp16acc, false)
STRASSEN_BUNDLE_FIELD(euler_step_bf16, euler_step_bf16, true)
STRASSEN_BUNDLE_FIELD(add_bias_bf16, add_bias_bf16, false)
STRASSEN_BUNDLE_FIELD(fused_adaln_rmsnorm_bf16, adaln_rms_norm_bf16, false)
STRASSEN_BUNDLE_FIELD(fused_adaln_layernorm_bf16, adaln_layer_norm_bf16, false)
STRASSEN_BUNDLE_FIELD(ck_adaln_bf16, ck_adaln_layer_norm_bf16, false)
STRASSEN_BUNDLE_FIELD(ck_rms_adaln_bf16, ck_adaln_rms_norm_bf16, false)
STRASSEN_BUNDLE_FIELD(fused_gate_residual_bf16, gated_residual_bf16, false)
STRASSEN_BUNDLE_FIELD(fused_tanh_gate_residual_bf16, tanh_gated_residual_bf16, false)
STRASSEN_BUNDLE_FIELD(fused_qk_rmsnorm_rope_bf16, qk_norm_rope_bf16, false)
STRASSEN_BUNDLE_FIELD(fused_qk_rmsnorm_rope_bf16_w_f32, qk_norm_rope_bf16_w_f32, false)
STRASSEN_BUNDLE_FIELD(fused_rmsnorm_rope_split_per_head_bf16, qk_norm_rope_split_per_head_bf16, false)
STRASSEN_BUNDLE_FIELD(clamp_bf16_inplace, clamp_bf16, false)
STRASSEN_BUNDLE_FIELD(zero_center_rms_norm_bf16, rms_norm_zero_centered_bf16, false)
STRASSEN_BUNDLE_FIELD(situ_bf16, situ_bf16, false)
STRASSEN_BUNDLE_FIELD(sigmoid_mul_bf16, sigmoid_gate_bf16, false)
STRASSEN_BUNDLE_FIELD(row_softmax_bf16, softmax_bf16, false)
STRASSEN_BUNDLE_FIELD(gather_rows_bf16, gather_rows_bf16, false)
STRASSEN_BUNDLE_FIELD(moe_combine_bf16, moe_combine, false)
STRASSEN_BUNDLE_FIELD(moe_route_topk_f32, moe_topk_softmax, false)
STRASSEN_BUNDLE_FIELD(moe_permute_indices_i32, moe_permute, false)
STRASSEN_BUNDLE_FIELD(moe_grouped_gemm_bf16, moe_grouped_gemm, false)
STRASSEN_BUNDLE_FIELD(moe_grouped_gemm_swiglu_bf16, moe_grouped_gemm_swiglu, false)
STRASSEN_BUNDLE_FIELD(fused_blocks_workspace_bytes, qkv_norm_rope_quantize_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(fused_qkv_norm_rope_bf16, qkv_norm_rope_bf16, false)
STRASSEN_BUNDLE_FIELD(fused_qkv_norm_rope_quant_int8, qkv_norm_rope_quantize_int8, false)
STRASSEN_BUNDLE_FIELD(fused_residual_rmsnorm_adaln_bf16, residual_rms_norm_adaln_bf16, false)
STRASSEN_BUNDLE_FIELD(fused_residual_rmsnorm_adaln_fp8, residual_rms_norm_adaln_quantize_fp8, false)
STRASSEN_BUNDLE_FIELD(fused_residual_rmsnorm_adaln_int8, residual_rms_norm_adaln_quantize_int8, false)
STRASSEN_BUNDLE_FIELD(fused_rmsnorm_adaln_int8, rms_norm_adaln_quantize_int8, false)
STRASSEN_BUNDLE_FIELD(rms_norm_f16, rms_norm_f16, false)
STRASSEN_BUNDLE_FIELD(silu_f16, silu_f16, false)
STRASSEN_BUNDLE_FIELD(flash_sdpa_f16_scalar, flash_attention_f16, false)
STRASSEN_BUNDLE_FIELD(add_bias_f16, add_bias_f16, false)
STRASSEN_BUNDLE_FIELD(affine_modulate_f16, modulate_f16, false)
STRASSEN_BUNDLE_FIELD(attn_head_gate_f16, attention_head_gate_f16, false)
STRASSEN_BUNDLE_FIELD(fused_adaln_rmsnorm_f16, adaln_rms_norm_f16, false)
STRASSEN_BUNDLE_FIELD(fused_adaln_layernorm_f16, adaln_layer_norm_f16, false)
STRASSEN_BUNDLE_FIELD(fused_gate_residual_f16, gated_residual_f16, false)
STRASSEN_BUNDLE_FIELD(fused_tanh_gate_residual_f16, tanh_gated_residual_f16, false)
STRASSEN_BUNDLE_FIELD(clamp_f16_inplace, clamp_f16, false)
STRASSEN_BUNDLE_FIELD(zero_center_rms_norm_f16, rms_norm_zero_centered_f16, false)
STRASSEN_BUNDLE_FIELD(row_softmax_f16, softmax_f16, false)
STRASSEN_BUNDLE_FIELD(gdn_decay_gate, strassen_gdn_decay_gate, false)
STRASSEN_BUNDLE_FIELD(moe_weighted_sum_f32, strassen_moe_weighted_sum_f32, false)
STRASSEN_BUNDLE_FIELD(moe_expert_assign, strassen_moe_expert_assign, false)
STRASSEN_BUNDLE_FIELD(moe_expert_fill, strassen_moe_expert_fill, false)
STRASSEN_BUNDLE_FIELD(ple_gather_conv_f32, strassen_ple_gather_conv_f32, false)
STRASSEN_BUNDLE_FIELD(ple_gate_value_f32, strassen_ple_gate_value_f32, false)
STRASSEN_BUNDLE_FIELD(dilated_causal_conv1d_silu_f32, strassen_dilated_causal_conv1d_silu_f32, false)
STRASSEN_BUNDLE_FIELD(argmax_f32, strassen_argmax_f32, false)
STRASSEN_BUNDLE_FIELD(qsa_sparse_attention, strassen_qsa_sparse_attention, false)
STRASSEN_BUNDLE_END()

STRASSEN_BUNDLE(name = "StrassenCudnnBundle", all_optional = false)
STRASSEN_BUNDLE_FIELD(sdpa_available, cudnn_sdpa_available, true)
STRASSEN_BUNDLE_FIELD(sdpa_prepare, cudnn_sdpa_prepare, true)
STRASSEN_BUNDLE_FIELD(sdpa_prepare_desc, cudnn_sdpa_prepare_desc, true)
STRASSEN_BUNDLE_FIELD(sdpa_bf16, cudnn_sdpa_bf16, true)
STRASSEN_BUNDLE_FIELD(sdpa_causal_prepare, cudnn_sdpa_causal_prepare, false)
STRASSEN_BUNDLE_FIELD(sdpa_causal_bf16, cudnn_sdpa_causal_bf16, false)
STRASSEN_BUNDLE_FIELD(sdpa_bf16_ex, cudnn_sdpa_bf16_ex, false)
STRASSEN_BUNDLE_FIELD(sdpa_workspace_bytes, cudnn_sdpa_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(conv2d_workspace_bytes, cudnn_conv2d_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(conv2d_available, cudnn_conv2d_available, false)
STRASSEN_BUNDLE_FIELD(conv2d_prepare, cudnn_conv2d_prepare, false)
STRASSEN_BUNDLE_FIELD(conv2d_bf16, cudnn_conv2d_bf16, false)
STRASSEN_BUNDLE_FIELD(conv2d_bf16_ex, cudnn_conv2d_bf16_ex, false)
STRASSEN_BUNDLE_FIELD(conv2d_nhwc_prepare, cudnn_conv2d_nhwc_prepare, false)
STRASSEN_BUNDLE_FIELD(conv2d_nhwc_bf16, cudnn_conv2d_nhwc_bf16, false)
STRASSEN_BUNDLE_FIELD(conv3d_workspace_bytes, cudnn_conv3d_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(conv3d_ndhwc_bf16, cudnn_conv3d_ndhwc_bf16, false)
STRASSEN_BUNDLE_FIELD(conv3d_ndhwc_f32, cudnn_conv3d_ndhwc_f32, false)
STRASSEN_BUNDLE_FIELD(conv3d_bf16_ex, cudnn_conv3d_bf16_ex, false)
STRASSEN_BUNDLE_FIELD(conv3d_f32_ex, cudnn_conv3d_f32_ex, false)
STRASSEN_BUNDLE_FIELD(sdpa_f16, cudnn_sdpa_f16, false)
STRASSEN_BUNDLE_FIELD(sdpa_causal_f16, cudnn_sdpa_causal_f16, false)
STRASSEN_BUNDLE_FIELD(sdpa_f16_ex, cudnn_sdpa_f16_ex, false)
STRASSEN_BUNDLE_FIELD(sdpa_f16_workspace_bytes, cudnn_sdpa_f16_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(conv2d_f16_workspace_bytes, cudnn_conv2d_f16_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(conv2d_f16, cudnn_conv2d_f16, false)
STRASSEN_BUNDLE_FIELD(conv2d_f16_ex, cudnn_conv2d_f16_ex, false)
STRASSEN_BUNDLE_FIELD(conv2d_nhwc_f16, cudnn_conv2d_nhwc_f16, false)
STRASSEN_BUNDLE_FIELD(conv3d_ndhwc_f16, cudnn_conv3d_ndhwc_f16, false)
STRASSEN_BUNDLE_FIELD(conv3d_f16_ex, cudnn_conv3d_f16_ex, false)
STRASSEN_BUNDLE_FIELD(compile_stats, cudnn_compile_stats, false)
STRASSEN_BUNDLE_FIELD(set_cache_dir, cudnn_set_cache_dir, false)
STRASSEN_BUNDLE_END()

STRASSEN_BUNDLE(name = "StrassenQuantOpsBundle", all_optional = true)
STRASSEN_BUNDLE_FIELD(int8_rotate_quantize, quantize_int8_hadamard, false)
STRASSEN_BUNDLE_FIELD(int8_rotate_quantize_prologue, quantize_int8_hadamard, false)
STRASSEN_BUNDLE_FIELD(int8_mma_sync_gemm, gemm_int8_mma, false)
STRASSEN_BUNDLE_FIELD(int8_tma_gemm, gemm_int8_tma, false)
STRASSEN_BUNDLE_FIELD(int8_gemv, gemv_int8_hadamard, false)
STRASSEN_BUNDLE_FIELD(fp8_quantize, quantize_fp8_rowwise, false)
STRASSEN_BUNDLE_FIELD(fp8_gemm, gemm_fp8_tma, false)
STRASSEN_BUNDLE_FIELD(kv_quantize_fp8_e4m3, kv_quantize_fp8_e4m3, false)
STRASSEN_BUNDLE_FIELD(kv_dequantize_fp8_e4m3, kv_dequantize_fp8_e4m3, false)
STRASSEN_BUNDLE_FIELD(cutlass_fp8_gemm_evt_workspace_bytes, gemm_fp8_gated_residual_tma_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(cutlass_fp8_gemm_evt_res_gate_sm120, gemm_fp8_gated_residual_tma, false)
STRASSEN_BUNDLE_FIELD(svdq_quantize, svdquant_quantize, false)
STRASSEN_BUNDLE_FIELD(svdq_gemm, svdquant_gemm, false)
STRASSEN_BUNDLE_FIELD(w4a8_gemm, gemm_w4a8_mma, false)
STRASSEN_BUNDLE_FIELD(w4a8_unpack, w4a8_unpack, false)
STRASSEN_BUNDLE_FIELD(nvfp4_gemm, gemm_nvfp4, false)
STRASSEN_BUNDLE_FIELD(nvfp4_sm100_available, gemm_nvfp4_tcgen05_available, false)
STRASSEN_BUNDLE_FIELD(nvfp4_sm100_workspace_bytes, gemm_nvfp4_tcgen05_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(nvfp4_sm100_swizzled_scale_bytes, gemm_nvfp4_tcgen05_swizzled_scale_bytes, false)
STRASSEN_BUNDLE_FIELD(nvfp4_sm100_swizzle_scales, gemm_nvfp4_tcgen05_swizzle_scales, false)
STRASSEN_BUNDLE_FIELD(nvfp4_sm100_gemm, gemm_nvfp4_tcgen05, false)
STRASSEN_BUNDLE_FIELD(lora_bake_fp8_rowwise, lora_bake_fp8_rowwise, false)
STRASSEN_BUNDLE_FIELD(lora_bake_int8_convrot, lora_bake_int8_hadamard, false)
STRASSEN_BUNDLE_FIELD(lora_bake_nvfp4, lora_bake_nvfp4, false)
STRASSEN_BUNDLE_FIELD(lokr_expand_chunk, lokr_expand_chunk, false)
STRASSEN_BUNDLE_FIELD(conv8, conv3d_int8_mma, false)
STRASSEN_BUNDLE_FIELD(conv8_quant, group_norm_silu_quantize_int8, false)
STRASSEN_BUNDLE_FIELD(ck_int8_gemm, ck_gemm_int8_mma, false)
STRASSEN_BUNDLE_FIELD(ck_group_norm_pad3d_workspace_bytes, group_norm_silu_pad3d_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(ck_group_norm_stats3d, group_norm_stats_3d, false)
STRASSEN_BUNDLE_FIELD(ck_group_norm_pad3d, group_norm_silu_pad3d, false)
STRASSEN_BUNDLE_FIELD(ck_cutlass_conv3d_fp16, ck_conv3d_fp16, false)
STRASSEN_BUNDLE_END()

STRASSEN_BUNDLE(name = "StrassenAttnSolBundle", all_optional = true)
STRASSEN_BUNDLE_FIELD(attn_workspace_bytes, attention_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(attn_fwd, attention_forward, false)
STRASSEN_BUNDLE_FIELD(workspace_bytes, block_sparse_attention_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(int8_dense_bf16, attention_int8_mma, false)
STRASSEN_BUNDLE_FIELD(sol_bf16, block_sparse_attention_int8_mma, false)
STRASSEN_BUNDLE_FIELD(na3d, neighborhood_attention_3d, false)
STRASSEN_BUNDLE_FIELD(window_attention_na3d, window_attention_3d, false)
STRASSEN_BUNDLE_FIELD(ck_sage_workspace_bytes, ck_attention_int8_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(ck_sage_int8_bf16, ck_attention_int8_mma, false)
STRASSEN_BUNDLE_FIELD(ck_sol_workspace_bytes, ck_block_sparse_attention_workspace_bytes, false)
STRASSEN_BUNDLE_FIELD(ck_sol_int8_bf16, ck_block_sparse_attention_int8_mma, false)
STRASSEN_BUNDLE_END()

STRASSEN_BUNDLE(name = "StrassenVae3dBundle", all_optional = false)
STRASSEN_BUNDLE_FIELD(causal_pad3d_bf16_f32, causal_pad3d, true)
STRASSEN_BUNDLE_FIELD(rmsnorm_fp32, rms_norm_f32, true)
STRASSEN_BUNDLE_FIELD(layerscale_residual_bf16_f32, layer_scale_residual_bf16_f32, true)
STRASSEN_BUNDLE_FIELD(vit_rope_nd_f32_bf16, rope_nd, true)
STRASSEN_BUNDLE_FIELD(vit_rope_nd_f16, rope_nd_f16, false)
STRASSEN_BUNDLE_FIELD(cast_dtype, cast, false)
STRASSEN_BUNDLE_FIELD(copy_strided, copy_strided, false)
STRASSEN_BUNDLE_FIELD(conv3d_f32, conv3d_f32, false)
STRASSEN_BUNDLE_FIELD(conv3d_bf16, conv3d_bf16, false)
STRASSEN_BUNDLE_FIELD(conv3d_f16, conv3d_f16, false)
STRASSEN_BUNDLE_FIELD(layerscale_residual_f16_f32, layer_scale_residual_f16_f32, false)
STRASSEN_BUNDLE_FIELD(zero_center_rms_norm_f32, rms_norm_zero_centered_f32, false)
STRASSEN_BUNDLE_END()

STRASSEN_BUNDLE(name = "StrassenAudioF32Bundle", all_optional = false)
STRASSEN_BUNDLE_FIELD(snake1d_f32, snake_f32, true)
STRASSEN_BUNDLE_FIELD(snake_beta_f32, snake_beta_f32, true)
STRASSEN_BUNDLE_FIELD(conv1d_f32, conv1d_f32, true)
STRASSEN_BUNDLE_FIELD(conv_transpose1d_f32, conv_transpose1d_f32, true)
STRASSEN_BUNDLE_FIELD(add_f32_inplace, add_f32, false)
STRASSEN_BUNDLE_FIELD(scale_f32_inplace, scale_f32, false)
STRASSEN_BUNDLE_FIELD(clamp_f32_inplace, clamp_f32, false)
STRASSEN_BUNDLE_FIELD(silu_f32, silu_f32, false)
STRASSEN_BUNDLE_FIELD(pad_1d_replicate, pad_replicate_1d, false)
STRASSEN_BUNDLE_FIELD(kaiser_sinc_resample1d_f32, resample_1d_sinc_f32, false)
STRASSEN_BUNDLE_FIELD(im2col_1d_f32, im2col_1d_f32, false)
STRASSEN_BUNDLE_FIELD(transpose_add_bias_1d_f32, nlc_to_ncl_add_bias_f32, false)
STRASSEN_BUNDLE_FIELD(transpose_pack_1d_f32, ncl_to_nlc_f32, false)
STRASSEN_BUNDLE_FIELD(col2im_1d_f32, col2im_1d_f32, false)
STRASSEN_BUNDLE_FIELD(conv1d_depthwise_f32, conv1d_depthwise_f32, false)
STRASSEN_BUNDLE_FIELD(add_bias_f32, add_bias_f32, false)
STRASSEN_BUNDLE_FIELD(add_nchw_bias_f32, add_bias_nchw_f32, false)
STRASSEN_BUNDLE_END()

STRASSEN_BUNDLE(name = "StrassenGgmlBundle", all_optional = false)
STRASSEN_BUNDLE_FIELD(add_rms_norm_q8_1, strassen_ggml_add_rms_norm_q8_1, true)
STRASSEN_BUNDLE_FIELD(fattn_vec, strassen_ggml_fattn_vec, true)
STRASSEN_BUNDLE_FIELD(fattn_vec_workspace_bytes, strassen_ggml_fattn_vec_workspace_bytes, true)
STRASSEN_BUNDLE_FIELD(gdn, strassen_ggml_gdn, true)
STRASSEN_BUNDLE_FIELD(get_rows, strassen_ggml_get_rows, true)
STRASSEN_BUNDLE_FIELD(grouped_rms_norm_q8_1, strassen_ggml_grouped_rms_norm_q8_1, true)
STRASSEN_BUNDLE_FIELD(hc_post_add, strassen_ggml_hc_post_add, true)
STRASSEN_BUNDLE_FIELD(hc_pre_gated, strassen_ggml_hc_pre_gated, true)
STRASSEN_BUNDLE_FIELD(kv_scatter, strassen_ggml_kv_scatter, true)
STRASSEN_BUNDLE_FIELD(lightning_indexer, strassen_ggml_lightning_indexer, true)
STRASSEN_BUNDLE_FIELD(mmid_plan, strassen_ggml_mmid_plan, true)
STRASSEN_BUNDLE_FIELD(mmq, strassen_ggml_mmq, true)
STRASSEN_BUNDLE_FIELD(mmq_workspace_bytes, strassen_ggml_mmq_workspace_bytes, true)
STRASSEN_BUNDLE_FIELD(mmvq, strassen_ggml_mmvq, true)
STRASSEN_BUNDLE_FIELD(mul_mat_vec_f, strassen_ggml_mul_mat_vec_f, true)
STRASSEN_BUNDLE_FIELD(qsa_pack_topk_blocks, strassen_ggml_qsa_pack_topk_blocks, true)
STRASSEN_BUNDLE_FIELD(qsa_scatter_and_pool_norm, strassen_ggml_qsa_scatter_and_pool_norm, true)
STRASSEN_BUNDLE_FIELD(qsa_scatter_pooled, strassen_ggml_qsa_scatter_pooled, true)
STRASSEN_BUNDLE_FIELD(quantize_mmq_q8_1, strassen_ggml_quantize_mmq_q8_1, true)
STRASSEN_BUNDLE_FIELD(quantize_q8_1, strassen_ggml_quantize_q8_1, true)
STRASSEN_BUNDLE_FIELD(rms_norm, strassen_ggml_rms_norm, true)
STRASSEN_BUNDLE_FIELD(rms_norm_q8_1, strassen_ggml_rms_norm_q8_1, true)
STRASSEN_BUNDLE_FIELD(rope, strassen_ggml_rope, true)
STRASSEN_BUNDLE_FIELD(set_kv_max, strassen_ggml_set_kv_max, true)
STRASSEN_BUNDLE_FIELD(ssm_conv, strassen_ggml_ssm_conv, true)
STRASSEN_BUNDLE_FIELD(ssm_conv_state, strassen_ggml_ssm_conv_state, true)
STRASSEN_BUNDLE_FIELD(top_k_f32, strassen_ggml_top_k_f32, true)
STRASSEN_BUNDLE_FIELD(topk_moe, strassen_ggml_topk_moe, true)
STRASSEN_BUNDLE_END()
