// SPDX-License-Identifier: Apache-2.0
// Compile-time ABI guard for upstream MIT `ggml-metal` (`b13235`) constant-buffer kargs structs
// and function-constant indices mirrored in Rust (`crates/strassen/src/metal_ffi.rs`, PR-L8b).

#include <cstddef>
#include <cstdint>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-metal-impl.h"

#define SK_SZ(T, n) static_assert(sizeof(T) == (n), "sizeof(" #T ") changed upstream")
#define SK_OF(T, f, n) static_assert(offsetof(T, f) == (n), "offsetof(" #T ", " #f ") changed upstream")

static_assert(QK8_1 == 32, "QK8_1");
SK_SZ(block_q8_1, 36); SK_OF(block_q8_1, qs, 4);
static_assert(FC_FLASH_ATTN_EXT_PAD == 100 && FC_FLASH_ATTN_EXT_BLK == 200 && FC_FLASH_ATTN_EXT == 300, "FC_FA");
static_assert(FC_FLASH_ATTN_EXT_VEC == 400 && FC_FLASH_ATTN_EXT_VEC_REDUCE == 500, "FC_FA_VEC");
static_assert(FC_MUL_MV == 600 && FC_MUL_MM == 700 && FC_ROPE == 800 && FC_SSM_CONV == 900, "FC_CORE");
static_assert(FC_GATED_DELTA_NET == 1600 && FC_TOPK_MOE == 1800 && FC_MOE_REDUCE == 1900 && FC_MUL_MV_MMA == 2300, "FC_EXT");

SK_SZ(ggml_metal_kargs_mul_mv, 112); SK_OF(ggml_metal_kargs_mul_mv, nb00, 16); SK_OF(ggml_metal_kargs_mul_mv, nb10, 64);
SK_OF(ggml_metal_kargs_mul_mv, nr0, 104); SK_OF(ggml_metal_kargs_mul_mv, r2, 108); SK_OF(ggml_metal_kargs_mul_mv, r3, 110);
SK_SZ(ggml_metal_kargs_mul_mv_ext, 112); SK_OF(ggml_metal_kargs_mul_mv_ext, r2, 104);
SK_SZ(ggml_metal_kargs_mul_mv_id, 120); SK_OF(ggml_metal_kargs_mul_mv_id, nbi1, 8); SK_OF(ggml_metal_kargs_mul_mv_id, nb00, 32);
SK_OF(ggml_metal_kargs_mul_mv_id, nb10, 72); SK_OF(ggml_metal_kargs_mul_mv_id, nb1, 104); SK_OF(ggml_metal_kargs_mul_mv_id, nr0, 112);
SK_SZ(ggml_metal_kargs_mul_mm, 88); SK_OF(ggml_metal_kargs_mul_mm, nb01, 8); SK_OF(ggml_metal_kargs_mul_mm, nb10, 40); SK_OF(ggml_metal_kargs_mul_mm, r2, 80);
SK_SZ(ggml_metal_kargs_mul_mm_id, 88); SK_OF(ggml_metal_kargs_mul_mm_id, nb10, 40); SK_OF(ggml_metal_kargs_mul_mm_id, ne20, 72); SK_OF(ggml_metal_kargs_mul_mm_id, r2, 84);
SK_SZ(ggml_metal_kargs_mul_mm_id_map0, 40); SK_SZ(ggml_metal_kargs_mul_mm_id_zero, 32);
SK_SZ(ggml_metal_kargs_flash_attn_ext, 192); SK_OF(ggml_metal_kargs_flash_attn_ext, scale, 164); SK_OF(ggml_metal_kargs_flash_attn_ext, logit_softcap, 184);
SK_SZ(ggml_metal_kargs_flash_attn_ext_vec, 192); SK_OF(ggml_metal_kargs_flash_attn_ext_vec, n_kv_max_padded, 188);
SK_SZ(ggml_metal_kargs_flash_attn_ext_vec_reduce, 4); SK_SZ(ggml_metal_kargs_flash_attn_ext_pad, 104);
SK_SZ(ggml_metal_kargs_flash_attn_ext_blk, 48); SK_SZ(ggml_metal_kargs_flash_attn_ext_vec_idx, 48);
SK_SZ(ggml_metal_kargs_gated_delta_net, 296); SK_OF(ggml_metal_kargs_gated_delta_net, ns02, 144);
SK_OF(ggml_metal_kargs_gated_delta_net, nb_out, 208); SK_OF(ggml_metal_kargs_gated_delta_net, nb83, 288);
SK_SZ(ggml_metal_kargs_ssm_conv, 120); SK_OF(ggml_metal_kargs_ssm_conv, nb00, 24); SK_OF(ggml_metal_kargs_ssm_conv, nb2, 112);
SK_SZ(ggml_metal_kargs_rope, 160); SK_OF(ggml_metal_kargs_rope, n_past, 96); SK_OF(ggml_metal_kargs_rope, freq_base, 112);
SK_OF(ggml_metal_kargs_rope, src2, 152); SK_OF(ggml_metal_kargs_rope, inplace, 153);
SK_SZ(ggml_metal_kargs_get_rows, 88); SK_OF(ggml_metal_kargs_get_rows, nb01, 8); SK_OF(ggml_metal_kargs_get_rows, nb10, 40); SK_OF(ggml_metal_kargs_get_rows, nb3, 80);
SK_SZ(ggml_metal_kargs_topk_moe, 40); SK_OF(ggml_metal_kargs_topk_moe, nb01, 8); SK_OF(ggml_metal_kargs_topk_moe, clamp, 24); SK_OF(ggml_metal_kargs_topk_moe, scale, 32);
SK_SZ(ggml_metal_kargs_moe_reduce, 8);
SK_SZ(ggml_metal_kargs_argsort, 72); SK_OF(ggml_metal_kargs_argsort, nb00, 16); SK_OF(ggml_metal_kargs_argsort, top_k, 64);
SK_SZ(ggml_metal_kargs_argsort_merge, 88);
