// SPDX-License-Identifier: Apache-2.0
//
// Attention that reads only listed rows of the keys and values: upstream's `fattn-mma-f16.cuh`, unmodified, for heads of
// 256 in tiles of 8 tokens by 8 heads.

#include "kernel_table.hpp"
#include "fattn-mma-f16.cuh"
#include "ggml/internal.cuh"

#include <algorithm>
#include <cstring>

// The launch asks for these. Keys and values in F16 need no conversion, and rows come as lists, never from the mask.
to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type) { return nullptr; }
to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type) { return nullptr; }
to_fp16_rows_cuda_t ggml_get_to_fp16_rows_cuda(ggml_type) { return nullptr; }
bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int, const ggml_tensor *, const int, const int) { return false; }
void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor *, int32_t *, int32_t *, int32_t, int32_t, int32_t, cudaStream_t) {
    GGML_ABORT("rows come as lists");
}

namespace strassen_ggml {

static constexpr int D = 256, TOKENS = 8, HEADS = 8, NCOLS = TOKENS * HEADS;

static ggml_tensor view(ggml_type type, const void * data, const int64_t (&ne)[4], const size_t (&nb)[3]) {
    ggml_tensor t{};
    t.type = type;
    t.data = const_cast<void *>(data);
    t.nb[0] = ggml_type_size(type);
    std::copy_n(ne, 4, t.ne);
    std::copy_n(nb, 3, t.nb + 1);
    return t;
}

// `lists` groups of `tokens` tokens each, from the token `first` on.
static void launch(ggml_backend_cuda_context & ctx, const StrassenGgmlFattnRowsDesc & d, int first, int tokens, int lists) {
    if (tokens == 0 || lists == 0) {
        return;
    }
    const size_t head = D * sizeof(float), token = head * d.n_head_q, mask_row = d.n_rows * sizeof(half);
    ggml_tensor q = view(GGML_TYPE_F32, d.q + int64_t(first) * d.n_head_q * D, { D, tokens, d.n_head_q, lists }, { token, head, token * TOKENS });
    ggml_tensor k = view(GGML_TYPE_F16, d.k, { D, d.n_rows, d.n_head_kv, 1 }, { size_t(d.k_nb1), size_t(d.k_nb2), 0 });
    ggml_tensor v = view(GGML_TYPE_F16, d.v, { D, d.n_rows, d.n_head_kv, 1 }, { size_t(d.v_nb1), size_t(d.v_nb2), 0 });
    ggml_tensor mask = view(GGML_TYPE_F16, static_cast<const half *>(d.mask) + int64_t(first) * d.n_rows,
        { d.n_rows, TOKENS, 1, lists }, { mask_row, mask_row * TOKENS, mask_row * TOKENS });
    ggml_tensor rows = view(GGML_TYPE_I32, d.rows + int64_t(first / TOKENS) * d.n_rows,
        { d.n_rows, lists, 1, 1 }, { d.n_rows * sizeof(int32_t), d.n_rows * lists * sizeof(int32_t), d.n_rows * lists * sizeof(int32_t) });
    ggml_tensor out = view(GGML_TYPE_F32, d.dst + int64_t(first) * d.n_head_q * D,
        { D, d.n_head_q, tokens, lists }, { head, token, token * tokens });
    out.op = GGML_OP_FLASH_ATTN_EXT;
    out.src[0] = &q;
    out.src[1] = &k;
    out.src[2] = &v;
    out.src[3] = &mask;
    out.src[5] = &rows;
    std::memcpy(out.op_params, &d.scale, sizeof(float));
    ggml_cuda_flash_attn_ext_mma_f16_case<D, D, TOKENS, HEADS, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, &out);
}

void launch_fattn_rows(ggml_backend_cuda_context & ctx, const StrassenGgmlFattnRowsDesc & d) {
    // One launch has as many tokens in each group, so a prompt's rest is a launch of its own.
    const int whole = d.n_q / TOKENS;
    launch(ctx, d, 0, TOKENS, whole);
    launch(ctx, d, whole * TOKENS, d.n_q % TOKENS, 1);
}

size_t fattn_rows_scratch_bytes(const StrassenGgmlFattnRowsDesc & d) {
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int nbatch = ggml_cuda_fattn_mma_get_nbatch_fa(D, D, NCOLS, dev.cc);
    const int stages = ggml_cuda_fattn_mma_get_nstages(D, D, TOKENS, HEADS, dev.cc);
    const int width = ggml_cuda_fattn_mma_get_nbatch_K2(D, D, NCOLS, dev.cc) +
        (stages > 1 ? ggml_cuda_fattn_mma_get_nbatch_V2(D, D, NCOLS, dev.cc) : 0);
    // Upstream needs a little more shared memory than its keys and values take, so it starts no more blocks than this.
    int blocks = 1;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, flash_attn_ext_f16<D, D, TOKENS, HEADS, false, false, false, GGML_TYPE_F16, GGML_TYPE_F16>,
        ggml_cuda_fattn_mma_get_nthreads(D, D, NCOLS, dev.cc), nbatch * width * sizeof(half2)));
    const int64_t lists = (d.n_q + TOKENS - 1) / TOKENS;
    const int64_t tiles = lists * d.n_head_kv * ((d.n_head_q / d.n_head_kv + HEADS - 1) / HEADS);
    const int64_t pieces = std::min<int64_t>(int64_t(blocks) * dev.nsm, tiles * ((d.n_rows + nbatch - 1) / nbatch));
    return GGML_PAD(lists * sizeof(int), 256) + GGML_PAD(pieces * NCOLS * (2 + D / 2) * sizeof(float2), 256);
}

} // namespace strassen_ggml

DECL_FATTN_MMA_F16_CASE(256, 256, 8, 8, GGML_TYPE_F16, GGML_TYPE_F16);
