#pragma once

// Header-only template launcher shared by `fattn_vec_d{64,128,256}.cu`.
//
// Calls upstream `flash_attn_ext_vec` + `flash_attn_combine_results` directly using
// caller-provided `KV_max[]` (written on device by `strassen_ggml_set_kv_max` for
// whole-token CUDA graph capture) and caller-owned varena `workspace` (ZERO `launch_fattn`,
// ZERO `convert.cu`, ZERO `ggml_cuda_pool` / `cudaMalloc` references).

#include "kernel_table.hpp"
#include "fattn-vec.cuh"
#include "ggml/internal.cuh"

#include <cmath>
#include <cstdint>

namespace strassen_ggml {

static inline size_t fattn_align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

template <int D, int ncols, ggml_type type_kv, bool use_softcap>
static fattn_kernel_t get_fattn_vec_kernel_one() {
    return flash_attn_ext_vec<D, ncols, type_kv, type_kv, use_softcap, false, false>;
}

template <int D, int ncols, bool use_softcap>
static fattn_kernel_t select_fattn_vec_kernel_kv(ggml_type kv_type) {
    switch (kv_type) {
        case GGML_TYPE_F16:     return get_fattn_vec_kernel_one<D, ncols, GGML_TYPE_F16,     use_softcap>();
        case GGML_TYPE_BF16:    return get_fattn_vec_kernel_one<D, ncols, GGML_TYPE_BF16,    use_softcap>();
        case GGML_TYPE_Q8_0:    return get_fattn_vec_kernel_one<D, ncols, GGML_TYPE_Q8_0,    use_softcap>();
        case GGML_TYPE_Q4_0:    return get_fattn_vec_kernel_one<D, ncols, GGML_TYPE_Q4_0,    use_softcap>();
        case GGML_TYPE_F8_E4M3: return get_fattn_vec_kernel_one<D, ncols, GGML_TYPE_F8_E4M3, use_softcap>();
        default:                return nullptr;
    }
}

template <int D, int ncols>
static fattn_kernel_t select_fattn_vec_kernel_softcap(ggml_type kv_type, bool softcap) {
    if constexpr (D == 128 || D == 256) {
        if (softcap) {
            return select_fattn_vec_kernel_kv<D, ncols, true>(kv_type);
        }
    } else {
        if (softcap) {
            return nullptr;
        }
    }
    return select_fattn_vec_kernel_kv<D, ncols, false>(kv_type);
}

template <int D>
static fattn_kernel_t select_fattn_vec_kernel(ggml_type kv_type, int ncols, bool softcap, bool listed) {
    if (listed) {
        // Upstream has this for one token a list, without softcap.
        return ncols == 1 && !softcap && kv_type == GGML_TYPE_F16
            ? flash_attn_ext_vec<D, 1, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true> : nullptr;
    }
    if (ncols == 1) {
        return select_fattn_vec_kernel_softcap<D, 1>(kv_type, softcap);
    }
    if (ncols == 2) {
        return select_fattn_vec_kernel_softcap<D, 2>(kv_type, softcap);
    }
    return nullptr;
}

template <int D>
static int fattn_vec_max_blocks_per_sm_typed(ggml_type kv_type, int ncols, bool softcap, bool listed, int * out_blocks) {
    fattn_kernel_t kernel = select_fattn_vec_kernel<D>(kv_type, ncols, softcap, listed);
    if (!kernel) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int nthreads = ggml_cuda_fattn_vec_get_nthreads_host(cc);
    int max_blocks = 1;
    const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, kernel, nthreads, 0);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    *out_blocks = max_blocks > 0 ? max_blocks : 1;
    return static_cast<int>(cudaSuccess);
}

template <int D>
static int launch_fattn_vec_typed(const StrassenGgmlFattnVecDesc & d, int parallel_blocks, cudaStream_t stream) {
    const int ncols = (d.n_q == 1) ? 1 : 2;
    const bool use_softcap = (d.logit_softcap != 0.0f);
    fattn_kernel_t kernel = select_fattn_vec_kernel<D>(static_cast<ggml_type>(d.type_k), ncols, use_softcap, d.rows != nullptr);
    if (!kernel) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int nthreads = ggml_cuda_fattn_vec_get_nthreads_host(cc);
    const int nwarps = nthreads / WARP_SIZE;

    const int ntiles_x = (d.n_q + ncols - 1) / ncols;
    const dim3 block_dim(WARP_SIZE, nwarps, 1);
    const dim3 blocks_num(ntiles_x, parallel_blocks, d.n_head_q * d.n_seqs);

    float * dst_tmp_ptr = nullptr;
    float2 * dst_meta_ptr = nullptr;
    if (parallel_blocks > 1) {
        const size_t nrows_kqv = static_cast<size_t>(d.n_q) * static_cast<size_t>(d.n_head_q) * static_cast<size_t>(d.n_seqs);
        const size_t nelem_kqv = nrows_kqv * static_cast<size_t>(D);
        const size_t tmp_bytes = fattn_align_up_256(static_cast<size_t>(parallel_blocks) * nelem_kqv * sizeof(float));
        char * ws = static_cast<char *>(d.workspace);
        dst_tmp_ptr = reinterpret_cast<float *>(ws);
        dst_meta_ptr = reinterpret_cast<float2 *>(ws + tmp_bytes);
    }

    float scale = d.scale;
    if (use_softcap) {
        scale /= d.logit_softcap;
    }

    const uint32_t n_head = static_cast<uint32_t>(d.n_head_q);
    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(static_cast<float>(n_head))));
    const float m0 = std::pow(2.0f, -d.max_bias / static_cast<float>(n_head_log2));
    const float m1 = std::pow(2.0f, -(d.max_bias * 0.5f) / static_cast<float>(n_head_log2));
    const uint3 ne01_fd = init_fastdiv_values(d.n_q);

    const fattn_bias_indexed no_bias{ nullptr, nullptr, 0, 0, 0 };

    const ggml_cuda_kernel_launch_params lp(blocks_num, block_dim, 0, stream);
    ggml_cuda_kernel_launch(
        kernel, lp,
        reinterpret_cast<const float2 *>(d.q),
        static_cast<const char *>(d.k),
        static_cast<const char *>(d.v),
        d.mask ? static_cast<const half *>(d.mask) : nullptr,
        d.sinks,
        d.kv_max,
        d.rows,
        (parallel_blocks > 1) ? dst_tmp_ptr : d.dst,
        dst_meta_ptr,
        scale, d.max_bias, m0, m1, n_head_log2, d.logit_softcap,
        D, ne01_fd, d.n_head_q, d.n_seqs,
        static_cast<int32_t>(d.q_nb1 / static_cast<int64_t>(sizeof(float2))),
        static_cast<int32_t>(d.q_nb2 / static_cast<int64_t>(sizeof(float2))),
        static_cast<int32_t>(d.q_nb3 / static_cast<int64_t>(sizeof(float2))),
        D, d.kv_capacity, d.n_head_kv, d.n_seqs,
        static_cast<int32_t>(d.k_nb1), static_cast<int32_t>(d.k_nb2), d.k_nb3,
        static_cast<int32_t>(d.v_nb1), static_cast<int32_t>(d.v_nb2), d.v_nb3,
        d.mask ? d.mask_ne1 : 0, d.mask ? d.mask_ne2 : 0, d.mask ? d.mask_ne3 : 0,
        d.mask ? static_cast<int32_t>(d.mask_nb1 / static_cast<int64_t>(sizeof(half))) : 0,
        d.mask ? (d.mask_nb2 / static_cast<int64_t>(sizeof(half))) : 0,
        d.mask ? (d.mask_nb3 / static_cast<int64_t>(sizeof(half))) : 0,
        no_bias);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || parallel_blocks <= 1) {
        return static_cast<int>(err);
    }

    const dim3 block_dim_combine(D, 1, 1);
    const dim3 blocks_num_combine(d.n_q, d.n_head_q, d.n_seqs);
    const size_t smem_combine = static_cast<size_t>(parallel_blocks) * sizeof(float2);
    const ggml_cuda_kernel_launch_params lp_combine(blocks_num_combine, block_dim_combine, smem_combine, stream);
    ggml_cuda_kernel_launch(
        flash_attn_combine_results<D>, lp_combine,
        dst_tmp_ptr, dst_meta_ptr, d.dst, parallel_blocks);
    return static_cast<int>(cudaGetLastError());
}

} // namespace strassen_ggml
