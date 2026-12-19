#pragma once

// Header-only template launcher shared by the 8 per-type MMQ instantiation TUs
// (`mmq_{q4_0,q4_1,q5_0,q5_1,q8_0,q4_k,q5_k,q6_k}.cu`).
//
// Calls upstream `mul_mat_q` and `mul_mat_q_stream_k_fixup` directly using caller-owned
// varena `tmp_fixup` (ZERO `ggml_cuda_pool` / `cudaMalloc` usage) and instantiates ONLY
// valid Ampere..Blackwell `J` widths (never illegal widths that hit `NO_DEVICE_CODE`).

#include "kernel_table.hpp"
#include "mmq.cuh"
#include "ggml/internal.cuh"

#include <algorithm>

namespace strassen_ggml {

template <ggml_type type, int J, bool fallback, bool has_fusion>
static int launch_mmq_one(const StrassenGgmlMmqDesc & d, int ntj, cudaStream_t stream) {
    const int id = ggml_cuda_get_device();
    const auto & dev = ggml_cuda_info().devices[id];
    const int cc = dev.cc;
    const int nsm = dev.nsm;
    const int warp_size = dev.warp_size;

    const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(type, J, fallback, cc, GGML_PREC_Q8);
    if (cfg.type == GGML_TYPE_COUNT) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int nwarps = cfg.nthreads / warp_size;
    const size_t nbytes_shared = mmq_get_nbytes_shared(cfg, cc);
    if (nbytes_shared > dev.smpbo) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    const dim3 block_dims(warp_size, nwarps, 1);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, GGML_PREC_Q8, has_fusion>), static_cast<int>(nbytes_shared));

    const int I_dst = has_fusion ? (cfg.I / 2) : cfg.I;
    const int nti = (d.nrows_x + I_dst - 1) / I_dst;
    const int ntzw = d.nchannels_y * d.nsamples_y;
    const dim3 block_nums_xy_tiling(ntj, nti, ntzw);

    const int channel_ratio = d.ids_dst ? 1 : (d.nchannels_y / d.nchannels_x);
    const int sample_ratio = d.nsamples_y / d.nsamples_x;

    const uint3 blocks_per_ne00_fd = init_fastdiv_values(d.ncols_x / ggml_cuda_type_traits<type>::qk);
    const uint3 ntj_fd = init_fastdiv_values(ntj);
    const uint3 nchannels_y_fd = init_fastdiv_values(d.nchannels_y);
    const uint3 nsamples_y_fd = init_fastdiv_values(d.nsamples_y);
    const uint3 channel_ratio_fd = init_fastdiv_values(channel_ratio);
    const uint3 sample_ratio_fd = init_fastdiv_values(sample_ratio);

    const char * x_ptr = static_cast<const char *>(d.vx);
    const char * gate_ptr = static_cast<const char *>(d.gate);
    const int * y_ptr = static_cast<const int *>(d.vy_mmq_q8_1);
    const ggml_cuda_mm_id_tile_spec * tile_spec_ptr =
        static_cast<const ggml_cuda_mm_id_tile_spec *>(d.tile_spec);
    const ggml_glu_op glu_op = static_cast<ggml_glu_op>(d.glu_op);

    if (has_fusion || !cfg.stream_k) {
        if (nti > 65535) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        mul_mat_q<type, J, fallback, GGML_PREC_Q8, has_fusion>
            <<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>(
                x_ptr, gate_ptr, y_ptr, d.ids_dst, tile_spec_ptr, d.dst, nullptr,
                nullptr, glu_op, d.glu_limit, nullptr, nullptr,
                blocks_per_ne00_fd, d.nrows_x, d.ncols_dst, d.stride_row_x, d.ncols_y, d.nrows_dst,
                channel_ratio_fd, nchannels_y_fd, d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
                sample_ratio_fd, nsamples_y_fd, d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
                ntj_fd, make_uint3(0, 0, 0));
        return static_cast<int>(cudaGetLastError());
    }

    const int ntiles_dst = ntj * nti * ntzw;
    if (static_cast<int64_t>(ntiles_dst) * static_cast<int64_t>(blocks_per_ne00_fd.z) >= (1LL << 30)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int tiles_efficiency_percent = (100 * ntiles_dst) / (nsm * tiles_nwaves);
    const int k_chunks = (d.ncols_x + cfg.K_vram - 1) / cfg.K_vram;
    const int nwork = ntiles_dst * k_chunks;
    const int nblocks_stream_k = (tiles_efficiency_percent >= 90) ? ntiles_dst : std::min(nsm, nwork);
    const dim3 block_nums_stream_k(nblocks_stream_k, 1, 1);

    const bool use_jiwz = (J == 128) && (cc == GGML_CUDA_CC_GB10) &&
                          (ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) &&
                          (d.ids_dst == nullptr) && (ntiles_dst > nblocks_stream_k);
    const mmq_iter_order iter_order = use_jiwz ? MMQ_ITER_ORDER_JIWZ : MMQ_ITER_ORDER_IWZJ;
    const uint3 ntizw_fd = (iter_order == MMQ_ITER_ORDER_JIWZ) ? init_fastdiv_values(nti * ntzw) : make_uint3(0, 0, 0);

    const bool fixup_needed = (ntiles_dst % static_cast<int>(block_nums_stream_k.x)) != 0;
    float * fixup_ptr = nullptr;
    if (fixup_needed) {
        const size_t required_fixup_bytes =
            static_cast<size_t>(block_nums_stream_k.x) * static_cast<size_t>(cfg.J) *
            static_cast<size_t>(cfg.I) * sizeof(float);
        if (!d.tmp_fixup || d.tmp_fixup_bytes < required_fixup_bytes) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        fixup_ptr = d.tmp_fixup;
    }

    auto kernel = mul_mat_q<type, J, fallback, GGML_PREC_Q8, has_fusion>;
    if constexpr (!has_fusion && J == 128) {
        if (iter_order == MMQ_ITER_ORDER_JIWZ) {
            CUDA_SET_SHARED_MEMORY_LIMIT(
                (mul_mat_q<type, J, fallback, GGML_PREC_Q8, false, false, MMQ_ITER_ORDER_JIWZ>),
                static_cast<int>(nbytes_shared));
            kernel = mul_mat_q<type, J, fallback, GGML_PREC_Q8, false, false, MMQ_ITER_ORDER_JIWZ>;
        }
    }

    kernel<<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>(
        x_ptr, gate_ptr, y_ptr, d.ids_dst, tile_spec_ptr, d.dst, fixup_ptr,
        nullptr, glu_op, d.glu_limit, nullptr, nullptr,
        blocks_per_ne00_fd, d.nrows_x, d.ncols_dst, d.stride_row_x, d.ncols_y, d.nrows_dst,
        channel_ratio_fd, nchannels_y_fd, d.stride_channel_x, d.stride_channel_y, d.stride_channel_dst,
        sample_ratio_fd, nsamples_y_fd, d.stride_sample_x, d.stride_sample_y, d.stride_sample_dst,
        ntj_fd, ntizw_fd);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess || !fixup_needed) {
        return static_cast<int>(err);
    }

    const dim3 block_nums_fixup(block_nums_stream_k.x, cfg.I / warp_size, 1);
    const dim3 block_dims_fixup(block_dims.x, nwarps / 2, block_dims.z);
    mul_mat_q_stream_k_fixup<type, J, fallback, GGML_PREC_Q8>
        <<<block_nums_fixup, block_dims_fixup, 0, stream>>>(
            d.ids_dst, tile_spec_ptr, d.dst, fixup_ptr,
            blocks_per_ne00_fd, d.nrows_x, d.ncols_dst, d.nrows_dst,
            nchannels_y_fd, d.stride_channel_dst, nsamples_y_fd, d.stride_sample_dst,
            ntj_fd, ntizw_fd);
    return static_cast<int>(cudaGetLastError());
}

template <ggml_type type, bool has_fusion>
static int launch_mmq_switch_j_nofallback(const StrassenGgmlMmqDesc & d, int j_best, int ntj, cudaStream_t stream) {
    switch (j_best) {
        case   8: return launch_mmq_one<type,   8, false, has_fusion>(d, ntj, stream);
        case  16: return launch_mmq_one<type,  16, false, has_fusion>(d, ntj, stream);
        case  24: return launch_mmq_one<type,  24, false, has_fusion>(d, ntj, stream);
        case  32: return launch_mmq_one<type,  32, false, has_fusion>(d, ntj, stream);
        case  40: return launch_mmq_one<type,  40, false, has_fusion>(d, ntj, stream);
        case  48: return launch_mmq_one<type,  48, false, has_fusion>(d, ntj, stream);
        case  64: return launch_mmq_one<type,  64, false, has_fusion>(d, ntj, stream);
        case  80: return launch_mmq_one<type,  80, false, has_fusion>(d, ntj, stream);
        case  96: return launch_mmq_one<type,  96, false, has_fusion>(d, ntj, stream);
        case 112: return launch_mmq_one<type, 112, false, has_fusion>(d, ntj, stream);
        case 128: return launch_mmq_one<type, 128, false, has_fusion>(d, ntj, stream);
        default:  return static_cast<int>(cudaErrorNotSupported);
    }
}

template <ggml_type type>
static int launch_mmq_switch_j_fallback(const StrassenGgmlMmqDesc & d, int j_best, int ntj, cudaStream_t stream) {
    switch (j_best) {
        case   8: return launch_mmq_one<type,   8, true, false>(d, ntj, stream);
        case  16: return launch_mmq_one<type,  16, true, false>(d, ntj, stream);
        case  32: return launch_mmq_one<type,  32, true, false>(d, ntj, stream);
        case  64: return launch_mmq_one<type,  64, true, false>(d, ntj, stream);
        case 128: return launch_mmq_one<type, 128, true, false>(d, ntj, stream);
        default:  return static_cast<int>(cudaErrorNotSupported);
    }
}

template <ggml_type type>
static int launch_mmq_typed(const StrassenGgmlMmqDesc & d, int j_best, bool fallback, int ntj, cudaStream_t stream) {
    if (fallback) {
        if (d.gate != nullptr) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        return launch_mmq_switch_j_fallback<type>(d, j_best, ntj, stream);
    }
    if constexpr (ggml_cuda_mmq_fusion_supported(type)) {
        if (d.gate != nullptr) {
            return launch_mmq_switch_j_nofallback<type, true>(d, j_best, ntj, stream);
        }
    }
    if (d.gate != nullptr) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    return launch_mmq_switch_j_nofallback<type, false>(d, j_best, ntj, stream);
}

} // namespace strassen_ggml
