// SPDX-License-Identifier: Apache-2.0
//
// Typed C-ABI bridge + 7 hidden C++ `ggml-cuda` runtime symbols + whole-token CUDA-graph
// `strassen_ggml_set_kv_max` updater kernel for the vendored unmodified MIT `ggml-cuda`
// subset (`sk_ggml_cuda`, `cr-401` M2A).
//
// Every `extern "C"` entrypoint:
//   1. Performs complete host validation of types, shapes, strides, arch, and workspace
//      capacities BEFORE launching any upstream kernel (returning clean nonzero CUDA error
//      codes instead of ever reaching `__trap()`, `NO_DEVICE_CODE`, or `GGML_ABORT`).
//   2. Wraps execution in a C++ exception firewall catching `GgmlAbortError`,
//      `GgmlCudaError`, and `std::exception` so zero exceptions can cross into Rust.
//   3. Never allocates GPU memory: all scratch buffers are supplied by Strassen's `varena`,
//      also where upstream asks a `ggml_cuda_pool` for them (`ScratchPool`).

#include "kernel_table.hpp"
#include "common.cuh"
#include "mmq.cuh"
#include "mmid.cuh"
#include "quantize.cuh"
#include "getrows.cuh"
#include "dsv4-hc.cuh"
#include "lightning-indexer.cuh"
#include "ggml/exceptions.hpp"
#include "ggml/internal.cuh"
#include "launch.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <memory>
#include <mutex>
#include <string>

// ============================================================================
// 7 hidden C++ `ggml-cuda` runtime symbols (linked privately inside sidecar)
// ============================================================================

[[noreturn]] void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    std::fprintf(stderr, "[strassen-ggml] CUDA error in %s at %s:%d (%s): %s\n",
                 func ? func : "<unknown>", file ? file : "<unknown>", line,
                 stmt ? stmt : "", msg ? msg : "");
    throw strassen_ggml::GgmlCudaError(
        static_cast<int>(cudaErrorUnknown),
        std::string(func ? func : "<unknown>") + ": " + (msg ? msg : "CUDA error"));
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info{};
    static std::once_flag init_once;
    std::call_once(init_once, []() {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
            info.device_count = 0;
            info.physical_device_count = 0;
            return;
        }
        if (count > GGML_CUDA_MAX_DEVICES) {
            count = GGML_CUDA_MAX_DEVICES;
        }
        info.device_count = count;
        info.physical_device_count = count;
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
                continue;
            }
            auto & d = info.devices[i];
            d.cc = 100 * prop.major + 10 * prop.minor;
            d.nsm = prop.multiProcessorCount;
            d.smpb = prop.sharedMemPerBlock;
            d.smpbo = prop.sharedMemPerBlockOptin > 0 ? prop.sharedMemPerBlockOptin : prop.sharedMemPerBlock;
            d.integrated = prop.integrated != 0;
            d.type = d.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
            d.vmm = false;
            d.vmm_granularity = 0;
            d.total_vram = prop.totalGlobalMem;
            d.warp_size = prop.warpSize > 0 ? prop.warpSize : 32;
            int coop = 0;
            if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, i) == cudaSuccess) {
                d.supports_cooperative_launch = (coop != 0);
            } else {
                d.supports_cooperative_launch = false;
            }
            d.prefer_fp32_acc = false;
            d.physical_device = i;
            d.physical_share_count = 1;
            d.virtual_index = 0;
        }
    });
    return info;
}

int ggml_cuda_get_device() {
    int id = 0;
    const cudaError_t err = cudaGetDevice(&id);
    if (err != cudaSuccess) {
        ggml_cuda_error("cudaGetDevice", __func__, __FILE__, __LINE__, cudaGetErrorString(err));
    }
    return id;
}

void ggml_cuda_set_device(int device) {
    int cur = -1;
    if (cudaGetDevice(&cur) == cudaSuccess && cur == device) {
        return;
    }
    const cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        ggml_cuda_error("cudaSetDevice", __func__, __FILE__, __LINE__, cudaGetErrorString(err));
    }
}

bool ggml_cuda_pool_debug_enabled() {
    return false;
}

#if defined(GGML_CUDA_USE_PDL)
// Asked right before each launch through `ggml_cuda_kernel_launch`. The kernels upstream launches that way all wait
// (`EARLY_START_KERNELS`); the others never ask.
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    (void) kernel;
    return strassen::next_kernel_may_start_early();
}
#endif

namespace {

// Hands out the caller's scratch in order. Upstream frees in the reverse order.
struct ScratchPool final : ggml_cuda_pool {
    uint8_t * base;
    size_t left;

    ScratchPool(void * scratch, size_t bytes) : base(static_cast<uint8_t *>(scratch)), left(bytes) {}

    void * alloc(size_t size, size_t * actual_size) override {
        const size_t bytes = GGML_PAD(size, 256);
        if (bytes > left) {
            throw strassen_ggml::GgmlCudaError(static_cast<int>(cudaErrorInvalidValue), "scratch is too small");
        }
        void * ptr = base;
        base += bytes;
        left -= bytes;
        *actual_size = bytes;
        return ptr;
    }
    void free(void * ptr, size_t size) override {
        base = static_cast<uint8_t *>(ptr);
        left += size;
    }
};

} // namespace

// Upstream's operations that take their pool from the context get none.
std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(
        ggml_backend_cuda_context & ctx, int device, int stream_no) {
    (void) ctx;
    (void) device;
    (void) stream_no;
    return std::unique_ptr<ggml_cuda_pool>(new ScratchPool(nullptr, 0));
}

struct ggml_cuda_stream_context {};
struct ggml_cuda_internal_async {};

ggml_backend_cuda_context::ggml_backend_cuda_context(int dev) : device(dev) {}
ggml_backend_cuda_context::~ggml_backend_cuda_context() = default;

namespace strassen_ggml_li {
constexpr float kS = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)
constexpr int32_t kZeroMaskMaxPools = 32768;
#define LI_W8 kS, kS, kS, kS, kS, kS, kS, kS
__device__ alignas(16) float g_weights_d128[64] = { LI_W8, LI_W8, LI_W8, LI_W8, LI_W8, LI_W8, LI_W8, LI_W8 };
#undef LI_W8
__device__ alignas(16) uint16_t g_zero_mask_f16[kZeroMaskMaxPools];
} // namespace strassen_ggml_li

// ============================================================================
// Whole-token CUDA-graph device KV_max[] + causal mask updater kernel
// ============================================================================

namespace {

static __global__ void strassen_ggml_set_kv_max_kernel(
        const int32_t * __restrict__ d_seq_len,
        int32_t * __restrict__ kv_max_out,
        half * __restrict__ mask_f16_out,
        const int32_t n_seqs,
        const int32_t ntiles_x,
        const int32_t n_q,
        const int32_t kv_capacity) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    // 1. Update KV_max[s * ntiles_x + tx] = align_up(clamp(d_seq_len[s], 0, kv_capacity), 128).
    const int64_t total_kv_max = static_cast<int64_t>(n_seqs) * ntiles_x;
    if (tid < total_kv_max) {
        const int32_t s = static_cast<int32_t>(tid / ntiles_x);
        int32_t seq_len = d_seq_len[s];
        if (seq_len < 0) {
            seq_len = 0;
        } else if (seq_len > kv_capacity) {
            seq_len = kv_capacity;
        }
        int32_t aligned = (seq_len == 0) ? 0 : (((seq_len + 127) / 128) * 128);
        if (aligned > kv_capacity) {
            aligned = kv_capacity;
        }
        kv_max_out[tid] = aligned;
    }

    // 2. Optional device-side causal / valid-length half mask [n_seqs, n_q, kv_capacity].
    if (mask_f16_out != nullptr) {
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const half zero_h = __float2half(0.0f);
        const half neg_inf_h = __ushort_as_half(static_cast<unsigned short>(0xFC00u));
        if (n_seqs == 1 && n_q == 1) {
            int32_t seq_len = d_seq_len[0];
            if (seq_len < 0) {
                seq_len = 0;
            } else if (seq_len > kv_capacity) {
                seq_len = kv_capacity;
            }
            const int32_t max_valid_k = seq_len - 1;
            for (int64_t idx = tid; idx < static_cast<int64_t>(kv_capacity); idx += stride) {
                mask_f16_out[idx] = (static_cast<int32_t>(idx) <= max_valid_k) ? zero_h : neg_inf_h;
            }
        } else {
            const int64_t total_mask = static_cast<int64_t>(n_seqs) * n_q * kv_capacity;
            for (int64_t idx = tid; idx < total_mask; idx += stride) {
                const int32_t k = static_cast<int32_t>(idx % kv_capacity);
                const int64_t sq = idx / kv_capacity;
                const int32_t q_col = static_cast<int32_t>(sq % n_q);
                const int32_t s = static_cast<int32_t>(sq / n_q);
                int32_t seq_len = d_seq_len[s];
                if (seq_len < 0) {
                    seq_len = 0;
                } else if (seq_len > kv_capacity) {
                    seq_len = kv_capacity;
                }
                // Query q_col (0 <= q_col < n_q) sits at position (seq_len - n_q + q_col).
                // For single-token decode (n_q == 1), valid keys are 0 <= k < seq_len.
                const int32_t max_valid_k = seq_len - n_q + q_col;
                mask_f16_out[idx] = (k <= max_valid_k) ? zero_h : neg_inf_h;
            }
        }
    }
}

// ============================================================================
// Monolithic-graph device KV scatter (`F16`, `BF16`, `FP8 E4M3`, `Q8_0`, `Q4_0`)
// & QSA sparse indexer mask kernels (`cr-401` M2C)
// ============================================================================

__device__ __forceinline__ uint8_t strassen_f32_to_fp8_e4m3fn(float v) {
    // E4M3FN uses exponent 15 for finite values up to 448. Canonicalize both NaN signs.
    if (isnan(v)) return 0x7fu;
    return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__global__ void __launch_bounds__(128) strassen_ggml_kv_scatter_dense_kernel(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    const int32_t * __restrict__ d_pos,
    void * __restrict__ k_cache,
    void * __restrict__ v_cache,
    int32_t kv_type,
    int32_t n_q,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t kv_capacity,
    int32_t is_ring) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t s = static_cast<int32_t>(blockIdx.z >> 1);
    const int32_t is_v = static_cast<int32_t>(blockIdx.z & 1u);

    const int32_t raw_pos = d_pos[static_cast<int64_t>(s) * n_q + t];
    if (raw_pos < 0) {
        return;
    }
    const int32_t phys_pos = (is_ring != 0) ? (raw_pos % kv_capacity) : raw_pos;
    if (phys_pos < 0 || phys_pos >= kv_capacity) {
        return;
    }

    const float * src_row = (is_v ? v_src : k_src)
        + ((static_cast<int64_t>(s) * n_q + t) * n_head_kv + h) * head_dim;
    const int64_t dst_row_idx = (static_cast<int64_t>(s) * n_head_kv + h) * kv_capacity + phys_pos;

    if (kv_type == static_cast<int32_t>(GGML_TYPE_F16)) {
        half * dst_row = static_cast<half *>(is_v ? v_cache : k_cache) + dst_row_idx * head_dim;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < head_dim; i += static_cast<int32_t>(blockDim.x)) {
            dst_row[i] = __float2half_rn(src_row[i]);
        }
    } else if (kv_type == static_cast<int32_t>(GGML_TYPE_BF16)) {
        __nv_bfloat16 * dst_row =
            static_cast<__nv_bfloat16 *>(is_v ? v_cache : k_cache) + dst_row_idx * head_dim;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < head_dim; i += static_cast<int32_t>(blockDim.x)) {
            dst_row[i] = __float2bfloat16_rn(src_row[i]);
        }
    } else {
        uint8_t * dst_row = static_cast<uint8_t *>(is_v ? v_cache : k_cache) + dst_row_idx * head_dim;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < head_dim; i += static_cast<int32_t>(blockDim.x)) {
            dst_row[i] = strassen_f32_to_fp8_e4m3fn(src_row[i]);
        }
    }
}

__global__ void __launch_bounds__(128) strassen_ggml_kv_scatter_q8_0_kernel(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    const int32_t * __restrict__ d_pos,
    uint8_t * __restrict__ k_cache,
    uint8_t * __restrict__ v_cache,
    int32_t n_q,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t kv_capacity,
    int32_t is_ring) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t s = static_cast<int32_t>(blockIdx.z >> 1);
    const int32_t is_v = static_cast<int32_t>(blockIdx.z & 1u);

    const int32_t raw_pos = d_pos[static_cast<int64_t>(s) * n_q + t];
    if (raw_pos < 0) {
        return;
    }
    const int32_t phys_pos = (is_ring != 0) ? (raw_pos % kv_capacity) : raw_pos;
    if (phys_pos < 0 || phys_pos >= kv_capacity) {
        return;
    }

    const int32_t n_blocks = head_dim >> 5;
    const int64_t row_bytes = static_cast<int64_t>(n_blocks) * 34;
    const float * src_row = (is_v ? v_src : k_src)
        + ((static_cast<int64_t>(s) * n_q + t) * n_head_kv + h) * head_dim;
    const int64_t dst_row_idx = (static_cast<int64_t>(s) * n_head_kv + h) * kv_capacity + phys_pos;
    uint8_t * dst_row = (is_v ? v_cache : k_cache) + dst_row_idx * row_bytes;

    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
    const int32_t num_warps = static_cast<int32_t>(blockDim.x >> 5);

    for (int32_t b = warp_id; b < n_blocks; b += num_warps) {
        const float v = src_row[b * 32 + lane];
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t * blk = dst_row + static_cast<int64_t>(b) * 34;
        if (lane == 0) {
            const uint16_t d_bits = __half_as_ushort(__float2half_rn(d));
            blk[0] = static_cast<uint8_t>(d_bits & 0xFFu);
            blk[1] = static_cast<uint8_t>(d_bits >> 8);
        }
        const float qf = fminf(fmaxf(roundf(v * inv_d), -127.0f), 127.0f);
        blk[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int32_t>(qf)));
    }
}

__global__ void __launch_bounds__(128) strassen_ggml_kv_scatter_q4_0_kernel(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    const int32_t * __restrict__ d_pos,
    uint8_t * __restrict__ k_cache,
    uint8_t * __restrict__ v_cache,
    int32_t n_q,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t kv_capacity,
    int32_t is_ring) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    const int32_t s = static_cast<int32_t>(blockIdx.z >> 1);
    const int32_t is_v = static_cast<int32_t>(blockIdx.z & 1u);

    const int32_t raw_pos = d_pos[static_cast<int64_t>(s) * n_q + t];
    if (raw_pos < 0) {
        return;
    }
    const int32_t phys_pos = (is_ring != 0) ? (raw_pos % kv_capacity) : raw_pos;
    if (phys_pos < 0 || phys_pos >= kv_capacity) {
        return;
    }

    const int32_t n_blocks = head_dim >> 5;
    const int64_t row_bytes = static_cast<int64_t>(n_blocks) * 18;
    const float * src_row = (is_v ? v_src : k_src)
        + ((static_cast<int64_t>(s) * n_q + t) * n_head_kv + h) * head_dim;
    const int64_t dst_row_idx = (static_cast<int64_t>(s) * n_head_kv + h) * kv_capacity + phys_pos;
    uint8_t * dst_row = (is_v ? v_cache : k_cache) + dst_row_idx * row_bytes;

    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
    const int32_t num_warps = static_cast<int32_t>(blockDim.x >> 5);

    for (int32_t b = warp_id; b < n_blocks; b += num_warps) {
        const float v = src_row[b * 32 + lane];
        float best_abs = fabsf(v);
        float best_signed = v;
        int32_t best_lane = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o_abs = __shfl_xor_sync(0xffffffffu, best_abs, off);
            const float o_signed = __shfl_xor_sync(0xffffffffu, best_signed, off);
            const int32_t o_lane = __shfl_xor_sync(0xffffffffu, best_lane, off);
            if (o_abs > best_abs || (o_abs == best_abs && o_lane < best_lane)) {
                best_abs = o_abs;
                best_signed = o_signed;
                best_lane = o_lane;
            }
        }
        const float d = best_signed / -8.0f;
        const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const int32_t q_raw = static_cast<int32_t>(floorf(v * inv_d + 8.5f));
        const uint32_t q = static_cast<uint32_t>(q_raw < 0 ? 0 : (q_raw > 15 ? 15 : q_raw));
        const uint32_t q_hi = __shfl_down_sync(0xffffffffu, q, 16);
        uint8_t * blk = dst_row + static_cast<int64_t>(b) * 18;
        if (lane == 0) {
            const uint16_t d_bits = __half_as_ushort(__float2half_rn(d));
            blk[0] = static_cast<uint8_t>(d_bits & 0xFFu);
            blk[1] = static_cast<uint8_t>(d_bits >> 8);
        }
        if (lane < 16) {
            blk[2 + lane] = static_cast<uint8_t>((q & 0x0Fu) | ((q_hi & 0x0Fu) << 4));
        }
    }
}

__global__ void __launch_bounds__(256) strassen_qsa_scatter_keys_kernel(
    const float * __restrict__ ik,
    const int32_t * __restrict__ d_pos,
    float * __restrict__ key_cache,
    int32_t m,
    int32_t indexer_dim,
    int32_t kv_capacity) {
    const int64_t total = static_cast<int64_t>(m) * indexer_dim;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int32_t t = static_cast<int32_t>(idx / indexer_dim);
        const int32_t c = static_cast<int32_t>(idx % indexer_dim);
        const int32_t pos = d_pos[t];
        if (pos >= 0 && pos < kv_capacity) {
            key_cache[static_cast<int64_t>(pos) * indexer_dim + c] = ik[idx];
        }
    }
}

__global__ void __launch_bounds__(256) strassen_qsa_update_pools_kernel(
    const int32_t * __restrict__ d_pos,
    const float * __restrict__ key_cache,
    float * __restrict__ pooled_keys,
    int32_t m,
    int32_t indexer_dim,
    int32_t pool_size,
    int32_t kv_capacity) {
    const int64_t total = static_cast<int64_t>(m) * indexer_dim;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float inv_pool = 1.0f / static_cast<float>(pool_size);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int32_t t = static_cast<int32_t>(idx / indexer_dim);
        const int32_t c = static_cast<int32_t>(idx % indexer_dim);
        const int32_t pos = d_pos[t];
        if (pos >= 0 && pos < kv_capacity && ((pos + 1) % pool_size) == 0) {
            const int32_t p = pos / pool_size;
            const int32_t start = p * pool_size;
            float sum = 0.0f;
            for (int32_t j = 0; j < pool_size; ++j) {
                sum += key_cache[static_cast<int64_t>(start + j) * indexer_dim + c];
            }
            pooled_keys[static_cast<int64_t>(p) * indexer_dim + c] = sum * inv_pool;
        }
    }
}

__global__ void __launch_bounds__(256) strassen_qsa_build_mask_kernel(
    const float * __restrict__ iq,
    const int32_t * __restrict__ d_pos,
    const float * __restrict__ pooled_keys,
    half * __restrict__ mask_f16_out,
    int32_t indexer_dim,
    int32_t pool_size,
    int32_t top_k_blocks,
    int32_t kv_capacity,
    int32_t num_pools) {
    extern __shared__ unsigned char smem_raw[];
    float * s_scores = reinterpret_cast<float *>(smem_raw);
    uint8_t * s_sel = smem_raw + static_cast<size_t>(num_pools) * sizeof(float);

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    half * mask_row = mask_f16_out + static_cast<int64_t>(t) * kv_capacity;
    const half zero_h = __float2half(0.0f);
    const half neg_inf_h = __ushort_as_half(static_cast<unsigned short>(0xFC00u));

    int32_t cur_abs = d_pos[t];
    if (cur_abs < 0) {
        for (int32_t k = static_cast<int32_t>(threadIdx.x); k < kv_capacity; k += static_cast<int32_t>(blockDim.x)) {
            mask_row[k] = neg_inf_h;
        }
        return;
    }
    if (cur_abs >= kv_capacity) {
        cur_abs = kv_capacity - 1;
    }

    const int32_t my_pool = cur_abs / pool_size;
    int32_t num_complete = (cur_abs + 1) / pool_size;
    if (num_complete > num_pools) {
        num_complete = num_pools;
    }
    const int32_t eff_top_k = top_k_blocks > 0 ? top_k_blocks : 1;
    const float * iq_row = iq + static_cast<int64_t>(t) * indexer_dim;

    for (int32_t p = static_cast<int32_t>(threadIdx.x); p < num_complete; p += static_cast<int32_t>(blockDim.x)) {
        const float * pk = pooled_keys + static_cast<int64_t>(p) * indexer_dim;
        float dot = 0.0f;
        for (int32_t c = 0; c < indexer_dim; ++c) {
            dot += iq_row[c] * pk[c];
        }
        s_scores[p] = dot;
    }
    __syncthreads();

    for (int32_t p = static_cast<int32_t>(threadIdx.x); p < num_complete; p += static_cast<int32_t>(blockDim.x)) {
        const float my_score = s_scores[p];
        int32_t rank = 0;
        for (int32_t q = 0; q < num_complete; ++q) {
            const float sq = s_scores[q];
            if (sq > my_score || (sq == my_score && q < p)) {
                ++rank;
            }
        }
        s_sel[p] = (rank < eff_top_k) ? 1u : 0u;
    }
    __syncthreads();

    for (int32_t k = static_cast<int32_t>(threadIdx.x); k < kv_capacity; k += static_cast<int32_t>(blockDim.x)) {
        const bool causal_ok = (k <= cur_abs);
        const int32_t pk = k / pool_size;
        const bool pool_ok = (pk == my_pool) || (pk < num_complete && s_sel[pk] != 0u);
        mask_row[k] = (causal_ok && pool_ok) ? zero_h : neg_inf_h;
    }
}

// ============================================================================
// Fused RMSNorm + Q8_1 block quantization kernel (`cr-401` M2D)
// ============================================================================

static_assert(sizeof(block_q8_1) == 36, "block_q8_1 size mismatch");
static_assert(offsetof(block_q8_1, qs) == 4, "block_q8_1 qs offset mismatch");
static_assert(QK8_1 == 32, "QK8_1 mismatch");

__device__ __forceinline__ float strassen_load_rmsnorm_weight_f32(
    const void * weight,
    int32_t weight_dtype,
    int32_t col) {
    if (weight_dtype == static_cast<int32_t>(GGML_TYPE_F32)) {
        return static_cast<const float *>(weight)[col];
    }
    if (weight_dtype == static_cast<int32_t>(GGML_TYPE_F16)) {
        return __half2float(static_cast<const half *>(weight)[col]);
    }
    return __bfloat162float(static_cast<const __nv_bfloat16 *>(weight)[col]);
}

__global__ void __launch_bounds__(256) strassen_ggml_rms_norm_q8_1_kernel(
    const float * __restrict__ x,
    const void * __restrict__ weight,
    int32_t weight_dtype,
    float eps,
    int32_t add_one_offset,
    int32_t nrows,
    int32_t ncols,
    int32_t nblocks_padded,
    block_q8_1 * __restrict__ dst_q8_1,
    float * __restrict__ dst_norm_opt) {
    __shared__ float s_warp[8];
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    constexpr int32_t kNumWarps = 8;

    for (int32_t row = static_cast<int32_t>(blockIdx.x);
         row < nrows;
         row += static_cast<int32_t>(gridDim.x)) {
        const float * x_row = x + static_cast<int64_t>(row) * ncols;
        block_q8_1 * y_row = dst_q8_1 + static_cast<int64_t>(row) * nblocks_padded;
        float * norm_row =
            (dst_norm_opt != nullptr) ? (dst_norm_opt + static_cast<int64_t>(row) * ncols) : nullptr;

        // Pass 1: exact warp+block sum-of-squares reduction -> inv_rms.
        float sum_sq = 0.0f;
        for (int32_t c = static_cast<int32_t>(threadIdx.x);
             c < ncols;
             c += static_cast<int32_t>(blockDim.x)) {
            const float v = x_row[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        if (lane == 0) {
            s_warp[warp] = sum_sq;
        }
        __syncthreads();

        if (warp == 0) {
            float total_sq = (lane < kNumWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                total_sq += __shfl_xor_sync(0xffffffffu, total_sq, off);
            }
            if (lane == 0) {
                s_warp[0] = rsqrtf(total_sq / static_cast<float>(ncols) + eps);
            }
        }
        __syncthreads();
        const float inv_rms = s_warp[0];

        // Pass 2: warp-cooperative RMSNorm + optional FP32 store + Q8_1 block quantization
        // (including zeroed MATRIX_ROW_PADDING tail blocks so mmvq reads clean zeros).
        for (int32_t b = warp; b < nblocks_padded; b += kNumWarps) {
            const int32_t c = (b << 5) + lane;
            float y = 0.0f;
            if (c < ncols) {
                float w = 1.0f;
                if (weight != nullptr) {
                    w = strassen_load_rmsnorm_weight_f32(weight, weight_dtype, c);
                    if (add_one_offset != 0) {
                        w += 1.0f;
                    }
                }
                y = x_row[c] * inv_rms * w;
                if (norm_row != nullptr) {
                    norm_row[c] = y;
                }
            }

            float amax = fabsf(y);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const float d = amax / 127.0f;
            // Match b13235 quantize.cu: divide once, ties away from zero.
            const int32_t q = d > 0.0f ? static_cast<int32_t>(roundf(y / d)) : 0;

            int32_t q_sum = q;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
            }

            block_q8_1 * blk = y_row + b;
            blk->qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                const float s = d * static_cast<float>(q_sum);
                const uint32_t d_bits = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(d)));
                const uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(s)));
                *reinterpret_cast<uint32_t *>(blk) = d_bits | (s_bits << 16);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) strassen_ggml_add_rms_norm_q8_1_kernel(
    float * __restrict__ hidden_inout,
    const float * __restrict__ residual,
    const void * __restrict__ weight,
    int32_t weight_dtype,
    float eps,
    int32_t add_one_offset,
    int32_t nrows,
    int32_t ncols,
    int32_t nblocks_padded,
    block_q8_1 * __restrict__ dst_q8_1,
    float * __restrict__ dst_norm_opt) {
    __shared__ float s_warp[8];
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    constexpr int32_t kNumWarps = 8;

    for (int32_t row = static_cast<int32_t>(blockIdx.x);
         row < nrows;
         row += static_cast<int32_t>(gridDim.x)) {
        float * h_row = hidden_inout + static_cast<int64_t>(row) * ncols;
        const float * r_row = residual + static_cast<int64_t>(row) * ncols;
        block_q8_1 * y_row = dst_q8_1 + static_cast<int64_t>(row) * nblocks_padded;
        float * norm_row =
            (dst_norm_opt != nullptr) ? (dst_norm_opt + static_cast<int64_t>(row) * ncols) : nullptr;

        // Pass 1: fused in-place residual add `hidden_inout += residual` + sum-of-squares reduction.
        float sum_sq = 0.0f;
        if ((ncols & 3) == 0 &&
            ((reinterpret_cast<uintptr_t>(h_row) | reinterpret_cast<uintptr_t>(r_row)) & 15u) == 0u) {
            float4 * h4 = reinterpret_cast<float4 *>(h_row);
            const float4 * r4 = reinterpret_cast<const float4 *>(r_row);
            const int32_t n4 = ncols >> 2;
            for (int32_t c4 = static_cast<int32_t>(threadIdx.x);
                 c4 < n4;
                 c4 += static_cast<int32_t>(blockDim.x)) {
                float4 hv = h4[c4];
                const float4 rv = r4[c4];
                hv.x += rv.x;
                hv.y += rv.y;
                hv.z += rv.z;
                hv.w += rv.w;
                h4[c4] = hv;
                sum_sq = fmaf(hv.x, hv.x, sum_sq);
                sum_sq = fmaf(hv.y, hv.y, sum_sq);
                sum_sq = fmaf(hv.z, hv.z, sum_sq);
                sum_sq = fmaf(hv.w, hv.w, sum_sq);
            }
        } else {
            for (int32_t c = static_cast<int32_t>(threadIdx.x);
                 c < ncols;
                 c += static_cast<int32_t>(blockDim.x)) {
                const float h = h_row[c] + r_row[c];
                h_row[c] = h;
                sum_sq = fmaf(h, h, sum_sq);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        if (lane == 0) {
            s_warp[warp] = sum_sq;
        }
        __syncthreads();

        if (warp == 0) {
            float total_sq = (lane < kNumWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                total_sq += __shfl_xor_sync(0xffffffffu, total_sq, off);
            }
            if (lane == 0) {
                s_warp[0] = rsqrtf(total_sq / static_cast<float>(ncols) + eps);
            }
        }
        __syncthreads();
        const float inv_rms = s_warp[0];

        // Pass 2: read L1-hot updated `h_row` -> RMSNorm + optional FP32 store + Q8_1 block quantize.
        for (int32_t b = warp; b < nblocks_padded; b += kNumWarps) {
            const int32_t c = (b << 5) + lane;
            float y = 0.0f;
            if (c < ncols) {
                float w = 1.0f;
                if (weight != nullptr) {
                    w = strassen_load_rmsnorm_weight_f32(weight, weight_dtype, c);
                    if (add_one_offset != 0) {
                        w += 1.0f;
                    }
                }
                y = h_row[c] * inv_rms * w;
                if (norm_row != nullptr) {
                    norm_row[c] = y;
                }
            }

            float amax = fabsf(y);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const float d = amax / 127.0f;
            // Match b13235 quantize.cu: divide once, ties away from zero.
            const int32_t q = d > 0.0f ? static_cast<int32_t>(roundf(y / d)) : 0;

            int32_t q_sum = q;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
            }

            block_q8_1 * blk = y_row + b;
            blk->qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                const float s = d * static_cast<float>(q_sum);
                const uint32_t d_bits = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(d)));
                const uint32_t s_bits = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(s)));
                *reinterpret_cast<uint32_t *>(blk) = d_bits | (s_bits << 16);
            }
        }
        __syncthreads();
    }
}

// Qwen4Exp exact IEEE kernels: grouped RMSNorm+Q8_1, QSA pool/mask, LI fallback
__device__ __forceinline__ float strassen_load_f32_bf16(const void * p, int32_t dt, int64_t i) {
    return dt == GGML_TYPE_F32 ? static_cast<const float *>(p)[i] : __bfloat162float(static_cast<const __nv_bfloat16 *>(p)[i]);
}
__device__ __forceinline__ void strassen_store_f32_bf16(void * p, int32_t dt, int64_t i, float v) {
    if (dt == GGML_TYPE_F32) static_cast<float *>(p)[i] = v;
    else static_cast<__nv_bfloat16 *>(p)[i] = __float2bfloat16_rn(v);
}
__device__ __forceinline__ void strassen_store_mask_val(void * p, int32_t dt, int64_t i, bool allow) {
    if (dt == GGML_TYPE_F32) static_cast<float *>(p)[i] = allow ? 0.0f : -INFINITY;
    else static_cast<uint16_t *>(p)[i] = allow ? 0x0000u : (dt == GGML_TYPE_F16 ? 0xFC00u : 0xFF80u);
}
__device__ __forceinline__ float block_reduce_sum_256(float v, float * s_warp) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u), warp = static_cast<int32_t>(threadIdx.x >> 5);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_warp[0] = tot;
    }
    __syncthreads();
    const float res = s_warp[0];
    __syncthreads();
    return res;
}
__device__ __forceinline__ void quantize_q8_1_warp(float y, block_q8_1 * blk, int32_t lane) {
    float amax = fabsf(y);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float dq = amax / 127.0f;
    const int32_t q = dq > 0.0f ? static_cast<int32_t>(fminf(fmaxf(roundf(y / dq), -127.0f), 127.0f)) : 0;
    int32_t q_sum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
    blk->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        const uint32_t db = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(dq)));
        const uint32_t sb = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(dq * static_cast<float>(q_sum))));
        *reinterpret_cast<uint32_t *>(blk) = db | (sb << 16);
    }
}

__global__ void __launch_bounds__(256, 2) strassen_ggml_grouped_rms_norm_q8_1_kernel(
    const void * __restrict__ x, int32_t x_dt, const void * __restrict__ weight, int32_t w_dt,
    float eps, int32_t add_one, int32_t n_tokens, int32_t hc, int32_t d, int32_t nblocks_padded,
    block_q8_1 * __restrict__ dst_q8_1, void * __restrict__ dst_norm, int32_t dn_dt) {
    extern __shared__ float s_inv_rms[];
    __shared__ float s_warp[8];
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31u), warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t ncols = hc * d;
    for (int32_t t = static_cast<int32_t>(blockIdx.x); t < n_tokens; t += static_cast<int32_t>(gridDim.x)) {
        const int64_t tok_off = static_cast<int64_t>(t) * ncols;
        for (int32_t s = 0; s < hc; ++s) {
            const int64_t s_off = tok_off + static_cast<int64_t>(s) * d;
            float sum_sq = 0.0f;
            for (int32_t c = static_cast<int32_t>(threadIdx.x); c < d; c += 256) {
                const float v = strassen_load_f32_bf16(x, x_dt, s_off + c);
                sum_sq = fmaf(v, v, sum_sq);
            }
            const float tot = block_reduce_sum_256(sum_sq, s_warp);
            if (threadIdx.x == 0) s_inv_rms[s] = 1.0f / sqrtf(tot / static_cast<float>(d) + eps);
        }
        __syncthreads();
        if (dst_q8_1) {
            block_q8_1 * y_row = dst_q8_1 + static_cast<int64_t>(t) * nblocks_padded;
            for (int32_t b = warp; b < nblocks_padded; b += 8) {
                const int32_t col = (b << 5) + lane;
                float y = 0.0f;
                if (col < ncols) {
                    const float w = weight ? (strassen_load_rmsnorm_weight_f32(weight, w_dt, col) + (add_one ? 1.0f : 0.0f)) : 1.0f;
                    y = strassen_load_f32_bf16(x, x_dt, tok_off + col) * s_inv_rms[col / d] * w;
                    if (dst_norm) strassen_store_f32_bf16(dst_norm, dn_dt, tok_off + col, y);
                }
                quantize_q8_1_warp(y, y_row + b, lane);
            }
        } else {
            for (int32_t col = static_cast<int32_t>(threadIdx.x); col < ncols; col += 256) {
                const float w = weight ? (strassen_load_rmsnorm_weight_f32(weight, w_dt, col) + (add_one ? 1.0f : 0.0f)) : 1.0f;
                strassen_store_f32_bf16(dst_norm, dn_dt, tok_off + col, strassen_load_f32_bf16(x, x_dt, tok_off + col) * s_inv_rms[col / d] * w);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) strassen_qsa_pool_norm_kernel(
    const int32_t * __restrict__ d_pos, const void * __restrict__ k_norm_w, int32_t kw_dt,
    float eps, int32_t add_one, const float * __restrict__ key_cache, float * __restrict__ scratch,
    int32_t * __restrict__ ids_out, int32_t * __restrict__ pos4_out, int32_t m, int32_t idx_dim, int32_t kpool, int32_t kv_cap) {
    __shared__ float s_warp[8];
    const float inv_kpool = 1.0f / static_cast<float>(kpool);
    const uint32_t ukpool = static_cast<uint32_t>(kpool);
    for (int32_t t = static_cast<int32_t>(blockIdx.x); t < m; t += static_cast<int32_t>(gridDim.x)) {
        const int32_t pos = d_pos[t];
        float * srow = scratch + static_cast<int64_t>(t) * idx_dim;
        const uint32_t upos1 = static_cast<uint32_t>(pos + 1);
        if (pos < 0 || pos >= kv_cap || (upos1 % ukpool) != 0u) {
            if (threadIdx.x == 0) {
                ids_out[t] = -1;
                pos4_out[t] = 0; pos4_out[m + t] = 0; pos4_out[2 * m + t] = 0; pos4_out[3 * m + t] = 0;
            }
            for (int32_t c = static_cast<int32_t>(threadIdx.x); c < idx_dim; c += 256) srow[c] = 0.0f;
            __syncthreads();
            continue;
        }
        const int32_t p = static_cast<int32_t>(static_cast<uint32_t>(pos) / ukpool);
        const int32_t start = p * kpool;
        if (threadIdx.x == 0) {
            ids_out[t] = p;
            pos4_out[t] = start; pos4_out[m + t] = start; pos4_out[2 * m + t] = start; pos4_out[3 * m + t] = start;
        }
        float sum_sq = 0.0f;
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < idx_dim; c += 256) {
            float acc = 0.0f;
            const float * kc = key_cache + static_cast<int64_t>(start) * idx_dim + c;
            for (int32_t j = 0; j < kpool; ++j) acc += kc[static_cast<int64_t>(j) * idx_dim];
            const float mv = acc * inv_kpool;
            srow[c] = mv;
            sum_sq = fmaf(mv, mv, sum_sq);
        }
        const float inv_rms = 1.0f / sqrtf(block_reduce_sum_256(sum_sq, s_warp) / static_cast<float>(idx_dim) + eps);
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < idx_dim; c += 256) {
            const float w = k_norm_w ? (strassen_load_rmsnorm_weight_f32(k_norm_w, kw_dt, c) + (add_one ? 1.0f : 0.0f)) : 1.0f;
            srow[c] *= inv_rms * w;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) strassen_qsa_scatter_pooled_kernel(
    const float * __restrict__ scratch, const int32_t * __restrict__ ids, float * __restrict__ pooled,
    int32_t m, int32_t idx_dim, int32_t max_pools) {
    const int64_t total = static_cast<int64_t>(m) * idx_dim, stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t p = ids[idx / idx_dim];
        if (p >= 0 && p < max_pools) pooled[static_cast<int64_t>(p) * idx_dim + (idx % idx_dim)] = scratch[idx];
    }
}

__global__ void __launch_bounds__(256, 2) strassen_qsa_build_mask_from_topk_kernel(
    const int32_t * __restrict__ top_k_ids, const float * __restrict__ scores, const int32_t * __restrict__ d_pos,
    void * __restrict__ mask_out, int32_t mask_dt, int32_t m, int32_t n_pools, int32_t n_top, int32_t tk_stride, int32_t kpool, int32_t kv_len) {
    const int32_t n_take = (n_top < n_pools ? n_top : n_pools) < tk_stride ? (n_top < n_pools ? n_top : n_pools) : tk_stride;
    const uint32_t ukpool = static_cast<uint32_t>(kpool);
    const uint32_t top_cells = static_cast<uint32_t>(n_take) * ukpool;
    for (int32_t t = static_cast<int32_t>(blockIdx.x); t < m; t += static_cast<int32_t>(gridDim.x)) {
        const int64_t row_off = static_cast<int64_t>(t) * kv_len;
        for (int32_t k = static_cast<int32_t>(threadIdx.x); k < kv_len; k += 256) strassen_store_mask_val(mask_out, mask_dt, row_off + k, false);
        __syncthreads();
        const int32_t pos = d_pos[t];
        if (pos >= 0) {
            const int32_t * ids_row = top_k_ids + static_cast<int64_t>(t) * tk_stride;
            const float * sc_row = scores + static_cast<int64_t>(t) * n_pools;
            for (uint32_t i = threadIdx.x; i < top_cells; i += 256u) {
                const uint32_t r = i / ukpool;
                const int32_t p = ids_row[r];
                if (p >= 0 && p < n_pools && sc_row[p] > -INFINITY) {
                    const int32_t cell = p * kpool + static_cast<int32_t>(i - r * ukpool);
                    if (cell >= 0 && cell < kv_len) strassen_store_mask_val(mask_out, mask_dt, row_off + cell, true);
                }
            }
            const int32_t n_tail = static_cast<int32_t>(static_cast<uint32_t>(pos + 1) % ukpool);
            for (int32_t k = static_cast<int32_t>(threadIdx.x); k < n_tail; k += 256) {
                const int32_t cell = pos - k;
                if (cell >= 0 && cell < kv_len) strassen_store_mask_val(mask_out, mask_dt, row_off + cell, true);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) strassen_li_causal_mask_kernel(
    const int32_t * __restrict__ d_pos, float * __restrict__ scores_out, int32_t n_tokens, int32_t n_pools, int32_t kpool) {
    const int64_t total = static_cast<int64_t>(n_tokens) * n_pools, stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t pos = d_pos[idx / n_pools], vis = pos >= 0 ? (pos + 1) / kpool : 0;
        if (static_cast<int32_t>(idx % n_pools) >= vis) scores_out[idx] = -INFINITY;
    }
}

__global__ void __launch_bounds__(256) strassen_li_fallback_kernel(
    const float * __restrict__ q, const float * __restrict__ k_pooled, const int32_t * __restrict__ d_pos,
    float * __restrict__ scores_out, int32_t n_tokens, int32_t n_heads, int32_t idx_dim, int32_t n_pools, int32_t kpool) {
    const int64_t total = static_cast<int64_t>(n_tokens) * n_pools, stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(idx_dim));
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t t = static_cast<int32_t>(idx / n_pools), p = static_cast<int32_t>(idx % n_pools);
        const int32_t pos = d_pos[t], vis = pos >= 0 ? (pos + 1) / kpool : 0;
        if (p >= vis) { scores_out[idx] = -INFINITY; continue; }
        const float * kp = k_pooled + static_cast<int64_t>(p) * idx_dim;
        float acc = 0.0f;
        for (int32_t h = 0; h < n_heads; ++h) {
            const float * qh = q + (static_cast<int64_t>(t) * n_heads + h) * idx_dim;
            float dot = 0.0f;
            for (int32_t c = 0; c < idx_dim; ++c) dot = fmaf(qh[c], kp[c], dot);
            if (dot > 0.0f) acc = fmaf(dot, inv_sqrt_d, acc);
        }
        scores_out[idx] = acc;
    }
}

static inline unsigned int grid_1d_256(int64_t n) {
    return static_cast<unsigned int>(std::min<int64_t>(std::max<int64_t>((n + 255) / 256, 1), 65535));
}
static inline bool is_f32_bf16(int32_t dt) { return dt == GGML_TYPE_F32 || dt == GGML_TYPE_BF16; }
static inline bool is_norm_w_dtype(int32_t dt) { return dt == GGML_TYPE_F32 || dt == GGML_TYPE_F16 || dt == GGML_TYPE_BF16; }
static inline ggml_backend_cuda_context & borrow_ggml_cuda_ctx(int dev, cudaStream_t stream) {
    thread_local ggml_backend_cuda_context ctx(0);
    ctx.device = dev; ctx.curr_stream_no = 0;
    ctx.streams[dev][0] = stream ? stream : cudaStreamLegacy;
    return ctx;
}
static inline ggml_tensor make_dense_tensor(ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, const void * data) {
    ggml_tensor t{}; t.type = type; t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = ne3;
    const size_t es = ggml_type_size(type);
    t.nb[0] = es; t.nb[1] = es * static_cast<size_t>(ne0); t.nb[2] = t.nb[1] * static_cast<size_t>(ne1); t.nb[3] = t.nb[2] * static_cast<size_t>(ne2);
    t.data = const_cast<void *>(data);
    return t;
}

// ============================================================================
// Ported upstream host dispatch validation helpers (fail cleanly, never trap!)
// ============================================================================

static inline bool is_supported_quant_weight_type(int32_t t) {
    switch (static_cast<ggml_type>(t)) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

static inline bool is_supported_fattn_kv_type(int32_t t) {
    switch (static_cast<ggml_type>(t)) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static inline bool is_supported_mmq_j(int j, bool fallback) {
    if (fallback) {
        return j == 8 || j == 16 || j == 32 || j == 64 || j == 128;
    }
    return j == 8 || j == 16 || j == 24 || j == 32 || j == 40 || j == 48 ||
           j == 64 || j == 80 || j == 96 || j == 112 || j == 128;
}

static inline int select_mmq_j_best(
        ggml_type type, int64_t ncols_opt, bool fallback, int cc, size_t smpbo, int * nthreads_out) {
    int j_best = 0;
    int ntiles_best = INT_MAX;
    for (int j = 8; j <= 128 && ntiles_best > 1; j += 8) {
        if (!is_supported_mmq_j(j, fallback)) {
            continue;
        }
        const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(type, j, fallback, cc, GGML_PREC_Q8);
        if (cfg.type == GGML_TYPE_COUNT) {
            continue;
        }
        if (mmq_get_nbytes_shared(cfg, cc) > smpbo) {
            continue;
        }
        const int ntiles_x = static_cast<int>((ncols_opt + cfg.J - 1) / cfg.J);
        if (ntiles_x < ntiles_best) {
            j_best = j;
            if (nthreads_out) {
                *nthreads_out = cfg.nthreads;
            }
            ntiles_best = ntiles_x;
        }
    }
    return j_best;
}

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline bool is_supported_get_rows_src0(int32_t src0_type, int32_t dst_type) {
    if (dst_type == GGML_TYPE_I32) {
        return src0_type == GGML_TYPE_I32;
    }
    switch (static_cast<ggml_type>(src0_type)) {
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

static inline bool is_supported_topk_moe_experts(int32_t n) {
    switch (n) {
        case 1: case 2: case 4: case 8: case 16: case 32: case 64:
        case 128: case 256: case 288: case 384: case 512: case 576:
            return true;
        default:
            return false;
    }
}

static int validate_fattn_vec_desc(
        const StrassenGgmlFattnVecDesc & d,
        int & out_ncols,
        bool & out_softcap,
        int & out_parallel_blocks,
        size_t & out_workspace_bytes) {
    if (d.head_dim != 64 && d.head_dim != 128 && d.head_dim != 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (!is_supported_fattn_kv_type(d.type_k) || d.type_k != d.type_v) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (d.n_q <= 0 || d.n_head_q <= 0 || d.n_head_kv <= 0 || (d.n_head_q % d.n_head_kv) != 0 || d.n_seqs <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (d.kv_capacity <= 0 || (d.kv_capacity % 128) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const bool use_softcap = (d.logit_softcap != 0.0f);
    if (use_softcap && d.head_dim == 64) {
        // Guard against NO_DEVICE_CODE: D=64 softcap is not instantiated.
        return static_cast<int>(cudaErrorNotSupported);
    }
    if ((d.q_nb1 % static_cast<int64_t>(sizeof(float2))) != 0 ||
        (d.q_nb2 % static_cast<int64_t>(sizeof(float2))) != 0 ||
        (d.q_nb3 % static_cast<int64_t>(sizeof(float2))) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (d.mask != nullptr) {
        if (d.mask_ne1 < d.n_q || d.mask_ne2 <= 0 || d.mask_ne3 <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if ((d.mask_nb1 % static_cast<int64_t>(sizeof(half))) != 0 ||
            (d.mask_nb2 % static_cast<int64_t>(sizeof(half))) != 0 ||
            (d.mask_nb3 % static_cast<int64_t>(sizeof(half))) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }

    const int id = ggml_cuda_get_device();
    const auto & dev = ggml_cuda_info().devices[id];
    if (dev.cc < GGML_CUDA_CC_AMPERE) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    const int ncols = (d.n_q == 1) ? 1 : 2;
    int max_blocks_per_sm = 1;
    int occ_rc = 0;
    const ggml_type kv_t = static_cast<ggml_type>(d.type_k);
    if (d.head_dim == 64) {
        occ_rc = strassen_ggml::fattn_vec_max_blocks_per_sm_d64(kv_t, ncols, use_softcap, &max_blocks_per_sm);
    } else if (d.head_dim == 128) {
        occ_rc = strassen_ggml::fattn_vec_max_blocks_per_sm_d128(kv_t, ncols, use_softcap, &max_blocks_per_sm);
    } else {
        occ_rc = strassen_ggml::fattn_vec_max_blocks_per_sm_d256(kv_t, ncols, use_softcap, &max_blocks_per_sm);
    }
    if (occ_rc != 0) {
        return occ_rc;
    }
    if (max_blocks_per_sm < 1) {
        max_blocks_per_sm = 1;
    }

    const int ntiles_x = (d.n_q + ncols - 1) / ncols;
    const int ntiles_dst = ntiles_x * d.n_head_q * d.n_seqs;
    const int ntiles_kv = d.kv_capacity / 128; // exact because kv_capacity % 128 == 0
    const int max_combine_blocks = static_cast<int>(dev.smpb / sizeof(float2));
    const int max_allowed_pb = std::max(1, std::min(ntiles_kv, max_combine_blocks));

    int parallel_blocks = 1;
    if (d.parallel_blocks > 0) {
        if (d.parallel_blocks > max_allowed_pb) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        parallel_blocks = d.parallel_blocks;
    } else {
        parallel_blocks = std::min(max_blocks_per_sm, max_allowed_pb);
        const int blocks_per_wave = std::max(1, dev.nsm * max_blocks_per_sm);
        int nwaves_best = 0;
        int eff_best = 0;
        for (int pb = parallel_blocks; pb <= max_allowed_pb; ++pb) {
            const int nblocks_total = ntiles_dst * pb;
            const int nwaves = (nblocks_total + blocks_per_wave - 1) / blocks_per_wave;
            const int eff = (100 * nblocks_total) / (nwaves * blocks_per_wave);
            if (eff_best >= 95 && nwaves > nwaves_best) {
                break;
            }
            if (eff > eff_best) {
                nwaves_best = nwaves;
                eff_best = eff;
                parallel_blocks = pb;
            }
        }
    }

    size_t ws_bytes = 0;
    if (parallel_blocks > 1) {
        const size_t nrows_kqv = static_cast<size_t>(d.n_q) * static_cast<size_t>(d.n_head_q) * static_cast<size_t>(d.n_seqs);
        const size_t nelem_kqv = nrows_kqv * static_cast<size_t>(d.head_dim);
        const size_t tmp_bytes = align_up_256(static_cast<size_t>(parallel_blocks) * nelem_kqv * sizeof(float));
        const size_t meta_bytes = align_up_256(static_cast<size_t>(parallel_blocks) * nrows_kqv * sizeof(float2));
        ws_bytes = tmp_bytes + meta_bytes;
    }

    out_ncols = ncols;
    out_softcap = use_softcap;
    out_parallel_blocks = parallel_blocks;
    out_workspace_bytes = ws_bytes;
    return static_cast<int>(cudaSuccess);
}

template <typename Fn>
static int guard_ffi(Fn && fn) {
    try {
        return fn();
    } catch (const strassen_ggml::GgmlCudaError & e) {
        return e.cuda_err != 0 ? e.cuda_err : static_cast<int>(cudaErrorUnknown);
    } catch (const strassen_ggml::GgmlAbortError &) {
        return static_cast<int>(cudaErrorInvalidValue);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[strassen-ggml] unexpected exception: %s\n", e.what());
        return static_cast<int>(cudaErrorUnknown);
    } catch (...) {
        return static_cast<int>(cudaErrorUnknown);
    }
}

} // namespace

// ============================================================================
// 16 typed `extern "C"` C-ABI entrypoints (declared in generated `kernel_table.hpp`)
// ============================================================================

STRASSEN_EXPORT int strassen_ggml_quantize_q8_1(
        const void * x, int32_t x_type, void * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0_padded, int64_t ne1, int64_t ne2, int64_t ne3,
        cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!x || !vy) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const ggml_type t = static_cast<ggml_type>(x_type);
        if (t != GGML_TYPE_F32 && t != GGML_TYPE_BF16) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (ne00 <= 0 || ne0_padded < ne00 || (ne0_padded % MATRIX_ROW_PADDING) != 0 ||
            ne1 <= 0 || ne2 <= 0 || ne3 <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (ne1 > 1 && s01 < ne00) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        quantize_row_q8_1_cuda(x, t, vy, ne00, s01, s02, s03, ne0_padded, ne1, ne2, ne3, stream);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_rms_norm_q8_1(
        const float * x, const void * weight, int32_t weight_dtype,
        float eps, int32_t add_one_offset, int32_t nrows, int32_t ncols,
        void * dst_q8_1, float * dst_norm_opt, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!x || !dst_q8_1 || nrows <= 0 || ncols <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (weight != nullptr) {
            const ggml_type wt = static_cast<ggml_type>(weight_dtype);
            if (wt != GGML_TYPE_F32 && wt != GGML_TYPE_F16 && wt != GGML_TYPE_BF16) {
                return static_cast<int>(cudaErrorNotSupported);
            }
        }
        const int64_t ne0_padded_64 =
            ((static_cast<int64_t>(ncols) + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) *
            MATRIX_ROW_PADDING;
        if (ne0_padded_64 > INT_MAX) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int32_t nblocks_padded = static_cast<int32_t>(ne0_padded_64 / QK8_1);
        const unsigned int blocks = static_cast<unsigned int>(nrows < 65535 ? nrows : 65535);
        constexpr int kThreads = 256;
        strassen_ggml_rms_norm_q8_1_kernel<<<blocks, kThreads, 0, stream>>>(
            x,
            weight,
            weight_dtype,
            eps,
            add_one_offset,
            nrows,
            ncols,
            nblocks_padded,
            static_cast<block_q8_1 *>(dst_q8_1),
            dst_norm_opt);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_add_rms_norm_q8_1(
        float * hidden_inout, const float * residual, const void * weight, int32_t weight_dtype,
        float eps, int32_t add_one_offset, int32_t nrows, int32_t ncols,
        void * dst_q8_1, float * dst_norm_opt, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!hidden_inout || !residual || !dst_q8_1 || nrows <= 0 || ncols <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (weight != nullptr) {
            const ggml_type wt = static_cast<ggml_type>(weight_dtype);
            if (wt != GGML_TYPE_F32 && wt != GGML_TYPE_F16 && wt != GGML_TYPE_BF16) {
                return static_cast<int>(cudaErrorNotSupported);
            }
        }
        const int64_t ne0_padded_64 =
            ((static_cast<int64_t>(ncols) + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) *
            MATRIX_ROW_PADDING;
        if (ne0_padded_64 > INT_MAX) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int32_t nblocks_padded = static_cast<int32_t>(ne0_padded_64 / QK8_1);
        const unsigned int blocks = static_cast<unsigned int>(nrows < 65535 ? nrows : 65535);
        constexpr int kThreads = 256;
        strassen_ggml_add_rms_norm_q8_1_kernel<<<blocks, kThreads, 0, stream>>>(
            hidden_inout,
            residual,
            weight,
            weight_dtype,
            eps,
            add_one_offset,
            nrows,
            ncols,
            nblocks_padded,
            static_cast<block_q8_1 *>(dst_q8_1),
            dst_norm_opt);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_quantize_mmq_q8_1(
        const void * x, int32_t x_type, const int32_t * ids, void * vy,
        int32_t weight_type, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0_padded, int64_t ne1, int64_t ne2, int64_t ne3,
        int32_t scatter_dedup, int32_t n_expert_used, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!x || !vy) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const ggml_type xt = static_cast<ggml_type>(x_type);
        if (xt != GGML_TYPE_F32 && xt != GGML_TYPE_BF16) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (!is_supported_quant_weight_type(weight_type)) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (ne00 <= 0 || ne0_padded < ne00 || (ne0_padded % MATRIX_ROW_PADDING) != 0 ||
            ne1 <= 0 || ne2 <= 0 || ne3 <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const ggml_type wt = static_cast<ggml_type>(weight_type);
        if (scatter_dedup != 0) {
            if (!ids || n_expert_used <= 0 || ne3 != 1) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            // In scatter-dedup mode: `ne2` = n_tokens, `ne1` = nrows_dst = n_tokens * n_expert_used,
            // `s02` = stride_token (in elements of x).
            quantize_scatter_mmq_q8_1_cuda(
                x, xt, ids, vy, wt, ne00, s02, ne0_padded, ne2, ne1, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(
                x, xt, ids, vy, wt, ne00, s01, s02, s03, ne0_padded, ne1, ne2, ne3, stream);
        }
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_mmvq(const StrassenGgmlMmvqDesc * desc, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!desc || !desc->vx || !desc->vy_q8_1 || !desc->dst) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (!is_supported_quant_weight_type(desc->weight_type)) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const ggml_type wt = static_cast<ggml_type>(desc->weight_type);
        const int64_t blck = ggml_blck_size(wt);
        if (desc->ncols_x <= 0 || (desc->ncols_x % blck) != 0 || desc->nrows_x <= 0 || desc->ncols_dst <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->ncols_dst > 8) { // MMVQ_MAX_BATCH_SIZE
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (desc->nchannels_x <= 0 || desc->nchannels_y <= 0 || desc->nchannels_dst <= 0 ||
            desc->nsamples_x <= 0 || desc->nsamples_dst <= 0 ||
            (desc->nsamples_dst % desc->nsamples_x) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const bool has_fusion = (desc->gate != nullptr || desc->x_bias != nullptr || desc->gate_bias != nullptr);
        if (desc->gate != nullptr && (desc->glu_op < 0 || desc->glu_op >= static_cast<int32_t>(GGML_GLU_OP_COUNT))) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int id = ggml_cuda_get_device();
        const int cc = ggml_cuda_info().devices[id].cc;
        if (cc < GGML_CUDA_CC_AMPERE) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (desc->ids != nullptr) {
            if (desc->nsamples_x != 1 || desc->nsamples_dst != 1 || desc->ids_stride < desc->nchannels_dst) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            if (has_fusion && desc->ncols_dst > strassen_ggml::mmvq_mmid_max_batch(wt, cc)) {
                return static_cast<int>(cudaErrorNotSupported);
            }
        } else {
            if ((desc->nchannels_dst % desc->nchannels_x) != 0) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            if (has_fusion && desc->ncols_dst != 1) {
                return static_cast<int>(cudaErrorNotSupported);
            }
        }
        return strassen_ggml::launch_mmvq(*desc, stream);
    });
}

STRASSEN_EXPORT int strassen_ggml_mmq_workspace_bytes(
        int32_t weight_type, int32_t ncols_x, int32_t nrows_x, int32_t ncols_opt,
        int32_t ntj_override, int32_t nchannels_y, int32_t nsamples_y, int32_t has_fusion,
        size_t * out_fixup_bytes, int32_t * out_j_best, size_t * out_src1_pad_bytes) {
    return guard_ffi([&]() -> int {
        if (!out_fixup_bytes || !out_j_best || !out_src1_pad_bytes) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (!is_supported_quant_weight_type(weight_type)) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const ggml_type wt = static_cast<ggml_type>(weight_type);
        const int64_t blck = ggml_blck_size(wt);
        if (ncols_x <= 0 || (ncols_x % blck) != 0 || nrows_x <= 0 || ncols_opt <= 0 ||
            nchannels_y <= 0 || nsamples_y <= 0 || ntj_override < 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const bool fallback = ggml_cuda_mmq_needs_fallback(nrows_x);
        if (has_fusion != 0 && (fallback || !ggml_cuda_mmq_fusion_supported(wt))) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const int id = ggml_cuda_get_device();
        const auto & dev = ggml_cuda_info().devices[id];
        if (dev.cc < GGML_CUDA_CC_AMPERE) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        int nthreads_best = 0;
        const int j_best = select_mmq_j_best(wt, ncols_opt, fallback, dev.cc, dev.smpbo, &nthreads_best);
        if (j_best <= 0) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(wt, j_best, fallback, dev.cc, GGML_PREC_Q8);
        const size_t load_chunk = static_cast<size_t>(nthreads_best) * sizeof(int);
        const size_t src1_pad = ((static_cast<size_t>(j_best) * sizeof(block_q8_1_mmq) + load_chunk - 1) / load_chunk) * load_chunk;

        size_t fixup_bytes = 0;
        if (has_fusion == 0 && cfg.stream_k) {
            const int ntj = (ntj_override > 0) ? ntj_override : ((ncols_opt + j_best - 1) / j_best);
            const int nti = (nrows_x + cfg.I - 1) / cfg.I;
            const int ntzw = nchannels_y * nsamples_y;
            const int ntiles_dst = ntj * nti * ntzw;
            const int tiles_nwaves = (ntiles_dst + dev.nsm - 1) / dev.nsm;
            const int tiles_eff = (100 * ntiles_dst) / (dev.nsm * tiles_nwaves);
            const int k_chunks = (ncols_x + cfg.K_vram - 1) / cfg.K_vram;
            const int nwork = ntiles_dst * k_chunks;
            const int nblocks_sk = (tiles_eff >= 90) ? ntiles_dst : std::min(dev.nsm, nwork);
            if (nblocks_sk > 0 && (ntiles_dst % nblocks_sk) != 0) {
                fixup_bytes = static_cast<size_t>(nblocks_sk) * static_cast<size_t>(cfg.J) *
                              static_cast<size_t>(cfg.I) * sizeof(float);
            }
        }
        *out_fixup_bytes = fixup_bytes;
        *out_j_best = j_best;
        *out_src1_pad_bytes = src1_pad;
        return static_cast<int>(cudaSuccess);
    });
}

STRASSEN_EXPORT int strassen_ggml_mmq(const StrassenGgmlMmqDesc * desc, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!desc || !desc->vx || !desc->vy_mmq_q8_1 || !desc->dst) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if ((desc->ids_dst == nullptr) != (desc->tile_spec == nullptr)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (!is_supported_quant_weight_type(desc->weight_type)) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const ggml_type wt = static_cast<ggml_type>(desc->weight_type);
        const int64_t blck = ggml_blck_size(wt);
        if (desc->ncols_x <= 0 || (desc->ncols_x % blck) != 0 || desc->nrows_x <= 0 ||
            desc->ncols_dst <= 0 || desc->ncols_y <= 0 || desc->nrows_dst < desc->nrows_x ||
            desc->nchannels_x <= 0 || desc->nchannels_y <= 0 ||
            desc->nsamples_x <= 0 || desc->nsamples_y <= 0 ||
            (desc->nsamples_y % desc->nsamples_x) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (!desc->ids_dst && (desc->nchannels_y % desc->nchannels_x) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const bool fallback = ggml_cuda_mmq_needs_fallback(desc->nrows_x);
        const bool has_fusion = (desc->gate != nullptr);
        if (has_fusion) {
            if (fallback || !ggml_cuda_mmq_fusion_supported(wt)) {
                return static_cast<int>(cudaErrorNotSupported);
            }
            if (desc->glu_op < 0 || desc->glu_op >= static_cast<int32_t>(GGML_GLU_OP_COUNT)) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
        }
        const int id = ggml_cuda_get_device();
        const auto & dev = ggml_cuda_info().devices[id];
        if (dev.cc < GGML_CUDA_CC_AMPERE) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        int j_best = desc->j_best;
        if (j_best == 0) {
            j_best = select_mmq_j_best(wt, desc->ncols_dst, fallback, dev.cc, dev.smpbo, nullptr);
        }
        if (!is_supported_mmq_j(j_best, fallback)) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const ggml_cuda_mmq_config cfg = ggml_cuda_mmq_get_config(wt, j_best, fallback, dev.cc, GGML_PREC_Q8);
        if (cfg.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(cfg, dev.cc) > dev.smpbo) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const int ntj = (desc->ntj > 0) ? desc->ntj : ((desc->ncols_dst + j_best - 1) / j_best);
        if (ntj <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->ids_dst != nullptr && desc->ntj <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }

        switch (wt) {
            case GGML_TYPE_Q4_0: return strassen_ggml::launch_mmq_q4_0(*desc, j_best, fallback, ntj, stream);
            case GGML_TYPE_Q4_1: return strassen_ggml::launch_mmq_q4_1(*desc, j_best, fallback, ntj, stream);
            case GGML_TYPE_Q5_0: return strassen_ggml::launch_mmq_q5_0(*desc, j_best, fallback, ntj, stream);
            case GGML_TYPE_Q5_1: return strassen_ggml::launch_mmq_q5_1(*desc, j_best, fallback, ntj, stream);
            case GGML_TYPE_Q8_0: return strassen_ggml::launch_mmq_q8_0(*desc, j_best, fallback, ntj, stream);
            case GGML_TYPE_Q4_K: return strassen_ggml::launch_mmq_q4_k(*desc, j_best, fallback, ntj, stream);
            case GGML_TYPE_Q5_K: return strassen_ggml::launch_mmq_q5_k(*desc, j_best, fallback, ntj, stream);
            case GGML_TYPE_Q6_K: return strassen_ggml::launch_mmq_q6_k(*desc, j_best, fallback, ntj, stream);
            default:             return static_cast<int>(cudaErrorNotSupported);
        }
    });
}

STRASSEN_EXPORT int strassen_ggml_mmid_plan(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, void * tile_spec,
        int32_t n_experts, int32_t n_tokens, int32_t n_expert_used, int32_t nchannels_y,
        int32_t tile_width, int32_t si1, int32_t sis1, int32_t write_inverse,
        float * dst, int32_t nrows, int64_t stride_channel_dst, int64_t stride_col_dst,
        cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!ids || !ids_src1 || !ids_dst || !tile_spec) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (n_experts <= 0 || n_tokens <= 0 || n_expert_used <= 0 || n_expert_used > n_experts ||
            nchannels_y <= 0 || tile_width <= 0 || (tile_width % 8) != 0 || tile_width > 128 ||
            si1 < n_expert_used || sis1 < 1) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (dst != nullptr && (nrows <= 0 || stride_channel_dst < nrows)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        ggml_cuda_launch_mm_ids_helper(
            ids, ids_src1, ids_dst, static_cast<ggml_cuda_mm_id_tile_spec *>(tile_spec),
            n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1,
            write_inverse != 0, dst, nrows, stride_channel_dst, stride_col_dst, stream);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_set_kv_max(
        const int32_t * d_seq_len, int32_t * kv_max_out, void * mask_f16_out,
        int32_t n_seqs, int32_t ntiles_x, int32_t n_q, int32_t kv_capacity,
        cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!d_seq_len || !kv_max_out) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (n_seqs <= 0 || ntiles_x <= 0 || n_q <= 0 || kv_capacity <= 0 || (kv_capacity % 128) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int64_t total_kv_max = static_cast<int64_t>(n_seqs) * ntiles_x;
        const int64_t total_mask = mask_f16_out ? (static_cast<int64_t>(n_seqs) * n_q * kv_capacity) : 0;
        const int64_t work = std::max(total_kv_max, total_mask);
        constexpr int kThreads = 256;
        int64_t blocks = (work + kThreads - 1) / kThreads;
        if (blocks < 1) {
            blocks = 1;
        } else if (blocks > 65535) {
            blocks = 65535;
        }
        strassen_ggml_set_kv_max_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
            d_seq_len, kv_max_out, static_cast<half *>(mask_f16_out), n_seqs, ntiles_x, n_q, kv_capacity);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_kv_scatter(
        const float * k_src, const float * v_src, const int32_t * d_pos,
        void * k_cache, void * v_cache, int32_t kv_type,
        int32_t n_seqs, int32_t n_q, int32_t n_head_kv, int32_t head_dim,
        int32_t kv_capacity, int32_t is_ring, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!k_src || !v_src || !d_pos || !k_cache || !v_cache) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (n_seqs <= 0 || n_q <= 0 || n_head_kv <= 0 || head_dim <= 0 || kv_capacity <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (n_head_kv > 65535 || static_cast<int64_t>(n_seqs) * 2 > 65535) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (!is_supported_fattn_kv_type(kv_type)) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const dim3 grid(
            static_cast<unsigned int>(n_q),
            static_cast<unsigned int>(n_head_kv),
            static_cast<unsigned int>(n_seqs * 2));
        constexpr int kThreads = 128;
        if (kv_type == static_cast<int32_t>(GGML_TYPE_Q8_0)) {
            if ((head_dim % 32) != 0) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            strassen_ggml_kv_scatter_q8_0_kernel<<<grid, kThreads, 0, stream>>>(
                k_src, v_src, d_pos,
                static_cast<uint8_t *>(k_cache), static_cast<uint8_t *>(v_cache),
                n_q, n_head_kv, head_dim, kv_capacity, is_ring);
        } else if (kv_type == static_cast<int32_t>(GGML_TYPE_Q4_0)) {
            if ((head_dim % 32) != 0) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            strassen_ggml_kv_scatter_q4_0_kernel<<<grid, kThreads, 0, stream>>>(
                k_src, v_src, d_pos,
                static_cast<uint8_t *>(k_cache), static_cast<uint8_t *>(v_cache),
                n_q, n_head_kv, head_dim, kv_capacity, is_ring);
        } else {
            strassen_ggml_kv_scatter_dense_kernel<<<grid, kThreads, 0, stream>>>(
                k_src, v_src, d_pos, k_cache, v_cache, kv_type,
                n_q, n_head_kv, head_dim, kv_capacity, is_ring);
        }
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_qsa_sparse_mask(
        const float * iq, const float * ik, const int32_t * d_pos,
        float * key_cache, float * pooled_keys, void * mask_f16_out,
        int32_t m, int32_t indexer_dim, int32_t pool_size,
        int32_t top_k_blocks, int32_t kv_capacity, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!ik || !d_pos || !key_cache || !pooled_keys) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (mask_f16_out != nullptr && !iq) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (m <= 0 || indexer_dim <= 0 || pool_size <= 0 || top_k_blocks <= 0 || kv_capacity <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int32_t num_pools = (kv_capacity + pool_size - 1) / pool_size;
        const size_t smem_bytes =
            static_cast<size_t>(num_pools) * sizeof(float) + static_cast<size_t>(num_pools);
        if (mask_f16_out != nullptr) {
            const int id = ggml_cuda_get_device();
            const size_t smpb = ggml_cuda_info().devices[id].smpb;
            if (smem_bytes > smpb) {
                return static_cast<int>(cudaErrorNotSupported);
            }
        }
        const int64_t total_kv = static_cast<int64_t>(m) * indexer_dim;
        constexpr int kThreads = 256;
        int64_t blocks = (total_kv + kThreads - 1) / kThreads;
        if (blocks < 1) {
            blocks = 1;
        } else if (blocks > 65535) {
            blocks = 65535;
        }
        strassen_qsa_scatter_keys_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
            ik, d_pos, key_cache, m, indexer_dim, kv_capacity);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
        strassen_qsa_update_pools_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
            d_pos, key_cache, pooled_keys, m, indexer_dim, pool_size, kv_capacity);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
        if (mask_f16_out != nullptr) {
            strassen_qsa_build_mask_kernel<<<static_cast<unsigned int>(m), kThreads, smem_bytes, stream>>>(
                iq, d_pos, pooled_keys, static_cast<half *>(mask_f16_out),
                indexer_dim, pool_size, top_k_blocks, kv_capacity, num_pools);
            return static_cast<int>(cudaGetLastError());
        }
        return static_cast<int>(cudaSuccess);
    });
}

STRASSEN_EXPORT int strassen_ggml_fattn_vec_workspace_bytes(
        const StrassenGgmlFattnVecDesc * desc, size_t * out_bytes, int32_t * out_parallel_blocks) {
    return guard_ffi([&]() -> int {
        if (!desc || !out_bytes || !out_parallel_blocks) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        int ncols = 1;
        bool softcap = false;
        int pb = 1;
        size_t ws_bytes = 0;
        const int rc = validate_fattn_vec_desc(*desc, ncols, softcap, pb, ws_bytes);
        if (rc != 0) {
            return rc;
        }
        *out_bytes = ws_bytes;
        *out_parallel_blocks = pb;
        return static_cast<int>(cudaSuccess);
    });
}

STRASSEN_EXPORT int strassen_ggml_fattn_vec(const StrassenGgmlFattnVecDesc * desc, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!desc || !desc->q || !desc->k || !desc->v || !desc->dst) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        int ncols = 1;
        bool softcap = false;
        int pb = 1;
        size_t ws_bytes = 0;
        const int rc = validate_fattn_vec_desc(*desc, ncols, softcap, pb, ws_bytes);
        if (rc != 0) {
            return rc;
        }
        if (pb > 1 && (!desc->workspace || desc->workspace_bytes < ws_bytes)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->head_dim == 64) {
            return strassen_ggml::launch_fattn_vec_d64(*desc, pb, stream);
        }
        if (desc->head_dim == 128) {
            return strassen_ggml::launch_fattn_vec_d128(*desc, pb, stream);
        }
        if (desc->head_dim == 256) {
            return strassen_ggml::launch_fattn_vec_d256(*desc, pb, stream);
        }
        return static_cast<int>(cudaErrorNotSupported);
    });
}

STRASSEN_EXPORT int strassen_ggml_gdn(const StrassenGgmlGdnDesc * desc, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!desc || !desc->q || !desc->k || !desc->v || !desc->g || !desc->beta ||
            !desc->state_in || !desc->dst || !desc->state_out) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->s_v != 16 && desc->s_v != 32 && desc->s_v != 64 && desc->s_v != 128) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (desc->h_v <= 0 || desc->h_qk <= 0 || (desc->h_v % desc->h_qk) != 0 ||
            desc->n_tokens <= 0 || desc->n_seqs <= 0 || desc->rq3 <= 0 || (desc->n_seqs % desc->rq3) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return strassen_ggml::launch_gdn(*desc, stream);
    });
}

STRASSEN_EXPORT int strassen_ggml_ssm_conv(const StrassenGgmlSsmConvDesc * desc, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!desc || !desc->src0 || !desc->src1 || !desc->dst) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        switch (desc->nc) {
            case 2: case 3: case 4: case 5: case 7: case 9: case 15:
                break;
            default:
                return static_cast<int>(cudaErrorNotSupported);
        }
        if (desc->nr <= 0 || (desc->nr % 128) != 0 || desc->n_t <= 0 || desc->n_s <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->src0_nb0 != static_cast<int32_t>(sizeof(float))) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->bias != nullptr && desc->apply_silu == 0) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        return strassen_ggml::launch_ssm_conv(*desc, stream);
    });
}

STRASSEN_EXPORT int strassen_ggml_ssm_conv_state(const StrassenGgmlSsmConvStateDesc * desc, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!desc || !desc->state || !desc->x || !desc->conv_w || !desc->store || !desc->silu_dst) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->d_conv != 4) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (desc->nr <= 0 || (desc->nr % 128) != 0 || desc->n_t <= 0 || desc->n_t > 32 ||
            desc->n_s <= 0 || desc->n_dst < 1 || desc->n_dst > static_cast<int64_t>(desc->d_conv - 1 + desc->n_t)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return strassen_ggml::launch_ssm_conv_state(*desc, stream);
    });
}

STRASSEN_EXPORT int strassen_ggml_topk_moe(const StrassenGgmlTopkMoeDesc * desc, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!desc || !desc->logits || !desc->weights_out || !desc->ids_out) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->n_rows <= 0 || desc->n_expert_used <= 0 || desc->n_expert_used > desc->n_experts) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (!is_supported_topk_moe_experts(desc->n_experts)) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (desc->with_norm != 0 && desc->delayed_softmax != 0) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (desc->n_groups > 0) {
            if ((desc->n_experts % desc->n_groups) != 0 ||
                desc->n_group_used <= 0 || desc->n_group_used > desc->n_groups) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
        }
        return strassen_ggml::launch_topk_moe(*desc, stream);
    });
}

STRASSEN_EXPORT int strassen_ggml_top_k_f32(
        const float * x, int32_t * ids, int32_t ncols, int32_t nrows, int32_t k,
        void * scratch, size_t scratch_bytes, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!x || !ids || !scratch || nrows <= 0 || k <= 0 || k > ncols) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        ScratchPool pool(scratch, scratch_bytes);
        strassen_ggml::launch_top_k(pool, x, ids, ncols, nrows, k, stream);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_mul_mat_vec_f(
        const void * weight, int32_t weight_type, const void * x, int32_t x_type, float * out,
        int32_t cols, int32_t rows, int32_t batch, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        // Both are read in pairs.
        const auto aligned = [](const void * p) { return p && reinterpret_cast<uintptr_t>(p) % 8 == 0; };
        if (!aligned(weight) || !aligned(x) || !out || cols <= 0 || cols % 2 != 0 || rows <= 0 || batch <= 0 || batch > 8) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return strassen_ggml::launch_mul_mat_vec_f(
            weight, static_cast<ggml_type>(weight_type), x, static_cast<ggml_type>(x_type), out, cols, rows, batch, stream);
    });
}

STRASSEN_EXPORT int strassen_ggml_rms_norm(
        const void * x, int32_t x_type, const float * weight, int32_t weight_rows, void * out,
        int32_t cols, int32_t rows, int32_t batch, float eps, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!x || !out || cols <= 0 || rows <= 0 || batch <= 0 || (weight && weight_rows != 1 && weight_rows != rows)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return strassen_ggml::launch_rms_norm(
            x, static_cast<ggml_type>(x_type), weight, weight_rows, out, cols, rows, batch, eps, stream);
    });
}

STRASSEN_EXPORT int strassen_ggml_get_rows(
        const void * src0, int32_t src0_type, const int32_t * ids, void * dst, int32_t dst_type,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!src0 || !ids || !dst) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const ggml_type dt = static_cast<ggml_type>(dst_type);
        if (dt != GGML_TYPE_F32 && dt != GGML_TYPE_F16 && dt != GGML_TYPE_BF16 && dt != GGML_TYPE_I32) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        if (!is_supported_get_rows_src0(src0_type, dst_type)) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        const ggml_type st = static_cast<ggml_type>(src0_type);
        const int64_t blck = ggml_blck_size(st);
        if (blck <= 0 || ne00 <= 0 || (ne00 % blck) != 0 || ne10 <= 0 || ne11 <= 0 || ne12 <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        get_rows_cuda(src0, st, ids, dst, dt,
                      ne00, nb01, nb02, nb03,
                      ne10, ne11, ne12, nb10, nb11, nb12,
                      nb1, nb2, nb3, stream);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_rope(const StrassenGgmlRopeDesc * desc, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!desc || !desc->src || !desc->pos || !desc->dst) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (desc->ne00 <= 0 || (desc->ne00 % 2) != 0 ||
            desc->n_dims <= 0 || desc->n_dims > desc->ne00 || (desc->n_dims % 2) != 0 ||
            desc->ne01 <= 0 || desc->ne02 <= 0 || desc->ne03 <= 0 ||
            desc->n_ctx_orig <= 0 || desc->freq_base <= 0.0f) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const bool is_vision = (desc->mode == GGML_ROPE_TYPE_VISION);
        const bool is_mrope = ((desc->mode & GGML_ROPE_TYPE_MROPE) != 0) && !is_vision;
        if (is_mrope && desc->section0 <= 0 && desc->section1 <= 0 && desc->section2 <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (is_vision) {
            if (desc->n_dims != desc->ne00 / 2 || desc->row_indices != nullptr) {
                return static_cast<int>(cudaErrorNotSupported);
            }
            if (desc->src_type != desc->dst_type ||
                (desc->src_type != GGML_TYPE_F32 && desc->src_type != GGML_TYPE_F16 && desc->src_type != GGML_TYPE_BF16)) {
                return static_cast<int>(cudaErrorNotSupported);
            }
        } else {
            const bool valid_pair =
                (desc->src_type == GGML_TYPE_F32  && desc->dst_type == GGML_TYPE_F32)  ||
                (desc->src_type == GGML_TYPE_F32  && desc->dst_type == GGML_TYPE_F16)  ||
                (desc->src_type == GGML_TYPE_F16  && desc->dst_type == GGML_TYPE_F16)  ||
                (desc->src_type == GGML_TYPE_BF16 && desc->dst_type == GGML_TYPE_BF16) ||
                (desc->src_type == GGML_TYPE_BF16 && desc->dst_type == GGML_TYPE_F16);
            if (!valid_pair) {
                return static_cast<int>(cudaErrorNotSupported);
            }
            if (desc->row_indices != nullptr && desc->inplace != 0) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
        }
        return strassen_ggml::launch_rope(*desc, stream);
    });
}

STRASSEN_EXPORT int strassen_ggml_hc_pre_gated(
        const void * x, const void * gate, void * dst, int32_t dtype,
        int32_t n_embd, int32_t hc, int32_t n_tokens, float scale, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!x || !gate || !dst || n_embd <= 0 || hc <= 0 || n_tokens <= 0) return static_cast<int>(cudaErrorInvalidValue);
        if (!is_f32_bf16(dtype)) return static_cast<int>(cudaErrorNotSupported);
        const int dev = ggml_cuda_get_device();
        if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return static_cast<int>(cudaErrorInvalidDevice);
        const ggml_type t = static_cast<ggml_type>(dtype);
        ggml_tensor xt = make_dense_tensor(t, n_embd, hc, n_tokens, 1, x), gt = make_dense_tensor(t, n_embd, hc, n_tokens, 1, gate);
        ggml_tensor dt = make_dense_tensor(t, n_embd, n_tokens, 1, 1, dst);
        dt.src[0] = &xt; dt.src[1] = &gt; ggml_set_op_params_f32(&dt, 0, scale); ggml_set_op_params_i32(&dt, 1, 1);
        ggml_cuda_op_dsv4_hc_pre(borrow_ggml_cuda_ctx(dev, stream), &dt);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_hc_post_add(
        const void * block_out, const void * residual, const void * raw_inject, void * dst,
        int32_t dtype, int32_t n_embd, int32_t hc, int32_t n_tokens, float gate_scale_out, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!block_out || !residual || !raw_inject || !dst || n_embd <= 0 || hc <= 0 || n_tokens <= 0) return static_cast<int>(cudaErrorInvalidValue);
        if (!is_f32_bf16(dtype)) return static_cast<int>(cudaErrorNotSupported);
        const int dev = ggml_cuda_get_device();
        if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return static_cast<int>(cudaErrorInvalidDevice);
        const ggml_type t = static_cast<ggml_type>(dtype);
        ggml_tensor bt = make_dense_tensor(t, n_embd, n_tokens, 1, 1, block_out), rt = make_dense_tensor(t, n_embd, hc, n_tokens, 1, residual);
        ggml_tensor it = make_dense_tensor(t, hc, n_tokens, 1, 1, raw_inject), sig{}, sc{};
        sig.src[0] = &it; sc.src[0] = &sig; ggml_set_op_params_f32(&sc, 0, gate_scale_out);
        ggml_tensor dt = make_dense_tensor(t, n_embd, hc, n_tokens, 1, dst);
        dt.src[0] = &bt; dt.src[1] = &rt;
        ggml_cuda_op_dsv4_hc_post(borrow_ggml_cuda_ctx(dev, stream), &dt, nullptr, &sc);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_lightning_indexer(
        const float * q, const float * k_pooled, const int32_t * d_pos, float * scores_out,
        int32_t n_tokens, int32_t n_idx_heads, int32_t idx_dim, int32_t n_pools, int32_t kpool, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!q || !k_pooled || !d_pos || !scores_out || n_tokens <= 0 || n_idx_heads <= 0 || idx_dim <= 0 || n_pools <= 0 || kpool <= 0)
            return static_cast<int>(cudaErrorInvalidValue);
        const unsigned int blocks = grid_1d_256(static_cast<int64_t>(n_tokens) * n_pools);
        const bool ok_up = idx_dim == 128 && (n_idx_heads == 4 || n_idx_heads == 16 || n_idx_heads == 32 || n_idx_heads == 64)
            && n_pools <= strassen_ggml_li::kZeroMaskMaxPools && (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k_pooled)) & 15u) == 0u);
        if (ok_up) {
            const int dev = ggml_cuda_get_device();
            void * dw = nullptr, * dm = nullptr;
            if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES &&
                cudaGetSymbolAddress(&dw, strassen_ggml_li::g_weights_d128) == cudaSuccess &&
                cudaGetSymbolAddress(&dm, strassen_ggml_li::g_zero_mask_f16) == cudaSuccess) {
                ggml_tensor qt = make_dense_tensor(GGML_TYPE_F32, idx_dim, n_idx_heads, n_tokens, 1, q);
                ggml_tensor kt = make_dense_tensor(GGML_TYPE_F32, idx_dim, 1, n_pools, 1, k_pooled);
                ggml_tensor wt = make_dense_tensor(GGML_TYPE_F32, n_idx_heads, n_tokens, 1, 1, dw); wt.nb[1] = wt.nb[2] = wt.nb[3] = 0;
                ggml_tensor mt = make_dense_tensor(GGML_TYPE_F16, n_pools, n_tokens, 1, 1, dm); mt.nb[1] = mt.nb[2] = mt.nb[3] = 0;
                ggml_tensor dt = make_dense_tensor(GGML_TYPE_F32, n_pools, n_tokens, 1, 1, scores_out);
                dt.src[0] = &qt; dt.src[1] = &kt; dt.src[2] = &wt; dt.src[3] = &mt;
                if (ggml_cuda_lightning_indexer_supported(dev, &dt)) {
                    ggml_cuda_lightning_indexer(borrow_ggml_cuda_ctx(dev, stream), &dt);
                    const cudaError_t err = cudaGetLastError();
                    if (err != cudaSuccess) return static_cast<int>(err);
                    strassen_li_causal_mask_kernel<<<blocks, 256, 0, stream>>>(d_pos, scores_out, n_tokens, n_pools, kpool);
                    return static_cast<int>(cudaGetLastError());
                }
            }
        }
        strassen_li_fallback_kernel<<<blocks, 256, 0, stream>>>(q, k_pooled, d_pos, scores_out, n_tokens, n_idx_heads, idx_dim, n_pools, kpool);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_grouped_rms_norm_q8_1(
        const void * x, int32_t x_dtype, const void * weight, int32_t weight_dtype, float eps, int32_t add_one,
        int32_t n_tokens, int32_t hc, int32_t d, int32_t nblocks_padded, void * dst_q8_1_opt, void * dst_norm_opt,
        int32_t dst_norm_dtype, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        const int64_t ncols64 = static_cast<int64_t>(hc) * d;
        if (!x || (!dst_q8_1_opt && !dst_norm_opt) || n_tokens <= 0 || hc <= 0 || d <= 0 || ncols64 > INT_MAX)
            return static_cast<int>(cudaErrorInvalidValue);
        if (!is_f32_bf16(x_dtype) || (weight && !is_norm_w_dtype(weight_dtype)) || (dst_norm_opt && !is_f32_bf16(dst_norm_dtype)))
            return static_cast<int>(cudaErrorNotSupported);
        if (dst_q8_1_opt && (nblocks_padded <= 0 || static_cast<int64_t>(nblocks_padded) * QK8_1 < ncols64))
            return static_cast<int>(cudaErrorInvalidValue);
        const size_t smem = static_cast<size_t>(hc) * sizeof(float);
        if (smem > ggml_cuda_info().devices[ggml_cuda_get_device()].smpb) return static_cast<int>(cudaErrorNotSupported);
        strassen_ggml_grouped_rms_norm_q8_1_kernel<<<static_cast<unsigned int>(std::min(n_tokens, 65535)), 256, smem, stream>>>(
            x, x_dtype, weight, weight_dtype, eps, add_one, n_tokens, hc, d, nblocks_padded,
            static_cast<block_q8_1 *>(dst_q8_1_opt), dst_norm_opt, dst_norm_dtype);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_qsa_scatter_and_pool_norm(
        const float * k_raw, const int32_t * d_pos, const void * k_norm_w, int32_t k_norm_dtype,
        float eps, int32_t add_one, float * key_cache, float * new_pool_scratch,
        int32_t * new_pool_ids_out, int32_t * new_pool_pos4_out, int32_t m, int32_t idx_dim, int32_t kpool, int32_t kv_capacity, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!k_raw || !d_pos || !key_cache || !new_pool_scratch || !new_pool_ids_out || !new_pool_pos4_out || m <= 0 || idx_dim <= 0 || kpool <= 0 || kv_capacity <= 0)
            return static_cast<int>(cudaErrorInvalidValue);
        if (k_norm_w && !is_norm_w_dtype(k_norm_dtype)) return static_cast<int>(cudaErrorNotSupported);
        strassen_qsa_scatter_keys_kernel<<<grid_1d_256(static_cast<int64_t>(m) * idx_dim), 256, 0, stream>>>(k_raw, d_pos, key_cache, m, idx_dim, kv_capacity);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        strassen_qsa_pool_norm_kernel<<<static_cast<unsigned int>(std::min(m, 65535)), 256, 0, stream>>>(
            d_pos, k_norm_w, k_norm_dtype, eps, add_one, key_cache, new_pool_scratch, new_pool_ids_out, new_pool_pos4_out, m, idx_dim, kpool, kv_capacity);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_qsa_scatter_pooled(
        const float * new_pool_scratch, const int32_t * new_pool_ids, float * pooled_keys,
        int32_t m, int32_t idx_dim, int32_t max_pools, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!new_pool_scratch || !new_pool_ids || !pooled_keys || m <= 0 || idx_dim <= 0 || max_pools <= 0)
            return static_cast<int>(cudaErrorInvalidValue);
        strassen_qsa_scatter_pooled_kernel<<<grid_1d_256(static_cast<int64_t>(m) * idx_dim), 256, 0, stream>>>(
            new_pool_scratch, new_pool_ids, pooled_keys, m, idx_dim, max_pools);
        return static_cast<int>(cudaGetLastError());
    });
}

STRASSEN_EXPORT int strassen_ggml_qsa_build_mask_from_topk(
        const int32_t * top_k_ids, const float * scores, const int32_t * d_pos, void * mask_out, int32_t mask_dtype,
        int32_t m, int32_t n_pools, int32_t n_top_pool, int32_t top_k_stride, int32_t kpool, int32_t kv_len, cudaStream_t stream) {
    return guard_ffi([&]() -> int {
        if (!top_k_ids || !scores || !d_pos || !mask_out || m <= 0 || n_pools <= 0 || n_top_pool <= 0 || top_k_stride <= 0 || kpool <= 0 || kv_len <= 0)
            return static_cast<int>(cudaErrorInvalidValue);
        if (!is_norm_w_dtype(mask_dtype)) return static_cast<int>(cudaErrorNotSupported);
        strassen_qsa_build_mask_from_topk_kernel<<<static_cast<unsigned int>(std::min(m, 65535)), 256, 0, stream>>>(
            top_k_ids, scores, d_pos, mask_out, mask_dtype, m, n_pools, n_top_pool, top_k_stride, kpool, kv_len);
        return static_cast<int>(cudaGetLastError());
    });
}
