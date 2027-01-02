// SPDX-License-Identifier: Apache-2.0
// Thin C-ABI shim exporting pure-CUDA upstream `Comfy-Org/comfy-kitchen` (v0.2.44,
// commit ab8e3cb3656344814806ef58622389ffbe0dbedf) host launchers with zero Python,
// zero PyTorch, zero nanobind, and zero raw cudaMalloc (100% CUDA Graph safe).
//
// Compiled optionally by `crates/strassen/scripts/build_sidecar.sh` and
// `crates/strassen/scripts/build_sidecar.ps1` when `COMFY_KITCHEN_DIR` /
// `--comfy-kitchen-dir` is supplied.

#include <cuda_runtime.h>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D
#include "group_norm_config.h"
#endif

#include "export.h"
#include "kernel_table.hpp"

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_NA3D
extern "C" void launch_na3d_kernel(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int t_size,
    int h_size,
    int w_size,
    int num_heads,
    int head_dim,
    int kt,
    int kh,
    int kw,
    int causal_t,
    int causal_h,
    int causal_w,
    float scale,
    int dtype_code,
    cudaStream_t stream);

extern "C" void launch_window_attention_kernel(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int tq,
    int tk,
    int h_size,
    int w_size,
    int num_heads,
    int kv_heads,
    int head_dim,
    const int* kh,
    const int* kw,
    int n_windows,
    int temporal_window,
    int clamp,
    float scale,
    int dtype_code,
    cudaStream_t stream);
#endif

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL
extern "C" int sol_attn_plan(
    int batch,
    int seq_len,
    int key_len,
    int num_heads,
    int n_tok,
    int64_t* out,
    int cap);

extern "C" void launch_sol_attn(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    void* workspace,
    int batch,
    int seq_len,
    int key_len,
    int num_heads,
    int head_dim,
    int elem,
    float tau,
    float scale,
    const void* key_bias,
    const void* blen,
    int tail,
    int route,
    int sink_start,
    int sink_end,
    int sink_q_start,
    int sink_q_end,
    int q_offset,
    int64_t qs_b,
    int64_t qs_t,
    int64_t qs_h,
    int64_t ks_b,
    int64_t ks_t,
    int64_t ks_h,
    int64_t vs_b,
    int64_t vs_t,
    int64_t vs_h,
    int n_tok,
    cudaStream_t stream,
    const void* order,
    int topk_count);

extern "C" void launch_quant_qk_per_thread_int8(
    const void* q,
    void* q_int8,
    void* q_scale,
    const void* k,
    void* k_int8,
    void* k_scale,
    int B,
    int H_q,
    int Lq,
    int H_kv,
    int Lk,
    int C,
    int BLKQ,
    int WARPQ,
    int BLKK,
    int WARPK,
    int64_t q_stride_b,
    int64_t q_stride_h,
    int64_t q_stride_n,
    int64_t k_stride_b,
    int64_t k_stride_h,
    int64_t k_stride_n,
    int input_dtype_code,
    void* anchor_indices,
    cudaStream_t stream);

extern "C" void launch_quant_v_int8_kernel(
    const void* v,
    void* out,
    void* scale,
    int B,
    int H,
    int N,
    int D,
    int padded_N,
    int64_t sb,
    int64_t sh,
    int64_t sn,
    int input_dtype_code,
    cudaStream_t stream);

extern "C" void launch_sage_prepare_key_mask(
    const void* mask,
    float* packed,
    int batch,
    int heads,
    int length,
    int64_t stride_b,
    int64_t stride_h,
    int64_t stride_k,
    int dtype_code,
    cudaStream_t stream);

extern "C" bool launch_sage_attn_kernel(
    const void* q,
    const void* k,
    const void* v,
    void* o,
    const void* q_scale,
    const void* k_scale,
    const void* v_scale,
    const void* mask,
    int64_t mask_stride_b,
    int64_t mask_stride_h,
    int64_t mask_stride_q,
    int64_t mask_stride_k,
    int mask_dtype_code,
    int cta_k,
    int batch_size,
    int qo_len,
    int kv_len,
    int num_qo_heads,
    int num_kv_heads,
    int head_dim,
    int64_t stride_bz_q,
    int stride_seq_q,
    int64_t stride_h_q,
    int64_t stride_bz_k,
    int stride_seq_k,
    int64_t stride_h_k,
    int64_t stride_bz_v,
    int64_t stride_h_v,
    int stride_d_v,
    int64_t stride_bz_o,
    int stride_seq_o,
    int64_t stride_h_o,
    float sm_scale,
    int output_dtype_code,
    cudaStream_t stream,
    const float* mask_tile_bias,
    float* expanded_output);

// Strassen targets SM80+; keep SM75 Turing split/dense helpers stubbed out so
// unmodified `sage_attn_launcher.cu` links cleanly with zero cudaMallocAsync paths.
extern "C" bool launch_turing_cross_int8(
    int8_t*,
    int8_t*,
    int8_t*,
    void*,
    float*,
    float*,
    const float*,
    int,
    int,
    int,
    int,
    int,
    int,
    float,
    const float*,
    const float*,
    int64_t,
    int64_t,
    cudaStream_t) {
    return false;
}

extern "C" bool launch_turing_dense_int8(
    const int8_t*,
    const int8_t*,
    const int8_t*,
    void*,
    const float*,
    const float*,
    const float*,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    float,
    const float*,
    int64_t,
    int64_t,
    cudaStream_t) {
    return false;
}

extern "C" bool launch_turing_short_int8(
    const int8_t*,
    const int8_t*,
    const int8_t*,
    void*,
    const float*,
    const float*,
    const float*,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int64_t,
    int,
    int64_t,
    int64_t,
    int,
    int64_t,
    int64_t,
    int64_t,
    int,
    int64_t,
    int,
    int64_t,
    float,
    int,
    cudaStream_t) {
    return false;
}
#endif

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_ADALN
extern "C" void launch_adaln_kernel(
    const void* x,
    const void* scale,
    const void* shift,
    void* out,
    int64_t N,
    int64_t D,
    int64_t scale_group,
    int64_t shift_group,
    float eps,
    int dtype_code,
    bool subtract_mean,
    cudaStream_t stream);
#endif

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_NVFP4
extern "C" void launch_quantize_nvfp4_kernel(
    const void* input,
    const void* global_scale,
    void* output,
    void* scales,
    int64_t rows,
    int64_t columns,
    int64_t original_rows,
    int64_t original_columns,
    float epsilon,
    int dtype,
    bool hi_first,
    cudaStream_t stream);
#endif

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D
extern "C" void launch_group_norm_stats3d(
    const void* x,
    void* workspace,
    void* stats,
    int B,
    int C,
    int T,
    int H,
    int W,
    int G,
    float eps,
    int64_t row_stride,
    int dtype_code,
    cudaStream_t stream);

extern "C" void launch_group_norm_silu_pad3d(
    const void* x,
    const void* gamma,
    const void* beta,
    void* out,
    void* workspace,
    const void* stats_in,
    int B,
    int C,
    int T,
    int H,
    int W,
    int G,
    float eps,
    int left,
    int right,
    int top,
    int bottom,
    int front,
    bool silu,
    bool zero_pad,
    int64_t row_stride,
    int dtype_code,
    cudaStream_t stream);
#endif

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_INT8
extern "C" bool launch_cutlass_int8_dequant_strided(
    const void* A,
    const void* B,
    const void* xs,
    const void* ws,
    const void* bias,
    void* D,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t output_stride,
    int out_dtype_code,
    cudaStream_t stream);

extern "C" bool launch_cutlass_int8_dequant_config(
    const void* A,
    const void* B,
    const void* xs,
    const void* ws,
    void* D,
    int64_t M,
    int64_t N,
    int64_t K,
    int out_dtype_code,
    int config,
    cudaStream_t stream);

// Strassen targets SM80+; stub out the SM75 Turing helper referenced by unmodified
// `ops/cutlass_gemm_int8.cu` so it links cleanly without compiling `ops/turing_int8.cu`.
extern "C" bool launch_cutlass_turing_int8_dequant_strided(
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    void*,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    int,
    bool,
    cudaStream_t) {
    return false;
}
#endif

namespace {

constexpr int kNa3dMaxWindows = 8;

inline bool na3d_head_dim_ok(int head_dim) {
    return strassen::kernels::neighborhood_attention_3d_supports_head_dim(head_dim);
}

inline size_t align_up_128(size_t n) {
    return (n + 127u) & ~static_cast<size_t>(127u);
}

inline int ceil_div_i32(int a, int b) {
    return (a + b - 1) / b;
}

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL
struct SageWorkspacePlan {
    int cta_k;
    int warp_q;
    int padded_k;
    size_t required_smem_bytes;
    size_t q_i8_off;
    size_t k_i8_off;
    size_t v_i8_off;
    size_t q_scale_off;
    size_t k_scale_off;
    size_t v_scale_off;
    size_t anchor_off;
    /// A bias for each key and head as the kernel reads it, and one for each 128 of them where it's the same for all.
    size_t bias_off;
    int64_t bias_width;
    size_t total_bytes;
};

/// Up to this many keys the kernel takes the bias as it is.
constexpr int kSageUnpackedBiasKeys = 1024;

inline size_t sage_required_dynamic_smem_bytes(int head_dim, int cta_k) {
    // Matches `comfy_kitchen/.../sage_attn_launcher.cu::launch_impl` (`CTA_Q = 128`).
    const size_t qkv_bytes =
        static_cast<size_t>(128 + 2 * cta_k) * static_cast<size_t>(head_dim);
    const size_t out_bytes =
        static_cast<size_t>(128) * static_cast<size_t>(head_dim) * sizeof(uint16_t);
    return qkv_bytes > out_bytes ? qkv_bytes : out_bytes;
}

inline size_t current_device_max_optin_smem_bytes() {
    static int cached[64] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return 0;
    }
    const bool cacheable = (device >= 0 && device < 64);
    if (cacheable && cached[device] > 0) {
        return static_cast<size_t>(cached[device]);
    }
    int max_optin = 0;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) !=
            cudaSuccess ||
        max_optin <= 0) {
        if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlock, device) !=
                cudaSuccess ||
            max_optin <= 0) {
            return 0;
        }
    }
    if (cacheable) {
        cached[device] = max_optin;
    }
    return static_cast<size_t>(max_optin);
}

inline int select_sage_cta_k(int head_dim, int seq_k) {
    // Matches `comfy_kitchen/sage_attention.py::_select_cta_k` for unmasked D=64/128/256.
    // A 128-key tile at D=256 requires 96 KiB of dynamic shared memory for Q, K, and V.
    if (head_dim >= 128 && seq_k > 1024) {
        if (head_dim == 256 && current_device_max_optin_smem_bytes() < 96u * 1024u) {
            return 64;
        }
        return 128;
    }
    return 64;
}

inline bool compute_sage_workspace_plan(
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    bool key_bias,
    SageWorkspacePlan* plan) {
    if (plan == nullptr || batch <= 0 || heads <= 0 || kv_heads <= 0 ||
        (heads % kv_heads) != 0 || seq_q <= 0 || seq_k <= 0 ||
        !strassen::kernels::ck_attention_int8_mma_supports_head_dim(head_dim)) {
        return false;
    }
    const int cta_k = select_sage_cta_k(head_dim, seq_k);
    const int warp_q = (head_dim == 256) ? 16 : 32;
    const size_t q_scales_per_block = (head_dim == 256) ? 64u : 32u;
    const int padded_k = ceil_div_i32(seq_k, cta_k) * cta_k;
    const size_t q_blocks = static_cast<size_t>(ceil_div_i32(seq_q, 128));
    const size_t k_blocks = static_cast<size_t>(padded_k / cta_k);
    const size_t bh_q = static_cast<size_t>(batch) * static_cast<size_t>(heads);
    const size_t bh_kv = static_cast<size_t>(batch) * static_cast<size_t>(kv_heads);

    size_t off = 0;
    auto take = [&](size_t bytes) -> size_t {
        const size_t start = off;
        off = align_up_128(off + bytes);
        return start;
    };

    plan->cta_k = cta_k;
    plan->warp_q = warp_q;
    plan->padded_k = padded_k;
    plan->required_smem_bytes = sage_required_dynamic_smem_bytes(head_dim, cta_k);
    plan->q_i8_off = take(bh_q * static_cast<size_t>(seq_q) * static_cast<size_t>(head_dim));
    plan->k_i8_off = take(bh_kv * static_cast<size_t>(seq_k) * static_cast<size_t>(head_dim));
    plan->v_i8_off = take(bh_kv * static_cast<size_t>(head_dim) * static_cast<size_t>(padded_k));
    // WARPQ = 16 for D=256 (8 warp-groups x 8 = 64 scales/CTA); WARPQ = 32 for D=64/128 (32 scales/CTA).
    plan->q_scale_off = take(bh_q * q_blocks * q_scales_per_block * sizeof(float));
    plan->k_scale_off = take(bh_kv * k_blocks * 4u * sizeof(float));
    plan->v_scale_off = take(bh_kv * static_cast<size_t>(head_dim) * sizeof(float));
    plan->anchor_off = take(bh_kv * sizeof(int32_t));
    const int64_t bias_tiles = ceil_div_i32(seq_k, 128);
    plan->bias_width = key_bias && seq_k > kSageUnpackedBiasKeys ? (bias_tiles * 129 + 3) / 4 * 4 : 0;
    plan->bias_off = take(bh_q * static_cast<size_t>(plan->bias_width) * sizeof(float));
    plan->total_bytes = off;
    return true;
}

inline bool is_16b_aligned_ptr(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline bool is_8b_aligned_ptr(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}
#endif

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_ADALN
inline int run_ck_adaln_bf16(
    const void* x,
    const void* scale,
    const void* shift,
    void* out,
    int64_t n_rows,
    int64_t dim,
    int64_t scale_group,
    int64_t shift_group,
    float eps,
    bool subtract_mean,
    cudaStream_t stream) {
    if (n_rows == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || scale == nullptr || shift == nullptr || out == nullptr ||
        n_rows < 0 || dim <= 0 || scale_group <= 0 || shift_group <= 0 ||
        n_rows > INT_MAX || dim > INT_MAX ||
        scale_group > INT_MAX || shift_group > INT_MAX) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    try {
        launch_adaln_kernel(
            x, scale, shift, out,
            n_rows, dim, scale_group, shift_group,
            eps, /*dtype_code=BF16*/ 2, subtract_mean, stream);
        return static_cast<int>(cudaGetLastError());
    } catch (const std::overflow_error&) {
        (void)cudaGetLastError();
        return static_cast<int>(cudaErrorNotSupported);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}
#endif

}  // namespace

extern "C" {

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_NA3D

// Fused 3D neighborhood attention (NATTEN na3d semantics, dilation 1) over contiguous
// `(B, T, H, W, NH, HD)` FP16 (`dtype_code = 1`) or BF16 (`dtype_code = 2`) tensors.
STRASSEN_EXPORT int neighborhood_attention_3d(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int t_size,
    int h_size,
    int w_size,
    int num_heads,
    int head_dim,
    int kt,
    int kh,
    int kw,
    int causal_t,
    int causal_h,
    int causal_w,
    float scale,
    int dtype_code,
    cudaStream_t stream) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
        batch <= 0 || t_size <= 0 || h_size <= 0 || w_size <= 0 ||
        num_heads <= 0 || !na3d_head_dim_ok(head_dim) ||
        kt <= 0 || kh <= 0 || kw <= 0 ||
        (dtype_code != 1 && dtype_code != 2)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    try {
        launch_na3d_kernel(
            q, k, v, out,
            batch, t_size, h_size, w_size, num_heads, head_dim,
            kt, kh, kw, causal_t, causal_h, causal_w,
            scale, dtype_code, stream);
        return static_cast<int>(cudaGetLastError());
    } catch (const std::overflow_error&) {
        (void)cudaGetLastError();
        return static_cast<int>(cudaErrorNotSupported);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

// Fused windowed / local grouped-query attention over stacked key planes
// (`q`/`out`: contiguous `(B, Tq, H, W, NH, HD)`, `k`/`v`: contiguous `(B, Tk, H, W, KVH, HD)`),
// supporting both shifted-inward (`clamp = 1`, WanVSR) and half-open truncated (`clamp = 0`,
// FlashVSR GQA) windows for FP16 (`dtype_code = 1`) and BF16 (`dtype_code = 2`).
STRASSEN_EXPORT int window_attention_3d(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int batch,
    int tq,
    int tk,
    int h_size,
    int w_size,
    int num_heads,
    int kv_heads,
    int head_dim,
    const int* kh,
    const int* kw,
    int n_windows,
    int temporal_window,
    int clamp,
    float scale,
    int dtype_code,
    cudaStream_t stream) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
        kh == nullptr || kw == nullptr ||
        batch <= 0 || tq <= 0 || tk < tq || h_size <= 0 || w_size <= 0 ||
        num_heads <= 0 || kv_heads <= 0 || (num_heads % kv_heads) != 0 ||
        !na3d_head_dim_ok(head_dim) ||
        n_windows <= 0 || n_windows > kNa3dMaxWindows ||
        (n_windows != 1 && n_windows != tk) ||
        temporal_window <= 0 ||
        (dtype_code != 1 && dtype_code != 2)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    for (int i = 0; i < n_windows; ++i) {
        if (kh[i] <= 0 || kw[i] <= 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    try {
        launch_window_attention_kernel(
            q, k, v, out,
            batch, tq, tk, h_size, w_size, num_heads, kv_heads, head_dim,
            kh, kw, n_windows, temporal_window, clamp,
            scale, dtype_code, stream);
        return static_cast<int>(cudaGetLastError());
    } catch (const std::overflow_error&) {
        (void)cudaGetLastError();
        return static_cast<int>(cudaErrorNotSupported);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

#endif  // STRASSEN_HAVE_COMFY_KITCHEN_NA3D

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL

namespace {

// What Sol-Attn needs when the query heads of one key head run at a time, each with its own bias: it takes one bias for a whole
// batch entry, so each query head is an entry of its own, and it writes those one after the other instead of side by side.
struct SolKeyHeadPlan {
    int group;
    size_t bias_off, out_off, total;
};

bool sol_key_head_plan(int heads, int kv_heads, int seq_q, int seq_k, int head_dim, int extra_tokens, SolKeyHeadPlan* plan) {
    plan->group = heads / kv_heads;
    int64_t vals[64];
    const int count = sol_attn_plan(plan->group, seq_q, seq_k, 1, extra_tokens, vals, 64);
    if (count <= 0 || count > 64 || vals[count - 1] < 0) {
        return false;
    }
    const size_t group = static_cast<size_t>(plan->group);
    plan->bias_off = align_up_128(static_cast<size_t>(vals[count - 1]));
    plan->out_off = plan->bias_off + align_up_128(group * seq_k * sizeof(float));
    plan->total = plan->out_off + align_up_128(group * seq_q * head_dim * sizeof(uint16_t));
    return true;
}

// Biases in natural units, a head's `stride` after the last one's -> `[heads, keys]` in the log2 units of Sol-Attn.
__global__ void sol_key_bias_kernel(const float* __restrict__ bias, int64_t stride, float* __restrict__ packed, int keys, int64_t total) {
    const int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < total) {
        packed[at] = bias[at / keys * stride + at % keys] * 1.4426950408889634f;
    }
}

// `[heads, rows, head_dim]` as Sol-Attn writes it -> those heads' places in `[rows, all heads, head_dim]`, 16 bytes at a time.
__global__ void sol_heads_into_rows_kernel(const uint4* __restrict__ made, uint4* __restrict__ out, int rows, int width, int64_t row_stride, int64_t total) {
    const int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < total) {
        const int64_t line = at / width;
        out[line % rows * row_stride + line / rows * width + at % width] = made[at];
    }
}

constexpr int kSolCopyThreads = 256;

inline unsigned int sol_copy_blocks(int64_t total) {
    return static_cast<unsigned int>((total + kSolCopyThreads - 1) / kSolCopyThreads);
}

}  // namespace

// Deterministic workspace size for `comfy-kitchen v0.2.44` Sol-Attn (`HEAD_DIM == 128`).
STRASSEN_EXPORT int ck_block_sparse_attention_workspace_bytes(
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int extra_tokens,
    int key_bias,
    size_t* out_bytes) {
    if (out_bytes == nullptr || batch <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || seq_q <= 0 || seq_k <= 0 ||
        head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!strassen::kernels::ck_block_sparse_attention_int8_mma_supports_head_dim(head_dim)) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (static_cast<int64_t>(batch) * heads > 65535 ||
        ceil_div_i32(seq_q > seq_k ? seq_q : seq_k, 64) > 65535) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    try {
        if (kv_heads != heads || key_bias != 0) {
            SolKeyHeadPlan plan{};
            if (!sol_key_head_plan(heads, kv_heads, seq_q, seq_k, head_dim, extra_tokens, &plan)) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            *out_bytes = plan.total;
            return static_cast<int>(cudaSuccess);
        }
        int64_t plan_vals[64];
        const int count = sol_attn_plan(batch, seq_q, seq_k, heads, extra_tokens, plan_vals, 64);
        if (count <= 0 || count > 64 || plan_vals[count - 1] < 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        *out_bytes = align_up_128(static_cast<size_t>(plan_vals[count - 1]));
        return static_cast<int>(cudaSuccess);
    } catch (...) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
}

// Execute `comfy-kitchen v0.2.44` Sol-Attn INT8 block-sparse attention (`HEAD_DIM == 128`, BF16,
// tau-threshold routing, `topk_count = -1`, zero cudaMallocAsync, 100% CUDA Graph safe).
//
// Protected-prefix handling:
// - Full fused dense prefix (`q_start_row == 0, sink_q_tokens > 0, sink_k_tokens > 0`):
//   query blocks `[0, ceil(sink_q_tokens / 64))` attend densely to ALL key blocks inside the
//   single `launch_sol_attn` pass (`sink_q_start = 0, sink_q_end = ceil(sink_q_tokens / 64)`),
//   eliminating any separate BF16 cuDNN SDPA prefix launch.
// - Partial skip (`0 < q_start_row < sink_q_tokens`): remaining prefix query blocks
//   `[0, ceil((sink_q_tokens - q_start_row) / 64))` relative to `q_start_row` also attend densely.
// - Split prefix (`q_start_row > 0, sink_q_tokens == 0`): skips `[0, q_start_row)` queries while
//   keeping key blocks `[0, ceil(sink_k_tokens / 64))` always exact.
//
// `extra_tokens` (a multiple of 64 up to 256): up to so many single keys outside the chosen blocks are exact as well. Two neighbouring
// query blocks share them: those that score highest for the mean of both, outside the blocks that either of them chose.
//
// With fewer key heads or a bias, the query heads of each key head run together, over keys that lie there once. `key_bias`, if
// there is one, is added to the scores: FP32 `[batch, heads, seq_k]` by its two strides. Sol-Attn heeds it for exact keys only, so
// every key with a bias has to be among the `sink_k_tokens`.
//
// With `exact_at_end` the `sink_q_tokens` queries and `sink_k_tokens` keys are the last ones instead of the first, and the rows
// before them, queries and keys, end together.
STRASSEN_EXPORT int ck_block_sparse_attention_int8_mma(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int q_start_row,
    int sink_q_tokens,
    int sink_k_tokens,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    float tau,
    int extra_tokens,
    int exact_at_end,
    const float* key_bias,
    int64_t bias_batch_stride,
    int64_t bias_head_stride,
    cudaStream_t stream) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr ||
        batch <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!strassen::kernels::ck_block_sparse_attention_int8_mma_supports_head_dim(head_dim)) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int eff_q_start = (q_start_row > 0) ? ((q_start_row < seq_q) ? q_start_row : seq_q) : 0;
    if (eff_q_start >= seq_q) {
        return static_cast<int>(cudaSuccess);
    }
    const int eff_seq_q = seq_q - eff_q_start;
    // When `seq_q < seq_k` (e.g., cached KV prefix `[K_prefix, K_live]` attended by `Q_live`),
    // query row `0` corresponds to global key position `kv_prefix_len = seq_k - seq_q`.
    const int kv_prefix_len = (seq_k > seq_q) ? (seq_k - seq_q) : 0;
    const int q_key_offset = exact_at_end ? kv_prefix_len - (sink_k_tokens - sink_q_tokens) : kv_prefix_len + eff_q_start;
    if (exact_at_end && (eff_q_start > 0 || q_key_offset < 0 || sink_q_tokens < 0 || sink_q_tokens > seq_q || sink_k_tokens < 0 || sink_k_tokens > seq_k)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    // `sol_exact_kernel` writes contiguous `[B, T, H, D]` output and `q_offset` must leave
    // queries within `[0, seq_k]` (for `eff_q_start > 0`, contiguous offset output requires `batch == 1`).
    const bool by_key_heads = kv_heads != heads || key_bias != nullptr;
    if ((eff_q_start > 0 && (batch != 1 || by_key_heads)) ||
        q_key_offset + eff_seq_q > seq_k ||
        (by_key_heads ? (o_seq_stride & 7) != 0 : o_seq_stride != static_cast<int64_t>(heads) * head_dim) ||
        static_cast<int64_t>(batch) * heads > 65535 ||
        ceil_div_i32(seq_k, 64) > 65535) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if ((q_seq_stride & 7) != 0 || (k_seq_stride & 7) != 0 || (v_seq_stride & 7) != 0) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const auto* q_ptr =
        static_cast<const uint16_t*>(q) + static_cast<int64_t>(eff_q_start) * q_seq_stride;
    auto* out_ptr =
        static_cast<uint16_t*>(out) + static_cast<int64_t>(eff_q_start) * o_seq_stride;
    if (!is_16b_aligned_ptr(q_ptr) || !is_16b_aligned_ptr(k) ||
        !is_16b_aligned_ptr(v) || !is_16b_aligned_ptr(out_ptr) ||
        !is_16b_aligned_ptr(workspace)) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    try {
        const int num_k_blk = ceil_div_i32(seq_k, 64);
        const int num_q_blk = ceil_div_i32(eff_seq_q, 64);
        const int raw_sink_k = (sink_k_tokens > 0) ? ceil_div_i32(sink_k_tokens, 64) : 0;
        const int sink_end = (raw_sink_k < num_k_blk) ? raw_sink_k : num_k_blk;
        const int rem_sink_q = (sink_q_tokens > eff_q_start) ? (sink_q_tokens - eff_q_start) : 0;
        const int raw_sink_q = (rem_sink_q > 0) ? ceil_div_i32(rem_sink_q, 64) : 0;
        const int sink_q_end = (raw_sink_q < num_q_blk) ? raw_sink_q : num_q_blk;
        const int k_from = exact_at_end ? (seq_k - sink_k_tokens) / 64 : 0;
        const int k_to = exact_at_end ? num_k_blk : sink_end;
        const int q_from = exact_at_end ? (seq_q - sink_q_tokens) / 64 : 0;
        const int q_to = exact_at_end ? num_q_blk : sink_q_end;

        const int64_t qs_b = static_cast<int64_t>(eff_seq_q) * q_seq_stride;
        const int64_t ks_b = static_cast<int64_t>(seq_k) * k_seq_stride;
        const int64_t vs_b = static_cast<int64_t>(seq_k) * v_seq_stride;

        const auto launch = [&](const void* q_at, const void* k_at, const void* v_at, void* out_at, const float* bias,
                                int entries, int entry_heads, int64_t qs_entry, int64_t ks_entry, int64_t vs_entry) {
            launch_sol_attn(
                q_at, k_at, v_at, out_at, workspace,
                entries, eff_seq_q, seq_k, entry_heads, head_dim, /*elem=SOL_BF16*/ 0,
                tau, scale, bias,
                /*blen=*/nullptr, /*tail=*/1, /*route=*/1,
                k_from, k_to, q_from, q_to, /*q_offset=*/q_key_offset,
                qs_entry, q_seq_stride, head_dim,
                ks_entry, k_seq_stride, head_dim,
                vs_entry, v_seq_stride, head_dim,
                extra_tokens, stream,
                /*order=*/nullptr, /*topk_count=*/-1);
        };
        if (!by_key_heads) {
            int64_t plan_vals[64];
            const int count = sol_attn_plan(batch, eff_seq_q, seq_k, heads, extra_tokens, plan_vals, 64);
            if (count <= 0 || count > 64 || plan_vals[count - 1] < 0 ||
                workspace_bytes < static_cast<size_t>(plan_vals[count - 1])) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            launch(q_ptr, k, v, out_ptr, nullptr, batch, heads, qs_b, ks_b, vs_b);
            return static_cast<int>(cudaGetLastError());
        }

        SolKeyHeadPlan plan{};
        if (!sol_key_head_plan(heads, kv_heads, seq_q, seq_k, head_dim, extra_tokens, &plan) || workspace_bytes < plan.total) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        auto* ws = static_cast<uint8_t*>(workspace);
        auto* packed = reinterpret_cast<float*>(ws + plan.bias_off);
        auto* made = reinterpret_cast<uint4*>(ws + plan.out_off);
        const int width = head_dim / 8;
        const int64_t biases = static_cast<int64_t>(plan.group) * seq_k;
        const int64_t quads = static_cast<int64_t>(plan.group) * seq_q * width;
        const auto* k_ptr = static_cast<const uint16_t*>(k);
        const auto* v_ptr = static_cast<const uint16_t*>(v);
        for (int b = 0; b < batch; ++b) {
            for (int kv = 0; kv < kv_heads; ++kv) {
                const int64_t first = static_cast<int64_t>(kv) * plan.group;
                if (key_bias != nullptr) {
                    sol_key_bias_kernel<<<sol_copy_blocks(biases), kSolCopyThreads, 0, stream>>>(
                        key_bias + b * bias_batch_stride + first * bias_head_stride, bias_head_stride, packed, seq_k, biases);
                }
                launch(q_ptr + b * qs_b + first * head_dim, k_ptr + b * ks_b + static_cast<int64_t>(kv) * head_dim,
                       v_ptr + b * vs_b + static_cast<int64_t>(kv) * head_dim, made, key_bias != nullptr ? packed : nullptr,
                       plan.group, 1, head_dim, 0, 0);
                sol_heads_into_rows_kernel<<<sol_copy_blocks(quads), kSolCopyThreads, 0, stream>>>(
                    made, reinterpret_cast<uint4*>(out_ptr + (b * static_cast<int64_t>(seq_q)) * o_seq_stride + first * head_dim),
                    seq_q, width, o_seq_stride / 8, quads);
            }
        }
        return static_cast<int>(cudaGetLastError());
    } catch (const std::overflow_error&) {
        (void)cudaGetLastError();
        return static_cast<int>(cudaErrorNotSupported);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

// Deterministic workspace size for `comfy-kitchen v0.2.44` SageAttention INT8 dense kernel.
STRASSEN_EXPORT int ck_attention_int8_workspace_bytes(
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int key_bias,
    size_t* out_bytes) {
    if (out_bytes == nullptr || batch <= 0 || heads <= 0 || kv_heads <= 0 ||
        (heads % kv_heads) != 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    SageWorkspacePlan plan{};
    if (!compute_sage_workspace_plan(batch, heads, kv_heads, seq_q, seq_k, head_dim, key_bias != 0, &plan)) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (current_device_max_optin_smem_bytes() < plan.required_smem_bytes) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    *out_bytes = plan.total_bytes;
    return static_cast<int>(cudaSuccess);
}

// Execute `comfy-kitchen v0.2.44` SageAttention dense INT8 QK + INT8 PV (`qk_int_sv_i8_cuda.cuh` +
// `quant_qk_int8.cu` + `quant_v_int8.cu`) over BSHD BF16 Q/K/V/O using caller workspace only.
// `key_bias`, if there is one, is added to the scores: FP32 `[batch, heads, seq_k]` by its two strides.
STRASSEN_EXPORT int ck_attention_int8_mma(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    int q_start_row,
    int64_t q_seq_stride,
    int64_t k_seq_stride,
    int64_t v_seq_stride,
    int64_t o_seq_stride,
    float scale,
    const float* key_bias,
    int64_t bias_batch_stride,
    int64_t bias_head_stride,
    cudaStream_t stream) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr ||
        batch <= 0 || heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0 ||
        seq_q <= 0 || seq_k <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int eff_q_start = (q_start_row > 0) ? ((q_start_row < seq_q) ? q_start_row : seq_q) : 0;
    if (eff_q_start >= seq_q) {
        return static_cast<int>(cudaSuccess);
    }
    if (eff_q_start > 0 && batch != 1) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int eff_seq_q = seq_q - eff_q_start;

    SageWorkspacePlan plan{};
    if (!compute_sage_workspace_plan(batch, heads, kv_heads, eff_seq_q, seq_k, head_dim, key_bias != nullptr, &plan)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (current_device_max_optin_smem_bytes() < plan.required_smem_bytes) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if (workspace_bytes < plan.total_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (o_seq_stride <= 0 || o_seq_stride > INT_MAX ||
        static_cast<int64_t>(eff_seq_q) * head_dim > INT_MAX ||
        static_cast<int64_t>(seq_k) * head_dim > INT_MAX ||
        static_cast<int64_t>(head_dim) * plan.padded_k > INT_MAX ||
        static_cast<int64_t>(eff_seq_q) * o_seq_stride > INT_MAX) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    if ((q_seq_stride & 3) != 0 || (k_seq_stride & 3) != 0 ||
        (v_seq_stride & 7) != 0 || (o_seq_stride & 7) != 0) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    const auto* q_ptr =
        static_cast<const uint16_t*>(q) + static_cast<int64_t>(eff_q_start) * q_seq_stride;
    auto* out_ptr =
        static_cast<uint16_t*>(out) + static_cast<int64_t>(eff_q_start) * o_seq_stride;
    if (!is_8b_aligned_ptr(q_ptr) || !is_8b_aligned_ptr(k) ||
        !is_16b_aligned_ptr(v) || !is_16b_aligned_ptr(out_ptr) ||
        !is_16b_aligned_ptr(workspace)) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    auto* ws = static_cast<uint8_t*>(workspace);
    void* q_i8 = ws + plan.q_i8_off;
    void* k_i8 = ws + plan.k_i8_off;
    void* v_i8 = ws + plan.v_i8_off;
    void* q_scale = ws + plan.q_scale_off;
    void* k_scale = ws + plan.k_scale_off;
    void* v_scale = ws + plan.v_scale_off;
    void* anchor_indices = ws + plan.anchor_off;

    const int64_t q_stride_b = static_cast<int64_t>(eff_seq_q) * q_seq_stride;
    const int64_t k_stride_b = static_cast<int64_t>(seq_k) * k_seq_stride;
    const int64_t v_stride_b = static_cast<int64_t>(seq_k) * v_seq_stride;
    const int64_t o_stride_b = static_cast<int64_t>(eff_seq_q) * o_seq_stride;

    try {
        // 1. Per-thread ConvRot INT8 Q/K quantization with automatic K anchor centering.
        launch_quant_qk_per_thread_int8(
            q_ptr, q_i8, q_scale,
            k, k_i8, k_scale,
            batch, heads, eff_seq_q, kv_heads, seq_k, head_dim,
            /*BLKQ=*/128, /*WARPQ=*/plan.warp_q, /*BLKK=*/plan.cta_k, /*WARPK=*/plan.cta_k,
            q_stride_b, head_dim, q_seq_stride,
            k_stride_b, head_dim, k_seq_stride,
            /*input_dtype_code=BF16*/ 2, anchor_indices, stream);

        // 2. Per-channel INT8 V quantization into transposed `[B, H_kv, D, padded_k]` MMA layout.
        launch_quant_v_int8_kernel(
            v, v_i8, v_scale,
            batch, kv_heads, seq_k, head_dim, plan.padded_k,
            v_stride_b, head_dim, v_seq_stride,
            /*input_dtype_code=BF16*/ 2, stream);

        // 3. `qk_int_sv_i8` dense INT8 QK + INT8 PV forward writing directly to BSHD `out_ptr`.
        const int64_t qi_st_h = static_cast<int64_t>(eff_seq_q) * head_dim;
        const int64_t qi_st_bz = static_cast<int64_t>(heads) * qi_st_h;
        const int64_t ki_st_h = static_cast<int64_t>(seq_k) * head_dim;
        const int64_t ki_st_bz = static_cast<int64_t>(kv_heads) * ki_st_h;
        const int v_st_d = plan.padded_k;
        const int64_t v_st_h = static_cast<int64_t>(head_dim) * plan.padded_k;
        const int64_t v_st_bz = static_cast<int64_t>(kv_heads) * v_st_h;

        const float* bias = key_bias;
        const float* tile_bias = nullptr;
        int64_t bias_b = bias_batch_stride, bias_h = bias_head_stride;
        if (plan.bias_width > 0) {
            auto* packed = reinterpret_cast<float*>(ws + plan.bias_off);
            launch_sage_prepare_key_mask(
                key_bias, packed, batch, heads, seq_k, bias_batch_stride, bias_head_stride,
                /*stride_k=*/1, /*dtype_code=FP32*/ 0, stream);
            bias = packed;
            tile_bias = packed + static_cast<int64_t>(ceil_div_i32(seq_k, 128)) * 128;
            bias_h = plan.bias_width;
            bias_b = bias_h * heads;
        }

        (void)launch_sage_attn_kernel(
            q_i8, k_i8, v_i8, out_ptr,
            q_scale, k_scale, v_scale,
            bias, bias_b, bias_h, /*stride_q=*/0, /*stride_k=*/1, /*dtype_code=FP32*/ 0, plan.cta_k,
            batch, eff_seq_q, seq_k, heads, kv_heads, head_dim,
            qi_st_bz, head_dim, qi_st_h,
            ki_st_bz, head_dim, ki_st_h,
            v_st_bz, v_st_h, v_st_d,
            o_stride_b, static_cast<int>(o_seq_stride), head_dim,
            scale, /*output_dtype_code=BF16*/ 2, stream,
            tile_bias, /*expanded_output=*/nullptr);

        return static_cast<int>(cudaGetLastError());
    } catch (const std::overflow_error&) {
        (void)cudaGetLastError();
        return static_cast<int>(cudaErrorNotSupported);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

#endif  // STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_ADALN

// Fused LayerNorm AdaLN (`comfy-kitchen v0.2.44` `ops/adaln.cu`, BF16):
// `out[r, c] = LayerNorm(x[r], eps)[c] * (1 + scale[r / scale_group, c]) + shift[r / shift_group, c]`.
STRASSEN_EXPORT int ck_adaln_layer_norm_bf16(
    const void* x,
    const void* scale,
    const void* shift,
    void* out,
    int64_t n_rows,
    int64_t dim,
    int64_t scale_group,
    int64_t shift_group,
    float eps,
    cudaStream_t stream) {
    return run_ck_adaln_bf16(
        x, scale, shift, out, n_rows, dim, scale_group, shift_group, eps, /*subtract_mean=*/true, stream);
}

// Fused RMSNorm AdaLN (`comfy-kitchen v0.2.44` `ops/adaln.cu`, BF16):
// `out[r, c] = RMSNorm(x[r], eps)[c] * (1 + scale[r / scale_group, c]) + shift[r / shift_group, c]`.
STRASSEN_EXPORT int ck_adaln_rms_norm_bf16(
    const void* x,
    const void* scale,
    const void* shift,
    void* out,
    int64_t n_rows,
    int64_t dim,
    int64_t scale_group,
    int64_t shift_group,
    float eps,
    cudaStream_t stream) {
    return run_ck_adaln_bf16(
        x, scale, shift, out, n_rows, dim, scale_group, shift_group, eps, /*subtract_mean=*/false, stream);
}

#endif  // STRASSEN_HAVE_COMFY_KITCHEN_ADALN

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_NVFP4

// BF16 `x[m, k]` in NVFP4 (`ops/quantize_nvfp4.cu`): low-first E2M1 nibbles for `m` rounded up to 16 rows, and an E4M3 scale per 16 values
// in cuBLASLt's order, whose tiles take `m` rounded up to 128 rows. `one` is an FP32 1.0 on the card.
STRASSEN_EXPORT int quantize_nvfp4(
    const void* x,
    const float* one,
    void* q,
    uint8_t* scales,
    int m,
    int k,
    cudaStream_t stream) {
    if (x == nullptr || one == nullptr || q == nullptr || scales == nullptr || m < 0 || k < 0 || (k % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    try {
        const int64_t rows = (static_cast<int64_t>(m) + 15) / 16 * 16;
        launch_quantize_nvfp4_kernel(
            x, one, q, scales, rows, k, m, k, /*epsilon=*/0.0f, /*dtype=BF16*/ 2, /*hi_first=*/false, stream);
        return static_cast<int>(cudaGetLastError());
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

#endif  // STRASSEN_HAVE_COMFY_KITCHEN_NVFP4

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D

// Deterministic workspace size (bytes) for `comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu`.
// Covers both partial sums `(B * T * chunks * C)` and per-frame stats `(B * T * G)` float2 buffers.
STRASSEN_EXPORT int group_norm_silu_pad3d_workspace_bytes(
    int batch,
    int channels,
    int t_in,
    int h_in,
    int w_in,
    int groups,
    size_t* out_bytes) {
    if (out_bytes == nullptr || batch <= 0 || channels <= 0 || t_in <= 0 || h_in <= 0 || w_in <= 0 ||
        groups <= 0 || groups > 1024 || (channels % 8) != 0 || channels > 2048 ||
        (channels % groups) != 0 || static_cast<int64_t>(batch) * t_in > 65535) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t frames = static_cast<int64_t>(batch) * t_in;
    const int64_t rows = static_cast<int64_t>(h_in) * w_in;
    const int64_t chunks = comfy::group_norm_chunks(frames, channels, rows);
    const size_t total_float2 =
        static_cast<size_t>(frames) * static_cast<size_t>(chunks) * static_cast<size_t>(channels) +
        static_cast<size_t>(frames) * static_cast<size_t>(groups);
    *out_bytes = align_up_128(total_float2 * sizeof(float2));
    return static_cast<int>(cudaSuccess);
}

// Per-frame 3D GroupNorm statistics (`comfy-kitchen v0.2.44` `ops/group_norm_pad3d.cu`):
// writes `[B * T * G]` float2 `(mean, rstd)` into `stats`.
// `row_stride == -t_in` for contiguous NCDHW; otherwise NDHWC row pitch in elements.
STRASSEN_EXPORT int group_norm_stats_3d(
    const void* x,
    void* workspace,
    size_t workspace_bytes,
    void* stats,
    int batch,
    int channels,
    int t_in,
    int h_in,
    int w_in,
    int groups,
    float eps,
    int64_t row_stride,
    int dtype_code,
    cudaStream_t stream) {
    if (x == nullptr || workspace == nullptr || stats == nullptr ||
        batch <= 0 || channels <= 0 || t_in <= 0 || h_in <= 0 || w_in <= 0 ||
        groups <= 0 || groups > 1024 || (channels % 8) != 0 || channels > 2048 ||
        (channels % groups) != 0 || static_cast<int64_t>(batch) * t_in > 65535 ||
        (dtype_code != 1 && dtype_code != 2)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t frames = static_cast<int64_t>(batch) * t_in;
    const int64_t rows = static_cast<int64_t>(h_in) * w_in;
    const int64_t chunks = comfy::group_norm_chunks(frames, channels, rows);
    const size_t min_ws_bytes =
        static_cast<size_t>(frames) * static_cast<size_t>(chunks) * static_cast<size_t>(channels) *
        sizeof(float2);
    if (workspace_bytes < min_ws_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    try {
        launch_group_norm_stats3d(
            x, workspace, stats,
            batch, channels, t_in, h_in, w_in, groups, eps, row_stride, dtype_code, stream);
        return static_cast<int>(cudaGetLastError());
    } catch (const std::overflow_error&) {
        (void)cudaGetLastError();
        return static_cast<int>(cudaErrorNotSupported);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

// Fused per-frame 3D GroupNorm + optional SiLU + causal 3D padding (`comfy-kitchen v0.2.44`
// `ops/group_norm_pad3d.cu`): NCDHW (`row_stride = -t_in`) or NDHWC in, NDHWC out.
// Pass `gamma == nullptr && beta == nullptr` for pad/SiLU-only mode; pass `stats_in` from
// `group_norm_stats_3d` for tiled strips, or `nullptr` to compute stats using `workspace`.
STRASSEN_EXPORT int group_norm_silu_pad3d(
    const void* x,
    const void* gamma,
    const void* beta,
    void* out,
    void* workspace,
    size_t workspace_bytes,
    const void* stats_in,
    int batch,
    int channels,
    int t_in,
    int h_in,
    int w_in,
    int groups,
    float eps,
    int pad_left,
    int pad_right,
    int pad_top,
    int pad_bottom,
    int pad_front,
    int silu,
    int zero_pad,
    int64_t row_stride,
    int dtype_code,
    cudaStream_t stream) {
    if (x == nullptr || out == nullptr || (gamma == nullptr) != (beta == nullptr) ||
        batch <= 0 || channels <= 0 || t_in <= 0 || h_in <= 0 || w_in <= 0 ||
        (channels % 8) != 0 || channels > 2048 ||
        pad_left < 0 || pad_right < 0 || pad_top < 0 || pad_bottom < 0 || pad_front < 0 ||
        static_cast<int64_t>(batch) * (static_cast<int64_t>(t_in) + pad_front) > 65535 ||
        (dtype_code != 1 && dtype_code != 2)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (zero_pad == 0 && (pad_left >= w_in || pad_right >= w_in || pad_top >= h_in || pad_bottom >= h_in)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (gamma != nullptr) {
        if (groups <= 0 || groups > 1024 || (channels % groups) != 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (stats_in == nullptr) {
            size_t required_bytes = 0;
            const int rc = group_norm_silu_pad3d_workspace_bytes(
                batch, channels, t_in, h_in, w_in, groups, &required_bytes);
            if (rc != static_cast<int>(cudaSuccess) || workspace == nullptr ||
                workspace_bytes < required_bytes) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
        }
    }
    try {
        launch_group_norm_silu_pad3d(
            x, gamma, beta, out, workspace, stats_in,
            batch, channels, t_in, h_in, w_in, groups, eps,
            pad_left, pad_right, pad_top, pad_bottom, pad_front,
            silu != 0, zero_pad != 0, row_stride, dtype_code, stream);
        return static_cast<int>(cudaGetLastError());
    } catch (const std::overflow_error&) {
        (void)cudaGetLastError();
        return static_cast<int>(cudaErrorNotSupported);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

#endif  // STRASSEN_HAVE_COMFY_KITCHEN_GROUP_NORM_PAD3D

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_INT8

// CUTLASS SM80+ INT8 GEMM with fused EVT dequant + optional bias (`comfy-kitchen v0.2.44`
// `ops/cutlass_gemm_int8.cu`, including #351 L2 `prefer_bands`/`cache_band` Stream-K swizzle):
// `out[m, n] = (q[m, k] @ w[n, k]^T) * scales[m] * w_scale[n] + bias[n]?`.
// Returns `cudaErrorNotSupported` if the shape/config is declined so callers fall back cleanly.
STRASSEN_EXPORT int ck_gemm_int8_mma(
    const int8_t* q,
    const int8_t* w,
    const float* scales,
    const float* w_scale,
    const void* bias,
    void* out,
    int64_t ldo,
    bool out_half,
    int m,
    int n,
    int k,
    int config,
    cudaStream_t stream) {
    if (m == 0 || n == 0 || k == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (q == nullptr || w == nullptr || scales == nullptr || w_scale == nullptr || out == nullptr ||
        m < 0 || n < 0 || k < 0 || ldo < n) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (ldo > INT_MAX || static_cast<int64_t>(m) * ldo > INT_MAX) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const int out_dtype_code = out_half ? 1 : 2;
    try {
        bool ok = false;
        if (config >= 0) {
            if (bias != nullptr || ldo != n || out_dtype_code != 2) {
                return static_cast<int>(cudaErrorNotSupported);
            }
            ok = launch_cutlass_int8_dequant_config(
                q, w, scales, w_scale, out, m, n, k, out_dtype_code, config, stream);
        } else {
            ok = launch_cutlass_int8_dequant_strided(
                q, w, scales, w_scale, bias, out, m, n, k, ldo, out_dtype_code, stream);
        }
        if (!ok) {
            return static_cast<int>(cudaErrorNotSupported);
        }
        return static_cast<int>(cudaGetLastError());
    } catch (const std::overflow_error&) {
        (void)cudaGetLastError();
        return static_cast<int>(cudaErrorNotSupported);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

#endif  // STRASSEN_HAVE_COMFY_KITCHEN_CUTLASS_INT8

}  // extern "C"
