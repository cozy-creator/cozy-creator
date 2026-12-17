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

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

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

namespace {

constexpr int kNa3dMaxWindows = 8;

inline bool na3d_head_dim_ok(int head_dim) {
    return head_dim == 16 || head_dim == 32 || head_dim == 48 || head_dim == 64 || head_dim == 128;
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
    int padded_k;
    size_t q_i8_off;
    size_t k_i8_off;
    size_t v_i8_off;
    size_t q_scale_off;
    size_t k_scale_off;
    size_t v_scale_off;
    size_t anchor_off;
    size_t total_bytes;
};

inline int select_sage_cta_k(int head_dim, int seq_k) {
    // Matches `comfy_kitchen/sage_attention.py::_select_cta_k` for unmasked D=64/128.
    return (head_dim >= 128 && seq_k > 1024) ? 128 : 64;
}

inline bool compute_sage_workspace_plan(
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    SageWorkspacePlan* plan) {
    if (plan == nullptr || batch <= 0 || heads <= 0 || kv_heads <= 0 ||
        (heads % kv_heads) != 0 || seq_q <= 0 || seq_k <= 0 ||
        (head_dim != 64 && head_dim != 128)) {
        return false;
    }
    const int cta_k = select_sage_cta_k(head_dim, seq_k);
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
    plan->padded_k = padded_k;
    plan->q_i8_off = take(bh_q * static_cast<size_t>(seq_q) * static_cast<size_t>(head_dim));
    plan->k_i8_off = take(bh_kv * static_cast<size_t>(seq_k) * static_cast<size_t>(head_dim));
    plan->v_i8_off = take(bh_kv * static_cast<size_t>(head_dim) * static_cast<size_t>(padded_k));
    // WARPQ = 32 for D=64/128 => 4 warp-groups per 128-row CTA x 8 scales = 32 scales per CTA.
    plan->q_scale_off = take(bh_q * q_blocks * 32u * sizeof(float));
    plan->k_scale_off = take(bh_kv * k_blocks * 4u * sizeof(float));
    plan->v_scale_off = take(bh_kv * static_cast<size_t>(head_dim) * sizeof(float));
    plan->anchor_off = take(bh_kv * sizeof(int32_t));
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

}  // namespace

extern "C" {

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_NA3D

// Fused 3D neighborhood attention (NATTEN na3d semantics, dilation 1) over contiguous
// `(B, T, H, W, NH, HD)` FP16 (`dtype_code = 1`) or BF16 (`dtype_code = 2`) tensors.
STRASSEN_EXPORT int strassen_na3d(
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
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

// Fused windowed / local grouped-query attention over stacked key planes
// (`q`/`out`: contiguous `(B, Tq, H, W, NH, HD)`, `k`/`v`: contiguous `(B, Tk, H, W, KVH, HD)`),
// supporting both shifted-inward (`clamp = 1`, WanVSR) and half-open truncated (`clamp = 0`,
// FlashVSR GQA) windows for FP16 (`dtype_code = 1`) and BF16 (`dtype_code = 2`).
STRASSEN_EXPORT int strassen_window_attention_na3d(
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
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

#endif  // STRASSEN_HAVE_COMFY_KITCHEN_NA3D

#ifdef STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL

// Deterministic workspace size for `comfy-kitchen v0.2.44` Sol-Attn (`HEAD_DIM == 128`, `n_tok == 0`).
STRASSEN_EXPORT int strassen_comfy_kitchen_sol_workspace_bytes(
    int batch,
    int heads,
    int seq_q,
    int seq_k,
    int head_dim,
    size_t* out_bytes) {
    if (out_bytes == nullptr || batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 ||
        head_dim != 128) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (static_cast<int64_t>(batch) * heads > 65535 ||
        ceil_div_i32(seq_q > seq_k ? seq_q : seq_k, 64) > 65535) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    try {
        int64_t plan_vals[64];
        const int count = sol_attn_plan(batch, seq_q, seq_k, heads, 0, plan_vals, 64);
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
STRASSEN_EXPORT int strassen_comfy_kitchen_sol_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    void* workspace,
    size_t workspace_bytes,
    int batch,
    int heads,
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
    cudaStream_t stream) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr ||
        batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim != 128) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_q_start = (q_start_row > 0) ? ((q_start_row < seq_q) ? q_start_row : seq_q) : 0;
    if (eff_q_start >= seq_q) {
        return static_cast<int>(cudaSuccess);
    }
    const int eff_seq_q = seq_q - eff_q_start;
    // `sol_exact_kernel` writes contiguous `[B, T, H, D]` output and `q_offset` must leave
    // queries within `[0, seq_k]` (for `eff_q_start > 0`, contiguous offset output requires `batch == 1`).
    if ((eff_q_start > 0 && batch != 1) ||
        eff_q_start + eff_seq_q > seq_k ||
        o_seq_stride != static_cast<int64_t>(heads) * head_dim ||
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
        int64_t plan_vals[64];
        const int count = sol_attn_plan(batch, eff_seq_q, seq_k, heads, 0, plan_vals, 64);
        if (count <= 0 || count > 64 || plan_vals[count - 1] < 0 ||
            workspace_bytes < static_cast<size_t>(plan_vals[count - 1])) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        const int sink_end = (sink_k_tokens > 0) ? ceil_div_i32(sink_k_tokens, 64) : 0;
        const int sink_q_end =
            (eff_q_start == 0 && sink_q_tokens > 0) ? ceil_div_i32(sink_q_tokens, 64) : 0;

        const int64_t qs_b = static_cast<int64_t>(eff_seq_q) * q_seq_stride;
        const int64_t ks_b = static_cast<int64_t>(seq_k) * k_seq_stride;
        const int64_t vs_b = static_cast<int64_t>(seq_k) * v_seq_stride;

        launch_sol_attn(
            q_ptr, k, v, out_ptr, workspace,
            batch, eff_seq_q, seq_k, heads, head_dim, /*elem=SOL_BF16*/ 0,
            tau, scale, /*key_bias=*/nullptr,
            /*blen=*/nullptr, /*tail=*/1, /*route=*/1,
            /*sink_start=*/0, sink_end, /*sink_q_start=*/0, sink_q_end, /*q_offset=*/eff_q_start,
            qs_b, q_seq_stride, head_dim,
            ks_b, k_seq_stride, head_dim,
            vs_b, v_seq_stride, head_dim,
            /*n_tok=*/0, stream,
            /*order=*/nullptr, /*topk_count=*/-1);
        return static_cast<int>(cudaGetLastError());
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

// Deterministic workspace size for `comfy-kitchen v0.2.44` SageAttention INT8 dense kernel.
STRASSEN_EXPORT int strassen_comfy_kitchen_sage_workspace_bytes(
    int batch,
    int heads,
    int kv_heads,
    int seq_q,
    int seq_k,
    int head_dim,
    size_t* out_bytes) {
    if (out_bytes == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    SageWorkspacePlan plan{};
    if (!compute_sage_workspace_plan(batch, heads, kv_heads, seq_q, seq_k, head_dim, &plan)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *out_bytes = plan.total_bytes;
    return static_cast<int>(cudaSuccess);
}

// Execute `comfy-kitchen v0.2.44` SageAttention dense INT8 QK + INT8 PV (`qk_int_sv_i8_cuda.cuh` +
// `quant_qk_int8.cu` + `quant_v_int8.cu`) over BSHD BF16 Q/K/V/O using caller workspace only.
STRASSEN_EXPORT int strassen_comfy_kitchen_sage_int8_bf16(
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
    cudaStream_t stream) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr ||
        batch <= 0 || heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0 ||
        seq_q <= 0 || seq_k <= 0 || (head_dim != 64 && head_dim != 128)) {
        return static_cast<int>(cudaErrorInvalidValue);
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
    if (!compute_sage_workspace_plan(batch, heads, kv_heads, eff_seq_q, seq_k, head_dim, &plan)) {
        return static_cast<int>(cudaErrorInvalidValue);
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
            /*BLKQ=*/128, /*WARPQ=*/32, /*BLKK=*/plan.cta_k, /*WARPK=*/plan.cta_k,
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

        (void)launch_sage_attn_kernel(
            q_i8, k_i8, v_i8, out_ptr,
            q_scale, k_scale, v_scale,
            /*mask=*/nullptr, 0, 0, 0, 0, 0, plan.cta_k,
            batch, eff_seq_q, seq_k, heads, kv_heads, head_dim,
            qi_st_bz, head_dim, qi_st_h,
            ki_st_bz, head_dim, ki_st_h,
            v_st_bz, v_st_h, v_st_d,
            o_stride_b, static_cast<int>(o_seq_stride), head_dim,
            scale, /*output_dtype_code=BF16*/ 2, stream,
            /*mask_tile_bias=*/nullptr, /*expanded_output=*/nullptr);

        return static_cast<int>(cudaGetLastError());
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

#endif  // STRASSEN_HAVE_COMFY_KITCHEN_SAGE_SOL

}  // extern "C"
