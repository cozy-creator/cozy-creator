// SPDX-License-Identifier: Apache-2.0
// One launch multiplies the rows of all experts of a mixture layer, each expert's with its own INT8 weight. How many rows an expert has
// is read on the card, so nothing waits for the host and the launch can be captured.
//
// The product, its loads and how tiles are handed out are CUTLASS's `GemmGrouped` (v4.9.0, BSD-3-Clause, `mma.sync`, `kDeviceOnly`),
// unchanged. Ours are the epilogue, as CUTLASS's knows no scales by row, and the launch that finds each expert's rows.
// clang-format off
#include <cutlass/cutlass.h>
#include <cutlass/device_kernel.h>
#include <cutlass/gemm/kernel/gemm_grouped.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
// clang-format on
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>

#include "export.h"
#include "kernel_attrs.cuh"
#include "kernel_table.hpp"

namespace strassen_moe {
namespace {

using cutlass::gemm::GemmCoord;
using TB = cutlass::gemm::GemmShape<64, 128, 64>;
using Warp = cutlass::gemm::GemmShape<32, 64, 64>;
using RowMajor = cutlass::layout::RowMajor;

using Mma = cutlass::gemm::threadblock::DefaultMma<
    int8_t, RowMajor, 16, int8_t, cutlass::layout::ColumnMajor, 16, int32_t, RowMajor, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, TB, Warp, cutlass::gemm::GemmShape<16, 8, 32>, 4, cutlass::arch::OpMultiplyAddSaturate>::ThreadblockMma;

// MAGI-2's activation: gate times sigmoid(1.702 gate) times (up + 1), both sides cut at 7.
__device__ __forceinline__ float swiglu7(float gate, float up) {
    const float g = fminf(gate, 7.0f), u = fmaxf(fminf(up, 7.0f), -7.0f);
    return g / (1.0f + expf(-1.702f * g)) * (u + 1.0f);
}
__device__ __forceinline__ void put(__nv_bfloat16& to, float v) { to = __float2bfloat16_rn(v); }
__device__ __forceinline__ void put(float& to, float v) { to = v; }

// Multiplies the sums by the scale of their row and of their weight. `Pair`: the weight's rows are an expert's gate and up in turns, and
// one value of the activation is written for two sums; a thread holds both, as an `mma` gives it two neighbouring columns.
template <bool Pair, typename Out>
struct ScaledEpilogue {
    static constexpr int kCols = Pair ? TB::kN / 2 : TB::kN;
    static constexpr int kVec = 16 / sizeof(Out);

    struct OutputOp {
        struct Params {
            const float* row_scales;     // by `row_token` if there is one, else by row
            const int32_t* row_token;
            const float* scales;         // [experts, n]: the gate's, or the only ones
            const float* up_scales;      // [experts, n], `Pair` only
            const int32_t* row_place;    // the row of `out` a row goes to; null: its own
            Out* out;
            int n;
        } p;
        CUTLASS_HOST_DEVICE explicit OutputOp(Params const& params) : p(params) {}
    };

    // CUTLASS hands over an output's pointer and stride for each expert. We need two numbers instead: C's stride is the expert's first
    // row, D's its number.
    struct OutputTileIterator {
        using Element = Out;
        using Layout = RowMajor;
        static constexpr int kElementsPerAccess = kVec;
        struct Params {
            int64_t number;
            CUTLASS_HOST_DEVICE explicit Params(Layout const& layout) : number(layout.stride(0)) {}
        } params;
        cutlass::MatrixCoord extent, offset;
        CUTLASS_DEVICE OutputTileIterator(Params const& p, Element*, cutlass::MatrixCoord e, int, cutlass::MatrixCoord o)
            : params(p), extent(e), offset(o) {}
    };

    struct SharedStorage {
        alignas(16) Out tile[TB::kM][kCols];
    };

    SharedStorage& shared;
    int thread, warp, lane;
    CUTLASS_DEVICE ScaledEpilogue(SharedStorage& s, int thread_idx, int warp_idx, int lane_idx)
        : shared(s), thread(thread_idx), warp(warp_idx), lane(lane_idx) {}

    CUTLASS_DEVICE void operator()(OutputOp const& op, OutputTileIterator d, typename Mma::FragmentC const& sums, OutputTileIterator c) {
        constexpr int kRowMmas = Warp::kM / 16, kColMmas = Warp::kN / 8, kWarpsM = TB::kM / Warp::kM;
        const auto& p = op.p;
        const int64_t first = c.params.number + c.offset.row();
        const int rows = c.extent.row() - c.offset.row();
        const int64_t weight = d.params.number * p.n + (Pair ? c.offset.column() / 2 : c.offset.column());
        const int row0 = warp % kWarpsM * Warp::kM + lane / 4, col0 = warp / kWarpsM * Warp::kN + lane % 4 * 2;
        const auto* value = reinterpret_cast<const cutlass::Array<int32_t, 4>*>(&sums);

        float row_scale[kRowMmas][2];
        for (int m = 0; m < kRowMmas; ++m) {
            for (int half = 0; half < 2; ++half) {
                const int row = row0 + m * 16 + half * 8;
                const int64_t at = first + row;
                row_scale[m][half] = row < rows ? p.row_scales[p.row_token ? p.row_token[at] : at] : 0.0f;
            }
        }
        // The product's loads and the epilogue share their memory.
        __syncthreads();
        CUTLASS_PRAGMA_UNROLL
        for (int n = 0; n < kColMmas; ++n) {
            const int col = col0 + n * 8;
            const float s0 = p.scales[weight + (Pair ? col / 2 : col)];
            const float s1 = Pair ? p.up_scales[weight + col / 2] : p.scales[weight + col + 1];
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < kRowMmas; ++m) {
                const auto& four = value[m + n * kRowMmas];
                CUTLASS_PRAGMA_UNROLL
                for (int half = 0; half < 2; ++half) {
                    const float a = float(four[half * 2]) * row_scale[m][half] * s0, b = float(four[half * 2 + 1]) * row_scale[m][half] * s1;
                    Out* const to = shared.tile[row0 + m * 16 + half * 8];
                    if constexpr (Pair) {
                        put(to[col / 2], swiglu7(a, b));
                    } else {
                        put(to[col], a);
                        put(to[col + 1], b);
                    }
                }
            }
        }
        __syncthreads();
        constexpr int kVecs = kCols / kVec;
        const int col_out = Pair ? c.offset.column() / 2 : c.offset.column();
        for (int i = thread; i < TB::kM * kVecs; i += Mma::WarpCount::kCount * 32) {
            const int row = i / kVecs, v = i % kVecs;
            if (row >= rows) break;
            const int64_t at = first + row;
            Out* const to = p.out + (p.row_place ? int64_t(p.row_place[at]) : at) * p.n + col_out + v * kVec;
            *reinterpret_cast<uint4*>(to) = *reinterpret_cast<const uint4*>(&shared.tile[row][v * kVec]);
        }
    }
};

template <bool Pair, typename Out>
using Kernel = cutlass::gemm::kernel::GemmGrouped<Mma, ScaledEpilogue<Pair, Out>, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
                                                  cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>;

// What `GemmGrouped` reads of each expert.
struct Experts {
    GemmCoord* problem;
    const int8_t **x, **w;
    void** none;
    int64_t *k, *first, *number;
};
constexpr int kBytesAnExpert = 64;

__host__ Experts experts_at(void* workspace, int experts) {
    auto* at = static_cast<uint8_t*>(workspace);
    const auto next = [&](size_t bytes) { auto* p = at; at += bytes * experts; return p; };
    Experts e;
    e.x = reinterpret_cast<const int8_t**>(next(8));
    e.w = reinterpret_cast<const int8_t**>(next(8));
    e.none = reinterpret_cast<void**>(next(8));
    e.k = reinterpret_cast<int64_t*>(next(8));
    e.first = reinterpret_cast<int64_t*>(next(8));
    e.number = reinterpret_cast<int64_t*>(next(8));
    e.problem = reinterpret_cast<GemmCoord*>(next(sizeof(GemmCoord)));
    return e;
}
static_assert(sizeof(GemmCoord) + 48 <= kBytesAnExpert);

// Rows are sorted by expert: `row_place` gives each its place among the tokens' picks, where `ids` has its expert.
__global__ void find_rows_kernel(Experts to, const int32_t* ids, const int32_t* row_place, const int8_t* x, const int8_t* w, int rows,
                                 int experts, int top_k, int ids_stride, int n, int k) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= experts) return;
    const auto before = [&](int expert) {
        int lo = 0, hi = rows;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2, place = row_place[mid];
            if (ids[int64_t(place / top_k) * ids_stride + place % top_k] < expert) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };
    const int first = before(e);
    to.problem[e] = GemmCoord(before(e + 1) - first, n, k);
    to.x[e] = x + int64_t(first) * k;
    to.w[e] = w + int64_t(e) * n * k;
    to.none[e] = nullptr;
    to.k[e] = k;
    to.first[e] = first;
    to.number[e] = e;
}

template <bool Pair, typename Out>
struct Launch {
    using K = Kernel<Pair, Out>;
    static constexpr int kSmem = int(sizeof(typename K::SharedStorage));
    inline static int kOccupancy[strassen::kernels::kMaxAttrDevices] = {};
    inline static strassen::kernels::KernelAttrRegistrar kAttrs{reinterpret_cast<const void*>(&cutlass::Kernel<K>), kSmem, K::kThreadCount,
                                                                &kOccupancy};

    static cudaError_t run(const Experts& e, typename ScaledEpilogue<Pair, Out>::OutputOp::Params output, int rows, int experts, int n, int sms,
                           cudaStream_t stream) {
        int device = 0;
        const cudaError_t attrs = strassen::kernels::ensure_kernel_attrs_for_current_device(kAttrs, stream, &device);
        if (attrs != cudaSuccess) return attrs;
        if (!kAttrs.is_configured(device) || kOccupancy[device] <= 0) return cudaErrorInvalidConfiguration;
        // At most a part of a tile more for each expert than the rows fill.
        const int64_t tiles = (int64_t(rows) / TB::kM + experts) * (n / TB::kN);
        const int blocks = int(std::min<int64_t>(tiles, int64_t(sms) * kOccupancy[device]));
        typename K::Arguments args(e.problem, experts, blocks, output, const_cast<int8_t**>(e.x), const_cast<int8_t**>(e.w),
                                   reinterpret_cast<Out**>(e.none), reinterpret_cast<Out**>(e.none), e.k, e.k, e.first, e.number);
        typename K::Params params(args);
        cutlass::Kernel<K><<<blocks, K::kThreadCount, kSmem, stream>>>(params);
        return cudaGetLastError();
    }
};

}  // namespace
}  // namespace strassen_moe

extern "C" {

// `x` [rows, k] INT8, sorted by expert, its scales `x_scales` by `row_token`, or by row if that is null. `row_place` [rows]: each row's pick
// among the tokens' `top_k`, whose experts are in `ids` [tokens, ids_stride].
// `pair`: `w` [experts, 2n, k] holds gate and up in turns, `scales` and `up_scales` [experts, n] are theirs; `out` [rows, n] BF16 is the
//   activation, a row for a row of `x`.
// else: `w` [experts, n, k]; `out` [rows, n] F32, each row at its place among the picks.
// `workspace`: 64 bytes for each expert. n * (pair ? 2 : 1) is a multiple of 128, k of 64.
STRASSEN_EXPORT int moe_gemm_int8_mma(
    const int8_t* x,
    const float* x_scales,
    const int32_t* row_token,
    const int8_t* w,
    const float* scales,
    const float* up_scales,
    const int32_t* ids,
    const int32_t* row_place,
    void* out,
    bool pair,
    int rows,
    int experts,
    int top_k,
    int ids_stride,
    int n,
    int k,
    int sms,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    using namespace strassen_moe;
    const int cols = pair ? 2 * n : n;
    if (rows < 0 || experts <= 0 || top_k <= 0 || ids_stride < top_k || n <= 0 || cols % 128 != 0 || k <= 0 || k % 64 != 0 || sms <= 0 ||
        workspace_bytes < size_t(experts) * kBytesAnExpert) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) return static_cast<int>(cudaSuccess);
    if (!x || !x_scales || !w || !scales || (pair && !up_scales) || !ids || !row_place || !out || !workspace ||
        (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(workspace)) % 16) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const Experts e = experts_at(workspace, experts);
    find_rows_kernel<<<(experts + 127) / 128, 128, 0, stream>>>(e, ids, row_place, x, w, rows, experts, top_k, ids_stride, cols, k);
    const cudaError_t found = cudaGetLastError();
    if (found != cudaSuccess) return static_cast<int>(found);
    if (pair) {
        return static_cast<int>(Launch<true, __nv_bfloat16>::run(
            e, {x_scales, row_token, scales, up_scales, nullptr, static_cast<__nv_bfloat16*>(out), n}, rows, experts, cols, sms, stream));
    }
    return static_cast<int>(
        Launch<false, float>::run(e, {x_scales, row_token, scales, nullptr, row_place, static_cast<float*>(out), n}, rows, experts, cols, sms, stream));
}

}  // extern "C"
