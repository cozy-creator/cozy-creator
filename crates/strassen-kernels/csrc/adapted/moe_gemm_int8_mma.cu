// SPDX-License-Identifier: Apache-2.0
// The experts of a mixture layer in INT8. Each token picked some of them; its picks are sorted by expert, and then two launches multiply
// the rows of all experts, each expert's with its own weights. How many rows an expert has is read on the card, so nothing waits for the
// host and the launches can be captured.
//
// What is whose:
// - The sort is CUB's radix sort, over only the bits that an expert's number has.
// - The products, their loads and how tiles are handed out are CUTLASS's (v4.9.0, BSD-3-Clause): `MmaMultistage` with `mma.sync` and the
//   problem visitor of `GemmGrouped` in `kDeviceOnly`. Its epilogues work on one value at a time and know scales by weight, not by row, so
//   what happens to the sums is ours.
// - That the middle leaves the first product in INT8, with a scale for each 256 of its columns, follows ComfyUI-MAGI2-Mamad's description
//   of its own kernel (`kernels/experts7.cu`, b9227fcef8). The code is ours.
// clang-format off
#include <cutlass/cutlass.h>
#include <cutlass/gemm/kernel/gemm_grouped_problem_visitor.h>
#include <cutlass/gemm/threadblock/default_mma.h>
// clang-format on
#include <cub/device/device_radix_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <initializer_list>

#include "export.h"
#include "kernel_attrs.cuh"
#include "kernel_table.hpp"

namespace strassen_moe {
namespace {

using cutlass::gemm::GemmCoord;
using cutlass::gemm::GemmShape;
using cutlass::MatrixCoord;

// Columns of the middle that are rotated together and share a scale in each row.
constexpr int kGroup = 256;

// ---- sorting ----

__global__ void list_picks_kernel(const int32_t* __restrict__ ids, int ids_stride, int top_k, int rows, uint16_t* __restrict__ experts,
                                  int32_t* __restrict__ picks) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    experts[i] = uint16_t(ids[i / top_k * ids_stride + i % top_k]);
    picks[i] = int(i);
}

__global__ void token_of_pick_kernel(const int32_t* __restrict__ picks, int top_k, int rows, int32_t* __restrict__ tokens) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < rows) tokens[i] = picks[i] / top_k;
}

constexpr size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }

// Sorts by expert. Without `workspace` only `bytes` is set, to what CUB needs besides the unsorted lists.
__host__ cudaError_t sort_pairs(void* workspace, size_t& bytes, const uint16_t* experts, uint16_t* sorted, const int32_t* picks,
                                int32_t* sorted_picks, int rows, int n_experts, cudaStream_t stream) {
    int bits = 1;
    while ((1 << bits) < n_experts) ++bits;
    return cub::DeviceRadixSort::SortPairs(workspace, bytes, experts, sorted, picks, sorted_picks, rows, 0, bits, stream);
}

// ---- products ----

template <int M, int Stages>
using Product = typename cutlass::gemm::threadblock::DefaultMma<
    int8_t, cutlass::layout::RowMajor, 16, int8_t, cutlass::layout::ColumnMajor, 16, int32_t, cutlass::layout::RowMajor,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, GemmShape<M, 256, 64>, GemmShape<32, 64, 64>, GemmShape<16, 8, 32>, Stages,
    cutlass::arch::OpMultiplyAddSaturate>::ThreadblockMma;

// A product that stops after each tile of K, so that the sums can be taken away between groups with different scales.
template <typename Mma>
struct InSteps : Mma {
    using Mma::Mma;
    static_assert(!Mma::Detail::kStagedAccumulation);

    // As `MmaMultistage::operator()`, with `after(n)` behind the n-th tile, counted from 1.
    template <typename After>
    CUTLASS_DEVICE void run(int tiles, typename Mma::FragmentC& sums, typename Mma::IteratorA a, typename Mma::IteratorB b, After after) {
        this->prologue(a, b, tiles);
        this->gmem_wait();
        sums.clear();
        typename Mma::PublicPipeState state;
        a.clear_mask(tiles == 0);
        b.clear_mask(tiles == 0);
        this->warp_tile_iterator_A_.set_kgroup_index(0);
        this->warp_tile_iterator_A_.load(state.warp_loaded_frag_A_[0]);
        ++this->warp_tile_iterator_A_;
        this->warp_tile_iterator_B_.set_kgroup_index(0);
        this->warp_tile_iterator_B_.load(state.warp_loaded_frag_B_[0]);
        ++this->warp_tile_iterator_B_;
        typename Mma::Operator().transform(state.warp_transformed_frag_A_[0], state.warp_transformed_frag_B_[0], state.warp_loaded_frag_A_[0],
                                           state.warp_loaded_frag_B_[0]);
        CUTLASS_GEMM_LOOP
        for (int n = 1; tiles > 1 - Mma::kStages; ++n) {
            this->mac_loop_iter(state, sums, a, b, tiles);
            after(n);
        }
        cutlass::arch::cp_async_fence();
        cutlass::arch::cp_async_wait<0>();
        __syncthreads();
    }
};

// What each launch gets: rows sorted by expert, and where each expert's begin.
struct Rows {
    const GemmCoord* problem;   // rows of the expert and columns of its result
    const int32_t* first;
    const int8_t* x;            // [rows, k]
    const int8_t* w;            // [experts, weight rows, k]
    int experts, k;
};

// Hands out tiles of `M` rows by 256 columns of all experts' results.
template <int M, int Threads>
struct Tiles : cutlass::gemm::kernel::GemmGroupedProblemVisitor<GemmShape<M, 256, 64>, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly,
                                                                Threads, Threads> {
    using Base = cutlass::gemm::kernel::GemmGroupedProblemVisitor<GemmShape<M, 256, 64>, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly,
                                                                  Threads, Threads>;
    CUTLASS_DEVICE Tiles(const Rows& r, typename Base::SharedStorage& none) : Base(typename Base::Params(r.problem, r.experts), none, blockIdx.x) {}
    CUTLASS_DEVICE MatrixCoord offset() const {
        const int across = this->problem_size().n() / 256, at = this->threadblock_idx();
        return {at / across * M, at % across * 256};
    }
};

// Where the sums of a thread lie in its tile: for `m` (0, 1) and `half` a row, for `n` (0 to 7) two neighbouring columns.
template <int M>
struct Place {
    static constexpr int kWarpsM = M / 32;
    int row0, col0;
    CUTLASS_DEVICE Place(int warp, int lane) : row0(warp % kWarpsM * 32 + lane / 4), col0(warp / kWarpsM * 64 + lane % 4 * 2) {}
    CUTLASS_DEVICE int row(int m, int half) const { return row0 + m * 16 + half * 8; }
    CUTLASS_DEVICE int col(int n) const { return col0 + n * 8; }
};
template <typename Fragment>
CUTLASS_DEVICE int32_t sum_at(const Fragment& sums, int m, int half, int n, int next) {
    return reinterpret_cast<const cutlass::Array<int32_t, 4>*>(&sums)[m + n * 2][half * 2 + next];
}

// MAGI-2's activation: gate times sigmoid(1.702 gate) times (up + 1), both sides cut at 7.
__device__ __forceinline__ float swiglu7(float gate, float up) {
    const float g = fminf(gate, 7.0f), u = fmaxf(fminf(up, 7.0f), -7.0f);
    return g / (1.0f + expf(-1.702f * g)) * (u + 1.0f);
}

// 16 values times H4 x H4, with H4 = 1 - 2 * the antidiagonal: half of the 256's rotation (`formats.hadamard256`), without its 1/4.
__device__ __forceinline__ void rotate16(float (&v)[16]) {
    const auto four = [&](int at, int step) {
        const float a = v[at], b = v[at + step], c = v[at + 2 * step], d = v[at + 3 * step], s = (a + b) + (c + d);
        v[at] = s - 2.0f * d, v[at + step] = s - 2.0f * c, v[at + 2 * step] = s - 2.0f * b, v[at + 3 * step] = s - 2.0f * a;
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) four(i, 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) four(4 * i, 1);
}

// ---- gate and up, to the middle ----

struct GateUp {
    static constexpr int kM = 128, kHalf = kGroup / 2;
    using Mma = Product<kM, 3>;
    static constexpr int kThreads = Mma::WarpCount::kCount * 32;
    static_assert(kThreads == 4 * kM);

    struct Params {
        Rows rows;                   // the weights are [experts, 2 * hidden, k], gate and up in turns
        const float* x_scales;       // by token
        const int32_t* row_token;
        const float *gate_scales, *up_scales;  // [experts, hidden]
        int8_t* out;                 // [rows, hidden]
        float* out_scales;           // [rows, hidden / 256]
        int hidden;
    };
    union Shared {
        typename Mma::SharedStorage main;
        half values[kM][kGroup];
        int8_t codes[kM][kGroup];
        CUTLASS_DEVICE Shared() {}
    };
};

__global__ void gate_up_kernel(GateUp::Params p) {
    using Mma = GateUp::Mma;
    constexpr int kM = GateUp::kM, kHalf = GateUp::kHalf;
    extern __shared__ __align__(16) char smem[];
    auto& shared = *reinterpret_cast<GateUp::Shared*>(smem);
    typename Tiles<kM, GateUp::kThreads>::Base::SharedStorage none;
    Tiles<kM, GateUp::kThreads> tiles(p.rows, none);
    const int thread = threadIdx.x, lane = thread % 32, warp = cutlass::canonical_warp_idx_sync();
    const Place<kM> place(warp, lane);

    for (; tiles.next_tile(); tiles.advance(gridDim.x)) {
        const int e = tiles.problem_index(), k = p.rows.k;
        const MatrixCoord at = tiles.offset();
        const int rows = tiles.problem_size().m() - at.row();
        const int64_t first = p.rows.first[e], row0 = first + at.row(), weight = int64_t(e) * p.hidden + at.column();
        const auto* x = p.rows.x + first * k;
        const auto* w = p.rows.w + int64_t(e) * 2 * p.hidden * k;

        // The product makes 128 of the 256 columns at a time, as more weights don't fit into a block's memory. A thread holds a gate and
        // its up side by side, and keeps their activation in half precision until both halves are there.
        half kept[2][2][2][8];
        typename Mma::FragmentC sums;
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            typename Mma::IteratorA a(cutlass::layout::RowMajor(k), const_cast<int8_t*>(x), {tiles.problem_size().m(), k}, thread, {at.row(), 0});
            typename Mma::IteratorB b(cutlass::layout::ColumnMajor(k), const_cast<int8_t*>(w), {k, 2 * p.hidden}, thread,
                                      {0, 2 * (at.column() + part * kHalf)});
            sums.clear();
            __syncthreads();
            Mma(shared.main, thread, warp, lane)(k / 64, sums, a, b, sums);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int side = 0; side < 2; ++side) {
                    const int row = place.row(m, side);
                    const float scale = row < rows ? p.x_scales[p.row_token[row0 + row]] : 0.0f;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        const int64_t col = weight + part * kHalf + place.col(n) / 2;
                        const float gate = float(sum_at(sums, m, side, n, 0)) * scale * p.gate_scales[col];
                        const float up = float(sum_at(sums, m, side, n, 1)) * scale * p.up_scales[col];
                        kept[part][m][side][n] = __float2half_rn(swiglu7(gate, up));
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int part = 0; part < 2; ++part) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int side = 0; side < 2; ++side) {
#pragma unroll
                    for (int n = 0; n < 8; ++n) shared.values[place.row(m, side)][part * kHalf + place.col(n) / 2] = kept[part][m][side][n];
                }
            }
        }
        __syncthreads();

        // The rotation: four threads a row, first within each 16 neighbours, then across.
        const int row = thread / 4, quarter = thread % 4 * 4;
        half* const values = shared.values[row];
#pragma unroll
        for (int i = quarter; i < quarter + 4; ++i) {
            float v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = __half2float(values[i * 16 + j]);
            rotate16(v);
#pragma unroll
            for (int j = 0; j < 16; ++j) values[i * 16 + j] = __float2half_rn(v[j] * 0.0625f);
        }
        __syncthreads();
        half turned[4][16];
        float most = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = __half2float(values[j * 16 + quarter + i]);
            rotate16(v);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                most = fmaxf(most, fabsf(v[j]));
                turned[i][j] = __float2half_rn(v[j]);
            }
        }
        most = fmaxf(most, __shfl_xor_sync(~0u, most, 1));
        most = fmaxf(most, __shfl_xor_sync(~0u, most, 2));
        __syncthreads();
        const float inverse = most > 0.0f ? 127.0f / most : 0.0f;
        int8_t* const codes = shared.codes[row];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                codes[j * 16 + quarter + i] = int8_t(__float2int_rn(fmaxf(fminf(__half2float(turned[i][j]) * inverse, 127.0f), -127.0f)));
            }
        }
        __syncthreads();
        if (row < rows) {
            if (quarter == 0) p.out_scales[(row0 + row) * (p.hidden / kGroup) + at.column() / kGroup] = most / 127.0f;
            auto* const to = reinterpret_cast<uint4*>(p.out + (row0 + row) * p.hidden + at.column());
            const auto* const from = reinterpret_cast<const uint4*>(codes);
#pragma unroll
            for (int i = quarter; i < quarter + 4; ++i) to[i] = from[i];
        }
    }
}

// ---- down ----

struct Down {
    static constexpr int kM = 64, kTilesAGroup = kGroup / 64;
    using Mma = InSteps<Product<kM, 3>>;
    static constexpr int kThreads = Mma::WarpCount::kCount * 32;

    struct Params {
        Rows rows;                   // the weights are [experts, dim, hidden]
        const float* x_scales;       // [rows, hidden / 256]
        const int32_t* row_pick;     // the row of `out` a row goes to
        const float* scales;         // [experts, dim]
        float* out;                  // [rows, dim]
        int dim;
    };
    union Shared {
        typename Mma::SharedStorage main;
        float values[kM][256];
        CUTLASS_DEVICE Shared() {}
    };
};

__global__ void down_kernel(Down::Params p) {
    using Mma = Down::Mma;
    constexpr int kM = Down::kM;
    extern __shared__ __align__(16) char smem[];
    auto& shared = *reinterpret_cast<Down::Shared*>(smem);
    typename Tiles<kM, Down::kThreads>::Base::SharedStorage none;
    Tiles<kM, Down::kThreads> tiles(p.rows, none);
    const int thread = threadIdx.x, lane = thread % 32, warp = cutlass::canonical_warp_idx_sync();
    const Place<kM> place(warp, lane);

    for (; tiles.next_tile(); tiles.advance(gridDim.x)) {
        const int e = tiles.problem_index(), k = p.rows.k, groups = k / kGroup;
        const MatrixCoord at = tiles.offset();
        const int rows = tiles.problem_size().m() - at.row();
        const int64_t first = p.rows.first[e], row0 = first + at.row(), weight = int64_t(e) * p.dim + at.column();
        typename Mma::IteratorA a(cutlass::layout::RowMajor(k), const_cast<int8_t*>(p.rows.x + first * k), {tiles.problem_size().m(), k}, thread,
                                  {at.row(), 0});
        typename Mma::IteratorB b(cutlass::layout::ColumnMajor(k), const_cast<int8_t*>(p.rows.w + int64_t(e) * p.dim * k), {k, p.dim}, thread,
                                  {0, at.column()});
        typename Mma::FragmentC sums;
        float total[2][2][8][2] = {}, scale[2][2];
        const auto scales_of = [&](int group) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int side = 0; side < 2; ++side) {
                    const int row = place.row(m, side);
                    scale[m][side] = row < rows ? p.x_scales[(row0 + row) * groups + group] : 0.0f;
                }
            }
        };
        scales_of(0);
        __syncthreads();
        // Each group of 256 has its own scale, so its sums are scaled and added before the next group's begin.
        Mma(shared.main, thread, warp, lane).run(k / 64, sums, a, b, [&](int n) {
            if (n % Down::kTilesAGroup != 0) return;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int side = 0; side < 2; ++side) {
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        total[m][side][c][0] += float(sum_at(sums, m, side, c, 0)) * scale[m][side];
                        total[m][side][c][1] += float(sum_at(sums, m, side, c, 1)) * scale[m][side];
                    }
                }
            }
            sums.clear();
            if (n / Down::kTilesAGroup < groups) scales_of(n / Down::kTilesAGroup);
        });
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int col = place.col(c);
            const float s0 = p.scales[weight + col], s1 = p.scales[weight + col + 1];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int side = 0; side < 2; ++side) {
                    float* const to = shared.values[place.row(m, side)] + col;
                    to[0] = total[m][side][c][0] * s0;
                    to[1] = total[m][side][c][1] * s1;
                }
            }
        }
        __syncthreads();
        for (int i = thread; i < kM * 64; i += Down::kThreads) {
            const int row = i / 64;
            if (row >= rows) break;
            float* const to = p.out + int64_t(p.row_pick[row0 + row]) * p.dim + at.column();
            reinterpret_cast<uint4*>(to)[i % 64] = reinterpret_cast<const uint4*>(shared.values[row])[i % 64];
        }
    }
}

// ---- launches ----

// Where each expert's rows begin among the sorted ones.
__global__ void find_rows_kernel(const uint16_t* __restrict__ row_expert, int rows, int experts, int columns, GemmCoord* __restrict__ problem,
                                 int32_t* __restrict__ first) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= experts) return;
    const auto before = [&](int expert) {
        int lo = 0, hi = rows;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (row_expert[mid] < expert) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };
    first[e] = before(e);
    problem[e] = GemmCoord(before(e + 1) - first[e], columns, 1);
}
constexpr int kBytesAnExpert = 16;
static_assert(sizeof(GemmCoord) + sizeof(int32_t) <= kBytesAnExpert);

__host__ cudaError_t find_rows(const uint16_t* row_expert, int rows, int experts, int columns, void* workspace, Rows& to, cudaStream_t stream) {
    auto* const problem = static_cast<GemmCoord*>(workspace);
    auto* const first = reinterpret_cast<int32_t*>(problem + experts);
    to.problem = problem;
    to.first = first;
    to.experts = experts;
    find_rows_kernel<<<(experts + 127) / 128, 128, 0, stream>>>(row_expert, rows, experts, columns, problem, first);
    return cudaGetLastError();
}

template <typename What>
struct Launch {
    static constexpr int kSmem = int(sizeof(typename What::Shared));
    inline static int kOccupancy[strassen::kernels::kMaxAttrDevices] = {};

    static cudaError_t run(void (*kernel)(typename What::Params), strassen::kernels::KernelAttrRegistrar& attrs, const typename What::Params& p, int rows,
                           int columns, int sms, cudaStream_t stream) {
        int device = 0;
        const cudaError_t set = strassen::kernels::ensure_kernel_attrs_for_current_device(attrs, stream, &device);
        if (set != cudaSuccess) return set;
        if (!attrs.is_configured(device) || kOccupancy[device] <= 0) return cudaErrorInvalidConfiguration;
        // At most a part of a tile more for each expert than the rows fill.
        const int64_t tiles = (int64_t(rows) / What::kM + p.rows.experts) * (columns / 256);
        const int blocks = int(std::min<int64_t>(tiles, int64_t(sms) * kOccupancy[device]));
        kernel<<<blocks, What::kThreads, kSmem, stream>>>(p);
        return cudaGetLastError();
    }
};
strassen::kernels::KernelAttrRegistrar gate_up_attrs{reinterpret_cast<const void*>(&gate_up_kernel), Launch<GateUp>::kSmem, GateUp::kThreads,
                                                     &Launch<GateUp>::kOccupancy};
strassen::kernels::KernelAttrRegistrar down_attrs{reinterpret_cast<const void*>(&down_kernel), Launch<Down>::kSmem, Down::kThreads,
                                                  &Launch<Down>::kOccupancy};

inline bool aligned16(std::initializer_list<const void*> all) {
    return std::all_of(all.begin(), all.end(), [](const void* p) { return p && reinterpret_cast<uintptr_t>(p) % 16 == 0; });
}

}  // namespace
}  // namespace strassen_moe

extern "C" {

STRASSEN_EXPORT int moe_sort_picks_workspace_bytes(int rows, int experts, size_t* out_bytes) {
    using namespace strassen_moe;
    if (rows <= 0 || experts <= 0 || experts > 65536 || !out_bytes) return static_cast<int>(cudaErrorInvalidValue);
    size_t sort = 0;
    const cudaError_t asked = sort_pairs(nullptr, sort, nullptr, nullptr, nullptr, nullptr, rows, experts, nullptr);
    *out_bytes = aligned(size_t(rows) * 2) + aligned(size_t(rows) * 4) + sort;
    return static_cast<int>(asked);
}

// Sorts the tokens' picks by expert. `ids` [tokens, ids_stride] holds a token's experts in its first `top_k` places, `rows` is tokens * top_k.
// For each sorted row: its expert, its place among the tokens' picks, and its token.
STRASSEN_EXPORT int moe_sort_picks(const int32_t* ids, int ids_stride, int top_k, int rows, int experts, uint16_t* row_expert, int32_t* row_pick,
                                   int32_t* row_token, void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    using namespace strassen_moe;
    size_t need = 0;
    if (top_k <= 0 || ids_stride < top_k || !ids || !row_expert || !row_pick || !row_token || !aligned16({workspace}) ||
        moe_sort_picks_workspace_bytes(rows, experts, &need) != 0 || workspace_bytes < need) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto* const unsorted = static_cast<uint16_t*>(workspace);
    auto* const picks = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(workspace) + aligned(size_t(rows) * 2));
    void* const rest = reinterpret_cast<uint8_t*>(picks) + aligned(size_t(rows) * 4);
    size_t bytes = need - aligned(size_t(rows) * 2) - aligned(size_t(rows) * 4);
    const int blocks = (rows + 255) / 256;
    list_picks_kernel<<<blocks, 256, 0, stream>>>(ids, ids_stride, top_k, rows, unsorted, picks);
    cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) err = sort_pairs(rest, bytes, unsorted, row_expert, picks, row_pick, rows, experts, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    token_of_pick_kernel<<<blocks, 256, 0, stream>>>(row_pick, top_k, rows, row_token);
    return static_cast<int>(cudaGetLastError());
}

// The first product: `x` [rows, k] INT8 with a scale for each token, `w` [experts, 2 * hidden, k] gate and up in turns, their scales
// [experts, hidden]. `out` [rows, hidden] is the activation, rotated and in INT8, with `out_scales` [rows, hidden / 256].
// `workspace`: 16 bytes for each expert. `hidden` is a multiple of 256, `k` of 64.
STRASSEN_EXPORT int moe_gate_up_int8_mma(const int8_t* x, const float* x_scales, const uint16_t* row_expert, const int32_t* row_token, const int8_t* w,
                                         const float* gate_scales, const float* up_scales, int8_t* out, float* out_scales, int rows, int experts,
                                         int hidden, int k, int sms, void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    using namespace strassen_moe;
    if (rows < 0 || experts <= 0 || hidden <= 0 || hidden % kGroup != 0 || k <= 0 || k % 64 != 0 || sms <= 0 ||
        workspace_bytes < size_t(experts) * kBytesAnExpert || !aligned16({x, w, out, workspace}) || !x_scales || !row_expert || !row_token ||
        !gate_scales || !up_scales || !out_scales) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) return static_cast<int>(cudaSuccess);
    GateUp::Params p{{}, x_scales, row_token, gate_scales, up_scales, out, out_scales, hidden};
    const cudaError_t found = find_rows(row_expert, rows, experts, hidden, workspace, p.rows, stream);
    if (found != cudaSuccess) return static_cast<int>(found);
    p.rows.x = x, p.rows.w = w, p.rows.k = k;
    return static_cast<int>(Launch<GateUp>::run(&gate_up_kernel, gate_up_attrs, p, rows, hidden, sms, stream));
}

// The second: `x` [rows, hidden] and `x_scales` as the first one leaves them, `w` [experts, dim, hidden] with `scales` [experts, dim].
// `out` [rows, dim] F32 has each row at its place among the tokens' picks. `dim` and `hidden` are multiples of 256.
STRASSEN_EXPORT int moe_down_int8_mma(const int8_t* x, const float* x_scales, const uint16_t* row_expert, const int32_t* row_pick, const int8_t* w,
                                      const float* scales, float* out, int rows, int experts, int dim, int hidden, int sms, void* workspace,
                                      size_t workspace_bytes, cudaStream_t stream) {
    using namespace strassen_moe;
    if (rows < 0 || experts <= 0 || dim <= 0 || dim % 256 != 0 || hidden <= 0 || hidden % kGroup != 0 || sms <= 0 ||
        workspace_bytes < size_t(experts) * kBytesAnExpert || !aligned16({x, w, out, workspace}) || !x_scales || !row_expert || !row_pick || !scales) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0) return static_cast<int>(cudaSuccess);
    Down::Params p{{}, x_scales, row_pick, scales, out, dim};
    const cudaError_t found = find_rows(row_expert, rows, experts, dim, workspace, p.rows, stream);
    if (found != cudaSuccess) return static_cast<int>(found);
    p.rows.x = x, p.rows.w = w, p.rows.k = hidden;
    return static_cast<int>(Launch<Down>::run(&down_kernel, down_attrs, p, rows, dim, sms, stream));
}

}  // extern "C"
