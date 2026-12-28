// CUTLASS's own NVFP4 product (examples/79_blackwell_geforce_gemm/79a), as it comes but for the tile: TM x TN x TK. SWAP: the weight is A and the output column-major.
#include <iostream>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/tensor_ref.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/util/packed_stride.hpp"
using namespace cute;
namespace {
using E4 = cutlass::nv_float4_t<cutlass::float_e2m1_t>; using D16 = cutlass::bfloat16_t; using Sm120 = cutlass::arch::Sm120; using Op = cutlass::arch::OpClassBlockScaledTensorOp;
using RowM = cutlass::layout::RowMajor; using ColM = cutlass::layout::ColumnMajor;
#ifdef SWAP
using LayoutOut = ColM;
#else
using LayoutOut = RowM;
#endif
#ifndef SCHEDULE
#define SCHEDULE cutlass::gemm::collective::KernelScheduleAuto
#endif
#ifndef EPISCHEDULE
#define EPISCHEDULE cutlass::epilogue::collective::EpilogueScheduleAuto
#endif
using Tile3 = Shape<Int<TM>, Int<TN>, Int<TK>>; using Cluster = Shape<_1, _1, _1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<Sm120, Op, Tile3, Cluster, cutlass::epilogue::collective::EpilogueTileAuto, float, float, D16, LayoutOut, 8, D16, LayoutOut, 8, EPISCHEDULE>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<Sm120, Op, E4, RowM, 32, E4, ColM, 32, float, Tile3, Cluster, cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>, SCHEDULE>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
}
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
int CAT(info_, NAME)() { return Main::DispatchPolicy::PipelineStages; }
// x: m rows of input, w: n rows of weight; out[m, n] row by row.
int CAT(gemm_, NAME)(const void* x, const void* xs, const void* w, const void* ws, void* out, int m, int n, int k, float alpha, int swizzle, int sms, void* work, cudaStream_t s) {
#ifdef SWAP
    const int M = n, N = m; const void *a = w, *as = ws, *b = x, *bs = xs;
#else
    const int M = m, N = n; const void *a = x, *as = xs, *b = w, *bs = ws;
#endif
    using Cfg = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
    auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {M, k, 1}); auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {N, k, 1});
    auto sc = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {M, N, 1}); auto sd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {M, N, 1});
    auto la = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, k, 1)); auto lb = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, k, 1));
    typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, k, 1},
        {(const typename E4::DataType*)a, sa, (const typename E4::DataType*)b, sb, (const typename E4::ScaleFactorType*)as, la, (const typename E4::ScaleFactorType*)bs, lb},
        {{alpha, 0.f}, (const D16*)out, sc, (D16*)out, sd}};
    args.hw_info.sm_count = sms;
    if constexpr (requires { args.scheduler.max_swizzle_size = swizzle; }) { if (swizzle > 0) args.scheduler.max_swizzle_size = swizzle; }
    Gemm gemm; if (gemm.can_implement(args) != cutlass::Status::kSuccess) return 1;
    if (Gemm::get_workspace_size(args) > (1 << 20)) return 2;
    if (gemm.initialize(args, work, s) != cutlass::Status::kSuccess) return 3;
    return gemm.run(s) == cutlass::Status::kSuccess ? 0 : 4;
}
