// SPDX-License-Identifier: Apache-2.0
// Native CUTLASS 4.x `sm_120a` FP8 E4M3 rowwise GEMM + Fused Residual/Gate EVT Epilogue (cr-371).
//
// Computes in a SINGLE CUTLASS 4.x TMA warp-specialized cooperative kernel launch:
//   D[m, n] = residual?[m, n]
//           + gate_eff[n] * (scale_a?[m] * scale_b?[n] * (A_fp8[m, k] @ B_fp8[n, k]^T) + bias?[n])
//
// where:
//   - A_fp8: [M, K] row-major FP8 E4M3 (16-byte aligned, K % 16 == 0)
//   - B_fp8: [N, K] row-major FP8 E4M3 (= [K, N] column-major in GEMM, 16-byte aligned)
//   - scale_a: optional [M] FP32 per-row activation scale (nullptr -> scalar 1.0)
//   - scale_b: optional [N] FP32 per-column weight scale (nullptr -> scalar 1.0)
//   - bias: optional [N] BF16/FP16 bias matching output dtype (nullptr -> scalar 0.0)
//   - gate: optional [N] BF16/FP16 gate matching output dtype (nullptr -> scalar 1.0)
//   - tanh_gate: when `gate != nullptr && tanh_gate`, applies `tanh(gate[n])` via single-cycle
//     PTX `tanh.approx.f32` (`cutlass::epilogue::thread::Tanh`) before scaling; when `gate == nullptr`,
//     effective gate is always `1.0` (matching `strassen_fused_tanh_gate_residual_bf16`).
//   - residual: optional [M, N] BF16/FP16 residual tensor (stride `ldr`); when `nullptr`, dispatches
//     a `void`-C specialization so zero TMA source HBM traffic is issued. `out` may safely alias
//     `residual` for in-place residual updates.
//   - Zero PyTorch, zero `cudaMalloc`/`cudaFree`, 100% CUDA Graph safe, caller-provided `varena`
//     workspace (`strassen_cutlass_fp8_gemm_evt_workspace_bytes`).

#include <cuda.h>
#include <cuda_runtime.h>

// Resolve `cuTensorMapEncodeTiled` once via the CUDA 12+ driver entrypoint table so CUTLASS TMA
// descriptor encoding never links libcuda statically. Scoped to a private namespace to avoid any
// symbol collision when linked alongside `gemm_fp8.cu` in the same sidecar `.so`.
namespace strassen_evt_sm120 {
inline CUresult encode_tiled(
    CUtensorMap* map,
    CUtensorMapDataType type,
    cuuint32_t rank,
    void* address,
    const cuuint64_t* dims,
    const cuuint64_t* strides,
    const cuuint32_t* box,
    const cuuint32_t* element_strides,
    CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion promotion,
    CUtensorMapFloatOOBfill fill) {
    using Fn = decltype(&cuTensorMapEncodeTiled);
    static Fn fn = []() -> Fn {
        void* found = nullptr;
        cudaDriverEntryPointQueryResult status{};
        cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &found, 12000, cudaEnableDefault, &status);
        return reinterpret_cast<Fn>(found);
    }();
    if (fn == nullptr) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    return fn(
        map, type, rank, address, dims, strides, box, element_strides, interleave, swizzle,
        promotion, fill);
}
}  // namespace strassen_evt_sm120

#define CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL 1
#define cuTensorMapEncodeTiled strassen_evt_sm120::encode_tiled

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/operations.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

namespace strassen_evt_sm120 {
namespace {

using namespace cute;

using E4M3 = cutlass::float_e4m3_t;
using Arch = cutlass::arch::Sm120;
using Tile = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _1, _1>;
using MainloopSchedule = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecializedCooperative;
constexpr cutlass::FloatRoundStyle RTN = cutlass::FloatRoundStyle::round_to_nearest;

inline int resolve_sm_count(int device, int sms) {
    if (sms > 0) {
        return sms;
    }
    static std::atomic<int> cached_sms[64] = {};
    const int idx = device & 63;
    int count = cached_sms[idx].load(std::memory_order_relaxed);
    if (count <= 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            attr > 0) {
            count = attr;
            cached_sms[idx].store(count, std::memory_order_relaxed);
        } else {
            count = 1;
        }
    }
    return count;
}

#ifdef _MSC_VER
// MSVC Win64 C2719-safe by-value staging carrier for 128-byte-aligned `CUtensorMap` params
// (matches `strassen_win_gemm_fp8.cu`, zero `cudaMalloc`, 100% CUDA Graph safe, partitioned into
// 16 disjoint per-stream slices with GPU event-fenced LRU eviction, ST-8).
constexpr size_t kParamRingSlots = 256;
constexpr size_t kParamSlotBytes = 2048;
constexpr size_t kParamStreamSlices = 16;
constexpr size_t kParamSlotsPerStream = kParamRingSlots / kParamStreamSlices;
static_assert(kParamStreamSlices * kParamSlotsPerStream == kParamRingSlots,
              "Param ring must divide evenly into per-stream slices");
__device__ alignas(128) unsigned char g_evt_sm120_param_ring[kParamRingSlots][kParamSlotBytes];

template <typename Kernel>
struct alignas(8) MsvcSafeParams {
    static constexpr size_t kCopyBytes =
        (sizeof(typename Kernel::Params) + sizeof(uint64_t) - 1u) & ~(sizeof(uint64_t) - 1u);
    unsigned char storage[kCopyBytes];
};

template <typename Kernel>
__global__ void strassen_evt_msvc_stage_params_kernel(
    typename Kernel::Params* __restrict__ dst_global,
    MsvcSafeParams<Kernel> raw_params) {
    auto* dst = reinterpret_cast<uint64_t*>(dst_global);
    const auto* src = reinterpret_cast<const uint64_t*>(raw_params.storage);
    constexpr int kWords = static_cast<int>(MsvcSafeParams<Kernel>::kCopyBytes / sizeof(uint64_t));
    for (int i = static_cast<int>(threadIdx.x); i < kWords; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
    }
#endif
}

template <typename Kernel>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void strassen_evt_msvc_tma_kernel(const typename Kernel::Params* __restrict__ params_ptr) {
    extern __shared__ char smem_buf[];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr size_t kParamsAligned = ((sizeof(typename Kernel::Params) + 127u) / 128u) * 128u;
    const auto* base_bytes = reinterpret_cast<const unsigned char*>(params_ptr);
    for (size_t off = static_cast<size_t>(threadIdx.x) * 128u; off < kParamsAligned;
         off += static_cast<size_t>(blockDim.x) * 128u) {
        const uint64_t addr = reinterpret_cast<uint64_t>(base_bytes + off);
        asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;"
                     :: "l"(addr) : "memory");
    }
    __syncthreads();
#endif
    Kernel op;
    op(*params_ptr, smem_buf);
}

inline bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
           cap_status != cudaStreamCaptureStatusNone;
}

struct StreamParamSlice {
    bool occupied = false;
    cudaStream_t stream = nullptr;
    uint32_t cursor = 0;
    uint64_t last_used = 0;
    cudaEvent_t done_event = nullptr;
};

struct DeviceParamRingState {
    std::mutex mu;
    void* base = nullptr;
    uint64_t tick = 0;
    StreamParamSlice slices[kParamStreamSlices];
};

inline DeviceParamRingState& param_ring_state(int device) {
    static DeviceParamRingState states[64];
    return states[device & 63];
}

inline cudaError_t acquire_param_slot(
    int device,
    cudaStream_t stream,
    bool capturing,
    void** out_slot,
    int* out_slice_idx) {
    auto& ring = param_ring_state(device);
    std::lock_guard<std::mutex> lock(ring.mu);
    if (ring.base == nullptr) {
        void* sym_base = nullptr;
        const cudaError_t e = cudaGetSymbolAddress(&sym_base, g_evt_sm120_param_ring);
        if (e != cudaSuccess) {
            return e;
        }
        ring.base = sym_base;
    }

    int chosen = -1;
    for (int i = 0; i < static_cast<int>(kParamStreamSlices); ++i) {
        if (ring.slices[i].occupied && ring.slices[i].stream == stream) {
            chosen = i;
            break;
        }
    }
    if (chosen < 0) {
        for (int i = 0; i < static_cast<int>(kParamStreamSlices); ++i) {
            if (!ring.slices[i].occupied) {
                chosen = i;
                ring.slices[i].occupied = true;
                ring.slices[i].stream = stream;
                ring.slices[i].cursor = 0;
                break;
            }
        }
    }
    if (chosen < 0) {
        uint64_t best_tick = ~uint64_t{0};
        for (int i = 0; i < static_cast<int>(kParamStreamSlices); ++i) {
            auto& sl = ring.slices[i];
            if (sl.done_event != nullptr && cudaEventQuery(sl.done_event) == cudaSuccess &&
                sl.last_used < best_tick) {
                best_tick = sl.last_used;
                chosen = i;
            }
        }
        if (chosen >= 0) {
            ring.slices[chosen].stream = stream;
            ring.slices[chosen].cursor = 0;
        }
    }
    if (chosen < 0) {
        if (capturing) {
            return cudaErrorNotSupported;
        }
        int lru_with_event = -1;
        uint64_t best_event_tick = ~uint64_t{0};
        int lru_any = 0;
        uint64_t best_any_tick = ~uint64_t{0};
        for (int i = 0; i < static_cast<int>(kParamStreamSlices); ++i) {
            const auto& sl = ring.slices[i];
            if (sl.last_used < best_any_tick) {
                best_any_tick = sl.last_used;
                lru_any = i;
            }
            if (sl.done_event != nullptr && sl.last_used < best_event_tick) {
                best_event_tick = sl.last_used;
                lru_with_event = i;
            }
        }
        if (lru_with_event >= 0) {
            const cudaError_t wait_err =
                cudaStreamWaitEvent(stream, ring.slices[lru_with_event].done_event, 0);
            if (wait_err != cudaSuccess) {
                return wait_err;
            }
            chosen = lru_with_event;
        } else {
            const cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) {
                return sync_err;
            }
            chosen = lru_any;
        }
        ring.slices[chosen].stream = stream;
        ring.slices[chosen].cursor = 0;
    }

    auto& sl = ring.slices[chosen];
    sl.last_used = ++ring.tick;
    const uint32_t local_slot = sl.cursor++ & static_cast<uint32_t>(kParamSlotsPerStream - 1u);
    const size_t global_slot =
        static_cast<size_t>(chosen) * kParamSlotsPerStream + static_cast<size_t>(local_slot);
    *out_slot = static_cast<unsigned char*>(ring.base) + global_slot * kParamSlotBytes;
    *out_slice_idx = chosen;
    return cudaSuccess;
}

inline void record_param_slot_done(int device, int slice_idx, cudaStream_t stream, bool capturing) {
    if (capturing || slice_idx < 0 || slice_idx >= static_cast<int>(kParamStreamSlices)) {
        return;
    }
    auto& ring = param_ring_state(device);
    std::lock_guard<std::mutex> lock(ring.mu);
    auto& sl = ring.slices[slice_idx];
    if (!sl.occupied || sl.stream != stream) {
        return;
    }
    if (sl.done_event == nullptr) {
        (void)cudaEventCreateWithFlags(&sl.done_event, cudaEventDisableTiming);
    }
    if (sl.done_event != nullptr) {
        (void)cudaEventRecord(sl.done_event, stream);
    }
}
#endif

template <typename Out, bool HasResidual, bool TanhGate>
struct Sm120Fp8EvtResGate {
    using ElementC = std::conditional_t<HasResidual, Out, void>;

    // Leaf visitors (all handle nullptr cleanly via `null_default`).
    using XScale = cutlass::epilogue::fusion::Sm90ColBroadcast<
        0, Tile, float, float, Stride<_1, _0, _0>>;
    using WScale = cutlass::epilogue::fusion::Sm90RowBroadcast<
        0, Tile, float, float, Stride<_0, _1, _0>>;
    using Bias = cutlass::epilogue::fusion::Sm90RowBroadcast<
        0, Tile, Out, float, Stride<_0, _1, _0>>;
    using GateRaw = cutlass::epilogue::fusion::Sm90RowBroadcast<
        0, Tile, Out, float, Stride<_0, _1, _0>>;

    // Step 1: `scale_b[n] * acc[m, n]` (FP32)
    using ScaledB = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, float, float, RTN>,
        WScale,
        cutlass::epilogue::fusion::Sm90AccFetch>;

    // Step 2: `proj[m, n] = scale_a[m] * (scale_b[n] * acc[m, n]) + bias[n]` (FP32)
    using Proj = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::multiply_add, float, float, RTN>,
        XScale,
        ScaledB,
        Bias>;

    // Step 3: `gate_eff[n] = tanh(gate[n])` or `gate[n]` (or `1.0f` when `gate == nullptr`)
    using GateTanh = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::epilogue::thread::Tanh, float, float, RTN>,
        GateRaw>;
    using GateNode = std::conditional_t<TanhGate, GateTanh, GateRaw>;

    // Step 4: `D[m, n] = Out(gate_eff[n] * proj[m, n] + residual[m, n])` (or without residual)
    using EvtWithRes = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::multiply_add, Out, float, RTN>,
        GateNode,
        Proj,
        cutlass::epilogue::fusion::Sm90SrcFetch<Out>>;
    using EvtNoRes = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, Out, float, RTN>,
        GateNode,
        Proj>;
    using EVT = std::conditional_t<HasResidual, EvtWithRes, EvtNoRes>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        Arch,
        cutlass::arch::OpClassTensorOp,
        Tile,
        Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto,
        float,
        float,
        ElementC,
        cutlass::layout::RowMajor,
        static_cast<int>(16 / sizeof(Out)),
        Out,
        cutlass::layout::RowMajor,
        static_cast<int>(16 / sizeof(Out)),
        EpilogueSchedule,
        EVT>::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        Arch,
        cutlass::arch::OpClassTensorOp,
        E4M3,
        cutlass::layout::RowMajor,
        16,
        E4M3,
        cutlass::layout::ColumnMajor,
        16,
        float,
        Tile,
        Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        MainloopSchedule>::CollectiveOp;

    using Kernel = cutlass::gemm::kernel::GemmUniversal<
        Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static typename Kernel::Arguments build_args(
        const void* a_fp8,
        const void* b_fp8,
        const float* scale_a,
        const float* scale_b,
        const void* bias,
        const void* gate,
        const void* residual,
        void* out,
        int64_t ldr,
        int64_t ldo,
        int M,
        int N,
        int K,
        int device,
        int sms) {
        using StrideA = typename Kernel::StrideA;
        using StrideB = typename Kernel::StrideB;
        using StrideD = typename Kernel::StrideD;

        StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, make_shape(M, K, 1));
        StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, make_shape(N, K, 1));
        StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, make_shape(M, N, 1));
        cute::get<0>(stride_d) = ldo;
        cute::get<2>(stride_d) = static_cast<int64_t>(M) * ldo;

        typename Kernel::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {M, N, K, 1},
            {static_cast<const E4M3*>(a_fp8), stride_a, static_cast<const E4M3*>(b_fp8), stride_b},
            {{}, nullptr, {}, static_cast<Out*>(out), stride_d}};

        if constexpr (HasResidual) {
            using StrideC = typename Kernel::StrideC;
            StrideC stride_c = cutlass::make_cute_packed_stride(StrideC{}, make_shape(M, N, 1));
            cute::get<0>(stride_c) = ldr;
            cute::get<2>(stride_c) = static_cast<int64_t>(M) * ldr;
            args.epilogue.ptr_C = static_cast<const Out*>(residual);
            args.epilogue.dC = stride_c;
        } else {
            (void)residual;
            (void)ldr;
        }

        typename XScale::Arguments xscale_args{scale_a, 1.0f, {}};
        typename WScale::Arguments wscale_args{scale_b, 1.0f, {}};
        typename Bias::Arguments bias_args{static_cast<const Out*>(bias), Out(0.0f), {}};
        typename GateRaw::Arguments gate_raw_args{static_cast<const Out*>(gate), Out(1.0f), {}};

        typename ScaledB::Arguments scaled_b_args{wscale_args, {}, {}};
        typename Proj::Arguments proj_args{xscale_args, scaled_b_args, bias_args, {}};

        if constexpr (TanhGate) {
            typename GateTanh::Arguments gate_tanh_args{gate_raw_args, {}};
            if constexpr (HasResidual) {
                args.epilogue.thread = typename EVT::Arguments{gate_tanh_args, proj_args, {}, {}};
            } else {
                args.epilogue.thread = typename EVT::Arguments{gate_tanh_args, proj_args, {}};
            }
        } else {
            if constexpr (HasResidual) {
                args.epilogue.thread = typename EVT::Arguments{gate_raw_args, proj_args, {}, {}};
            } else {
                args.epilogue.thread = typename EVT::Arguments{gate_raw_args, proj_args, {}};
            }
        }

        args.hw_info.device_id = device;
        args.hw_info.sm_count = sms;
        return args;
    }

    static size_t workspace_bytes(int M, int N, int K) {
        int device = 0;
        cudaGetDevice(&device);
        const int sms = resolve_sm_count(device, 0);
        auto args = build_args(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            static_cast<int64_t>(N), static_cast<int64_t>(N), M, N, K, device, sms);
        const size_t raw = Gemm::get_workspace_size(args);
        return (raw + 255u) & ~size_t{255u};
    }

    static cudaError_t run(
        const void* a_fp8,
        const void* b_fp8,
        const float* scale_a,
        const float* scale_b,
        const void* bias,
        const void* gate,
        const void* residual,
        void* out,
        int64_t ldr,
        int64_t ldo,
        int M,
        int N,
        int K,
        int sms,
        void* workspace,
        size_t workspace_bytes_avail,
        cudaStream_t stream) {
        int device = 0;
        const cudaError_t dev_err = cudaGetDevice(&device);
        if (dev_err != cudaSuccess) {
            return dev_err;
        }
        const int resolved_sms = resolve_sm_count(device, sms);
        auto args = build_args(
            a_fp8, b_fp8, scale_a, scale_b, bias, gate, residual, out, ldr, ldo, M, N, K,
            device, resolved_sms);

        if (!Kernel::can_implement(args)) {
            return cudaErrorNotSupported;
        }

        const size_t needed = Gemm::get_workspace_size(args);
        if (needed > 0) {
            if (workspace == nullptr || workspace_bytes_avail < needed) {
                return cudaErrorInvalidValue;
            }
            const cutlass::Status init_st = Kernel::initialize_workspace(args, workspace, stream);
            if (init_st != cutlass::Status::kSuccess) {
                return cudaErrorUnknown;
            }
        }

        auto params = Kernel::to_underlying_arguments(args, workspace);

#ifdef _MSC_VER
        static_assert(
            alignof(MsvcSafeParams<Kernel>) <= 8,
            "MsvcSafeParams must remain <= 8-byte aligned to avoid MSVC C2719");
        static_assert(
            MsvcSafeParams<Kernel>::kCopyBytes <= kParamSlotBytes,
            "Kernel::Params exceeds static 128-byte-aligned ring slot capacity");
        static_assert(
            (kParamSlotBytes % 128u) == 0u,
            "Param ring slot stride must preserve 128-byte TMA alignment");

        static std::atomic<uint64_t> configured{0};
        const uint64_t bit = uint64_t{1} << (device & 63);
        if (!(configured.load(std::memory_order_relaxed) & bit)) {
            const cudaError_t e = cudaFuncSetAttribute(
                strassen_evt_msvc_tma_kernel<Kernel>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                Kernel::SharedStorageSize);
            if (e != cudaSuccess) {
                return e;
            }
            configured.fetch_or(bit, std::memory_order_relaxed);
        }

        const bool capturing = stream_is_capturing(stream);
        void* raw_slot = nullptr;
        int slice_idx = -1;
        const cudaError_t slot_err =
            acquire_param_slot(device, stream, capturing, &raw_slot, &slice_idx);
        if (slot_err != cudaSuccess) {
            return slot_err;
        }
        auto* d_params = static_cast<typename Kernel::Params*>(raw_slot);

        MsvcSafeParams<Kernel> carrier{};
        std::memcpy(carrier.storage, &params, sizeof(params));
        strassen_evt_msvc_stage_params_kernel<Kernel><<<1, 32, 0, stream>>>(d_params, carrier);
        const cudaError_t stage_err = cudaGetLastError();
        if (stage_err != cudaSuccess) {
            record_param_slot_done(device, slice_idx, stream, capturing);
            return stage_err;
        }

        cudaLaunchAttribute attributes[1];
        attributes[0].id = cudaLaunchAttributeClusterDimension;
        attributes[0].val.clusterDim = {
            unsigned(size<0>(Cluster{})), unsigned(size<1>(Cluster{})), 1};
        cudaLaunchConfig_t config{
            Kernel::get_grid_shape(params),
            Kernel::get_block_shape(),
            size_t(Kernel::SharedStorageSize),
            stream,
            attributes,
            1};
        const cudaError_t launch_err = cudaLaunchKernelEx(
            &config,
            strassen_evt_msvc_tma_kernel<Kernel>,
            static_cast<const typename Kernel::Params*>(d_params));
        record_param_slot_done(device, slice_idx, stream, capturing);
        return launch_err;
#else
        static std::atomic<uint64_t> configured{0};
        const uint64_t bit = uint64_t{1} << (device & 63);
        if (!(configured.load(std::memory_order_relaxed) & bit)) {
            const cudaError_t e = cudaFuncSetAttribute(
                cutlass::device_kernel<Kernel>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                Kernel::SharedStorageSize);
            if (e != cudaSuccess) {
                return e;
            }
            configured.fetch_or(bit, std::memory_order_relaxed);
        }

        cudaLaunchAttribute attributes[2];
        attributes[0].id = cudaLaunchAttributeClusterDimension;
        attributes[0].val.clusterDim = {
            unsigned(size<0>(Cluster{})), unsigned(size<1>(Cluster{})), 1};
        attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[1].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config{
            Kernel::get_grid_shape(params),
            Kernel::get_block_shape(),
            size_t(Kernel::SharedStorageSize),
            stream,
            attributes,
            2};
        return cudaLaunchKernelEx(&config, cutlass::device_kernel<Kernel>, params);
#endif
    }
};

template <typename Out>
cudaError_t dispatch_evt_for_dtype(
    const void* a_fp8,
    const void* b_fp8,
    const float* scale_a,
    const float* scale_b,
    const void* bias,
    const void* gate,
    const void* residual,
    void* out,
    int64_t ldr,
    int64_t ldo,
    bool tanh_gate,
    int m,
    int n,
    int k,
    int sms,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    // When `gate == nullptr`, effective gate is always scalar `1.0` (never `tanh(1.0)`),
    // matching `strassen_fused_tanh_gate_residual_bf16`.
    const bool use_tanh = (gate != nullptr) && tanh_gate;
    const bool has_res = (residual != nullptr);

    if (has_res) {
        if (use_tanh) {
            return Sm120Fp8EvtResGate<Out, true, true>::run(
                a_fp8, b_fp8, scale_a, scale_b, bias, gate, residual, out, ldr, ldo,
                m, n, k, sms, workspace, workspace_bytes, stream);
        }
        return Sm120Fp8EvtResGate<Out, true, false>::run(
            a_fp8, b_fp8, scale_a, scale_b, bias, gate, residual, out, ldr, ldo,
            m, n, k, sms, workspace, workspace_bytes, stream);
    }
    if (use_tanh) {
        return Sm120Fp8EvtResGate<Out, false, true>::run(
            a_fp8, b_fp8, scale_a, scale_b, bias, gate, residual, out, ldr, ldo,
            m, n, k, sms, workspace, workspace_bytes, stream);
    }
    return Sm120Fp8EvtResGate<Out, false, false>::run(
        a_fp8, b_fp8, scale_a, scale_b, bias, gate, residual, out, ldr, ldo,
        m, n, k, sms, workspace, workspace_bytes, stream);
}

template <typename Out>
size_t dispatch_workspace_for_dtype(int m, int n, int k, bool has_residual, bool tanh_gate) {
    if (has_residual) {
        return tanh_gate ? Sm120Fp8EvtResGate<Out, true, true>::workspace_bytes(m, n, k)
                         : Sm120Fp8EvtResGate<Out, true, false>::workspace_bytes(m, n, k);
    }
    return tanh_gate ? Sm120Fp8EvtResGate<Out, false, true>::workspace_bytes(m, n, k)
                     : Sm120Fp8EvtResGate<Out, false, false>::workspace_bytes(m, n, k);
}

}  // namespace
}  // namespace strassen_evt_sm120

extern "C" {

STRASSEN_EXPORT int strassen_cutlass_fp8_gemm_evt_workspace_bytes(
    int m,
    int n,
    int k,
    bool out_half,
    bool has_residual,
    bool tanh_gate,
    size_t* out_bytes) {
    if (out_bytes == nullptr || m < 0 || n < 0 || k < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0 || n == 0 || k == 0) {
        *out_bytes = 0;
        return static_cast<int>(cudaSuccess);
    }
    try {
        *out_bytes = out_half
            ? strassen_evt_sm120::dispatch_workspace_for_dtype<cutlass::half_t>(
                  m, n, k, has_residual, tanh_gate)
            : strassen_evt_sm120::dispatch_workspace_for_dtype<cutlass::bfloat16_t>(
                  m, n, k, has_residual, tanh_gate);
        return static_cast<int>(cudaSuccess);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

STRASSEN_EXPORT int strassen_cutlass_fp8_gemm_evt_res_gate_sm120(
    const void* a_fp8,
    const void* b_fp8,
    const float* scale_a,
    const float* scale_b,
    const void* bias,
    const void* gate,
    const void* residual,
    void* out,
    int64_t ldr,
    int64_t ldo,
    bool out_half,
    bool tanh_gate,
    int m,
    int n,
    int k,
    int sms,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (m < 0 || n < 0 || k < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0 || n == 0 || k == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (a_fp8 == nullptr || b_fp8 == nullptr || out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t eff_ldo = (ldo <= 0) ? static_cast<int64_t>(n) : ldo;
    const int64_t eff_ldr = (ldr <= 0) ? eff_ldo : ldr;
    if (eff_ldo < static_cast<int64_t>(n) ||
        (residual != nullptr && eff_ldr < static_cast<int64_t>(n))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    // Enforce TMA 16-byte contiguous alignment preconditions up front.
    if ((k & 15) != 0 || (n & 7) != 0 || (eff_ldo & 7) != 0 ||
        (residual != nullptr && (eff_ldr & 7) != 0)) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(a_fp8)
        | reinterpret_cast<uintptr_t>(b_fp8)
        | reinterpret_cast<uintptr_t>(out)
        | (residual != nullptr ? reinterpret_cast<uintptr_t>(residual) : uintptr_t{0});
    if ((ptr_align & 15u) != 0u) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    try {
        const cudaError_t err = out_half
            ? strassen_evt_sm120::dispatch_evt_for_dtype<cutlass::half_t>(
                  a_fp8, b_fp8, scale_a, scale_b, bias, gate, residual, out, eff_ldr, eff_ldo,
                  tanh_gate, m, n, k, sms, workspace, workspace_bytes, stream)
            : strassen_evt_sm120::dispatch_evt_for_dtype<cutlass::bfloat16_t>(
                  a_fp8, b_fp8, scale_a, scale_b, bias, gate, residual, out, eff_ldr, eff_ldo,
                  tanh_gate, m, n, k, sms, workspace, workspace_bytes, stream);
        return static_cast<int>(err);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

}  // extern "C"
