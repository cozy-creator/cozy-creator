// SPDX-License-Identifier: Apache-2.0
// Windows MSVC C2719-safe CUTLASS 3.x FP8 E4M3 rowwise TMA GEMM (`cozy_int8::COZY_FAMILY::fp8_gemm`).
//
// Root cause solved (#4652):
// CUTLASS `cutlass::device_kernel<Kernel>(const __grid_constant__ typename Kernel::Params params)`
// passes 128-byte-aligned `CUtensorMap` descriptors by value in its generated host stub, triggering
// MSVC `error C2719: formal parameter with requested alignment of 128 won't be aligned` on Win64.
//
// Fix:
// Stage `Kernel::Params` into a statically-allocated, 128-byte-aligned `.global` ring buffer
// (`g_win_fp8_param_ring`) via a tiny value-passing staging kernel (`stage_params_kernel`) taking
// an 8-byte-aligned `MsvcSafeParams<Kernel>` carrier, followed on the same stream by
// `gemm_fp8_tma_windows_kernel<Kernel>(const typename Kernel::Params* params_ptr)`.
// - Host stub: `alignof(MsvcSafeParams<Kernel>) == 8` and `alignof(const Params*) == 8` -> zero C2719.
// - Device TMA alignment: every ring slot is 128-byte aligned in `.global` memory, so every
//   `CUtensorMap` inside `*params_ptr` satisfies the 64-byte hardware alignment requirement.
// - TMA cache coherency: `stage_params_kernel` issues `fence.proxy.tensormap::generic.release.gpu`
//   and `gemm_fp8_tma_windows_kernel` issues `fence.proxy.tensormap::generic.acquire.gpu [addr], 128`
//   across the staged struct before `__syncthreads()` and `op(*params_ptr, smem_buf)`.
// - CUDA Graph safe: `stage_params_kernel` captures `MsvcSafeParams` by value (no host stack ptr).
// - Zero raw CUDA allocations (`cudaMalloc`/`cuMemAlloc`): uses static `__device__` `.bss` storage.

#include <cuda.h>

namespace cozy_int8 {
inline CUresult encode_tiled(CUtensorMap* map, CUtensorMapDataType type, cuuint32_t rank,
                             void* address, const cuuint64_t* dims, const cuuint64_t* strides,
                             const cuuint32_t* box, const cuuint32_t* element_strides,
                             CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
                             CUtensorMapL2promotion promotion, CUtensorMapFloatOOBfill fill) {
    using Fn = decltype(&cuTensorMapEncodeTiled);
    static Fn fn = [] {
        void* found = nullptr;
        cudaDriverEntryPointQueryResult status;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &found, 12000,
                                         cudaEnableDefault, &status);
        return reinterpret_cast<Fn>(found);
    }();
    return fn(map, type, rank, address, dims, strides, box, element_strides, interleave, swizzle,
              promotion, fill);
}
}  // namespace cozy_int8
#define CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL 1
#define cuTensorMapEncodeTiled cozy_int8::encode_tiled

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "export.h"
#include "gemm_int8.h"

namespace cozy_int8::COZY_FAMILY {
namespace {

using namespace cute;
using E4M3 = cutlass::float_e4m3_t;
using Pingpong = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
using Cooperative = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using Basic = cutlass::gemm::KernelTmaWarpSpecialized;

template <typename Schedule>
struct Mainloop {
    using type = Schedule;
};

#ifdef COZY_TCGEN05
using Arch = cutlass::arch::Sm100;
using OneSm = cutlass::gemm::KernelTmaWarpSpecialized1SmSm100;
using TwoSm = cutlass::gemm::KernelTmaWarpSpecialized2SmSm100;
template <typename Schedule>
using EpilogueOf = std::conditional_t<std::is_same_v<Schedule, TwoSm>,
                                      cutlass::epilogue::TmaWarpSpecialized2Sm,
                                      cutlass::epilogue::TmaWarpSpecialized1Sm>;
#else
#ifdef COZY_MMA_SYNC
using Arch = cutlass::arch::Sm120;
#else
using Arch = cutlass::arch::Sm90;
template <>
struct Mainloop<Pingpong> {
    using type = cutlass::gemm::KernelTmaWarpSpecializedPingpongFP8FastAccum;
};
template <>
struct Mainloop<Cooperative> {
    using type = cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8FastAccum;
};
template <>
struct Mainloop<Basic> {
    using type = cutlass::gemm::KernelTmaWarpSpecializedFP8FastAccum;
};
#endif
template <typename Schedule>
using EpilogueOf = std::conditional_t<std::is_same_v<Schedule, Cooperative>,
                                      cutlass::epilogue::TmaWarpSpecializedCooperative,
                                      cutlass::epilogue::TmaWarpSpecialized>;
#endif

// 128-byte-aligned static `.global` ring buffer for staging `Kernel::Params` (zero raw CUDA allocs).
// 256 slots x 2048 B = 512 KiB per device, partitioned into 16 disjoint per-stream slices (16 slots
// per stream) with GPU event-fenced LRU eviction when more than 16 streams share a GPU (ST-8).
constexpr size_t kParamRingSlots = 256;
constexpr size_t kParamSlotBytes = 2048;
constexpr size_t kParamStreamSlices = 16;
constexpr size_t kParamSlotsPerStream = kParamRingSlots / kParamStreamSlices;
static_assert(kParamStreamSlices * kParamSlotsPerStream == kParamRingSlots,
              "Param ring must divide evenly into per-stream slices");
__device__ alignas(128) unsigned char g_win_fp8_param_ring[kParamRingSlots][kParamSlotBytes];

// MSVC-safe by-value parameter carrier (alignof == 8 on host; rounded to 8-byte multiple).
template <typename Kernel>
struct alignas(8) MsvcSafeParams {
    static constexpr size_t kCopyBytes =
        (sizeof(typename Kernel::Params) + sizeof(uint64_t) - 1u) & ~(sizeof(uint64_t) - 1u);
    unsigned char storage[kCopyBytes];
};

// Stage `raw_params` (captured by value for CUDA Graph safety) into a 128-byte-aligned `.global`
// ring slot and release generic writes to the Hopper/Blackwell tensormap proxy.
template <typename Kernel>
__global__ void stage_gemm_params_kernel(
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
void gemm_fp8_tma_windows_kernel(const typename Kernel::Params* __restrict__ params_ptr) {
    extern __shared__ char smem_buf[];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Invalidate stale SM tensormap proxy cache lines for this reused 128-byte-aligned ring slot.
    constexpr size_t kParamsAligned =
        ((sizeof(typename Kernel::Params) + 127u) / 128u) * 128u;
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
        const cudaError_t e = cudaGetSymbolAddress(&sym_base, g_win_fp8_param_ring);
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

using Fn = cudaError_t (*)(const void*, const void*, const float*, const float*, const void*,
                           void*, int64_t, int, int, int, int, cudaStream_t);

template <typename Out, typename Tile, typename Cluster, typename Schedule>
struct WinFp8TmaGemm {
    using XScale = cutlass::epilogue::fusion::Sm90ColBroadcast<0, Tile, float, float,
                                                                Stride<_1, _0, _0>>;
    using WScale = cutlass::epilogue::fusion::Sm90RowBroadcast<0, Tile, float, float,
                                                                Stride<_0, _1, _0>>;
    using Bias = cutlass::epilogue::fusion::Sm90RowBroadcast<0, Tile, Out, Out, Stride<_0, _1, _0>>;
    using Scaled = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, float, float,
                                               cutlass::FloatRoundStyle::round_to_nearest>,
        WScale, cutlass::epilogue::fusion::Sm90AccFetch>;
    using EVT = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::multiply_add, Out, float,
                                               cutlass::FloatRoundStyle::round_to_nearest>,
        XScale, Scaled, Bias>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        Arch, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void,
        cutlass::layout::RowMajor, 16 / sizeof(Out), Out, cutlass::layout::RowMajor,
        16 / sizeof(Out), EpilogueOf<Schedule>, EVT>::CollectiveOp;
    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        Arch, cutlass::arch::OpClassTensorOp, E4M3, cutlass::layout::RowMajor, 16, E4M3,
        cutlass::layout::ColumnMajor, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
            sizeof(typename CollectiveEpilogue::SharedStorage))>,
        typename Mainloop<Schedule>::type>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>,
                                                        CollectiveMainloop, CollectiveEpilogue>;

    static cudaError_t run(const void* q, const void* w, const float* xs, const float* ws,
                           const void* bias, void* out, int64_t ldo, int M, int N, int K, int sms,
                           cudaStream_t s) {
        static_assert(alignof(MsvcSafeParams<Kernel>) <= 8,
                      "MsvcSafeParams must remain <= 8-byte aligned to avoid MSVC C2719");
        static_assert(MsvcSafeParams<Kernel>::kCopyBytes <= kParamSlotBytes,
                      "Kernel::Params exceeds static 128-byte-aligned ring slot capacity");
        static_assert((kParamSlotBytes % 128u) == 0u,
                      "Param ring slot stride must preserve 128-byte TMA alignment");

        static std::atomic<uint64_t> configured{0};
        int device = 0;
        cudaGetDevice(&device);
        const uint64_t bit = uint64_t(1) << (device & 63);
        if (!(configured.load(std::memory_order_relaxed) & bit)) {
            const cudaError_t e = cudaFuncSetAttribute(
                gemm_fp8_tma_windows_kernel<Kernel>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                Kernel::SharedStorageSize);
            if (e != cudaSuccess) return e;
            configured.fetch_or(bit);
        }
        using StrideA = typename Kernel::StrideA;
        using StrideB = typename Kernel::StrideB;
        using StrideD = typename Kernel::StrideD;
        StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, make_shape(M, N, 1));
        cute::get<0>(stride_d) = ldo;
        cute::get<2>(stride_d) = int64_t(M) * ldo;
        typename Kernel::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {M, N, K, 1},
            {static_cast<const E4M3*>(q),
             cutlass::make_cute_packed_stride(StrideA{}, make_shape(M, K, 1)),
             static_cast<const E4M3*>(w),
             cutlass::make_cute_packed_stride(StrideB{}, make_shape(N, K, 1))},
            {{}, nullptr, {}, static_cast<Out*>(out), stride_d}};
        args.epilogue.thread = {{xs}, {{ws}, {}, {}}, {static_cast<const Out*>(bias)}, {}};
        args.hw_info.device_id = device;
        args.hw_info.sm_count = sms;
        if (!Kernel::can_implement(args)) return cudaErrorNotSupported;
        auto params = Kernel::to_underlying_arguments(args, nullptr);

        const bool capturing = stream_is_capturing(s);
        void* raw_slot = nullptr;
        int slice_idx = -1;
        const cudaError_t slot_err = acquire_param_slot(device, s, capturing, &raw_slot, &slice_idx);
        if (slot_err != cudaSuccess) return slot_err;
        auto* d_params = static_cast<typename Kernel::Params*>(raw_slot);

        MsvcSafeParams<Kernel> carrier{};
        std::memcpy(carrier.storage, &params, sizeof(params));
        stage_gemm_params_kernel<Kernel><<<1, 32, 0, s>>>(d_params, carrier);
        const cudaError_t stage_err = cudaGetLastError();
        if (stage_err != cudaSuccess) {
            record_param_slot_done(device, slice_idx, s, capturing);
            return stage_err;
        }

        // Omit PDL (`cudaLaunchAttributeProgrammaticStreamSerialization`) so hardware guarantees
        // `stage_gemm_params_kernel` completes before `gemm_fp8_tma_windows_kernel` reads
        // `d_params`.
        cudaLaunchAttribute attributes[1];
        attributes[0].id = cudaLaunchAttributeClusterDimension;
        attributes[0].val.clusterDim = {
            unsigned(size<0>(Cluster{})), unsigned(size<1>(Cluster{})), 1};
        cudaLaunchConfig_t config{
            Kernel::get_grid_shape(params), Kernel::get_block_shape(),
            size_t(Kernel::SharedStorageSize), s, attributes, 1};
        const cudaError_t launch_err = cudaLaunchKernelEx(
            &config, gemm_fp8_tma_windows_kernel<Kernel>,
            static_cast<const typename Kernel::Params*>(d_params));
        record_param_slot_done(device, slice_idx, s, capturing);
        return launch_err;
    }
};

#ifdef COZY_TCGEN05
template <typename Out>
const Fn kConfigs[3] = {
    &WinFp8TmaGemm<Out, Shape<_256, _256, _128>, Shape<_2, _1, _1>, TwoSm>::run,  // 0
    &WinFp8TmaGemm<Out, Shape<_256, _128, _128>, Shape<_2, _1, _1>, TwoSm>::run,  // 1
    &WinFp8TmaGemm<Out, Shape<_64, _128, _128>, Shape<_1, _1, _1>, OneSm>::run,   // 2
};

int choose(int M, int N, int, int sms) {
    if (M <= 256) return 2;
    const auto filled = [&](int tile_n) {
        const int tiles = ((M + 255) / 256) * ((N + tile_n - 1) / tile_n), pairs = sms / 2;
        return double(tiles) / (double((tiles + pairs - 1) / pairs) * pairs);
    };
    return filled(256) < 0.9 && filled(128) >= filled(256) ? 1 : 0;
}
#elif defined(COZY_WGMMA)
template <typename Out>
const Fn kConfigs[6] = {
    &WinFp8TmaGemm<Out, Shape<_128, _128, _128>, Shape<_2, _1, _1>, Pingpong>::run,     // 0
    &WinFp8TmaGemm<Out, Shape<_64, _128, _128>, Shape<_2, _1, _1>, Pingpong>::run,      // 1
    &WinFp8TmaGemm<Out, Shape<_64, _64, _128>, Shape<_1, _8, _1>, Basic>::run,          // 2
    &WinFp8TmaGemm<Out, Shape<_128, _256, _128>, Shape<_1, _1, _1>, Cooperative>::run,  // 3
    &WinFp8TmaGemm<Out, Shape<_128, _256, _128>, Shape<_2, _1, _1>, Cooperative>::run,  // 4
    &WinFp8TmaGemm<Out, Shape<_128, _128, _128>, Shape<_1, _2, _1>, Pingpong>::run,     // 5
};

int choose(int M, int N, int K, int) {
    if (M <= 64) return 2;
    if (M <= 128) return 1;
    if (M >= 16384) return 4;
    if (K >= 4 * N && K >= 5120) return 3;
    return N >= 2 * K ? 5 : 0;
}
#else
template <typename Out>
const Fn kConfigs[1] = {
    &WinFp8TmaGemm<Out, Shape<_128, _128, _128>, Shape<_1, _1, _1>, Cooperative>::run,  // 0
};

int choose(int, int, int, int) { return 0; }
#endif

template <int Count>
cudaError_t launch(const Fn (&bf16)[Count], const Fn (&fp16)[Count], int config, bool out_half,
                   const void* q, const void* w, const float* xs, const float* ws,
                   const void* bias, void* out, int64_t ldo, int M, int N, int K, int sms,
                   cudaStream_t s) {
    if (config >= Count) return cudaErrorNotSupported;
    return (out_half ? fp16 : bf16)[config](q, w, xs, ws, bias, out, ldo, M, N, K, sms, s);
}

}  // namespace

cudaError_t fp8_gemm(const void* q, const void* w, const float* scales, const float* w_scale,
                     const void* bias, void* out, int64_t ldo, bool out_half, int M, int N, int K,
                     int sms, int config, cudaStream_t stream) {
    return launch(kConfigs<cutlass::bfloat16_t>, kConfigs<cutlass::half_t>,
                  config < 0 ? choose(M, N, K, sms) : config, out_half, q, w, scales, w_scale,
                  bias, out, ldo, M, N, K, sms, stream);
}

}  // namespace cozy_int8::COZY_FAMILY

extern "C" {

STRASSEN_EXPORT int gemm_fp8_tma(
    const void* q,
    const void* w,
    const float* scales,
    const float* w_scale,
    const void* bias,
    void* out,
    int64_t ldo,
    bool out_half,
    int m,
    int n,
    int k,
    int sms,
    int config,
    cudaStream_t stream) {
    return static_cast<int>(cozy_int8::COZY_FAMILY::fp8_gemm(
        q, w, scales, w_scale, bias, out, ldo, out_half, m, n, k, sms, config, stream));
}

}  // extern "C"
