// SPDX-License-Identifier: Apache-2.0
// Native CUTLASS v4.9.0 Datacenter Blackwell (`sm_100a`/`sm_103a`, B200/B300) `tcgen05`
// block-scaled NVFP4 GEMM (`strassen_nvfp4_sm100_gemm`), with zero raw CUDA allocations,
// zero host synchronization, zero runtime env-var gates, and 100% CUDA Graph capture safety.
//
// Architecture & CUTLASS v4.9.0 mapping (verified verbatim against
// `examples/72_blackwell_narrow_precision_gemm/72a_blackwell_nvfp4_bf16_gemm.cu`,
// `include/cutlass/detail/sm100_blockscaled_layout.hpp`, and
// `include/cutlass/gemm/dispatch_policy.hpp`):
//   1. Caller supplies a `varena`-backed scratch workspace sized via
//      `strassen_nvfp4_sm100_workspace_bytes(m, n, k, &out_bytes)`.
//   2. Fused dynamic activation quantizer (`nvfp4_sm100_quant_swizzle_a_kernel`):
//      Converts BF16/FP16 `x [M, K]` -> packed `low_first` E2M1 `a_q [M, K / 2]` +
//      pre-swizzled `128x4` UE4M3 scale factors `sfa` matching
//      `Sm1xxBlkScaledConfig::SfAtom` (`Shape<Shape<_32, _4>, Shape<_16, _4>>`,
//      `Stride<Stride<_16, _4>, Stride<_0, _1>>`, tiled with `Step<_2, _1, _3>`),
//      zero-padding tail rows/cols beyond `(M, K / 16)`.
//   3. Weight scale-factor `128x4` swizzle helper (`nvfp4_sm100_swizzle_scales_kernel`):
//      Converts linear `w_scale [N, K / 16]` -> `Sm1xxBlkScaledConfig::SfAtom` `sfb`
//      in workspace (or skipped with zero overhead when `w_scale_preswizzled == true`
//      after one-time load-time caching via `strassen_nvfp4_sm100_swizzle_scales`).
//   4. CUTLASS v4.9.0 `sm_100a` 1SM warp-specialized block-scaled `tcgen05` GEMM
//      (`cutlass::gemm::KernelTmaWarpSpecialized1SmNvf4Sm100` ->
//      `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X`,
//      `MmaTileShape = 128x128x256`, `ClusterShape = 1x1x1`, `ElementC = void`)
//      with fused EVT epilogue:
//        `D[m, n] = Out(w_scale_2[0] * acc[m, n] + bias?[n])`
//      reading `w_scale_2` directly from device memory (`Sm90ScalarBroadcast`) and
//      optional `bias[n]` (`Sm90RowBroadcast` with `nullptr -> 0.0`).
//
// Build policy:
//   - On `sm_100a`/`sm_103a` with `CUTLASS_DIR` (`-DSTRASSEN_NVFP4_SM100_ENABLE` or
//     standalone compile with CUTLASS headers on include path): compiles full CUTLASS
//     v4.9.0 `tcgen05` implementation.
//   - On all other SMs (`sm_80`/`86`/`89`/`90`/`120`/`121`) or builds without CUTLASS
//     (`-DSTRASSEN_NVFP4_SM100_STUB`): compiles a tiny zero-spill `cudaErrorNotSupported`
//     C-ABI stub with zero CUTLASS header dependencies.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define STRASSEN_EXPORT __declspec(dllexport)
#else
#define STRASSEN_EXPORT __attribute__((visibility("default")))
#endif

#if !defined(STRASSEN_NVFP4_SM100_STUB) &&                                           \
    (defined(STRASSEN_NVFP4_SM100_ENABLE) ||                                         \
     (defined(__has_include) && __has_include(<cutlass/cutlass.h>)))
#define STRASSEN_NVFP4_SM100_HAS_CUTLASS 1
#else
#define STRASSEN_NVFP4_SM100_HAS_CUTLASS 0
#endif

#if STRASSEN_NVFP4_SM100_HAS_CUTLASS

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

// Resolve `cuTensorMapEncodeTiled` once via the CUDA 12+ driver entrypoint table so CUTLASS TMA
// descriptor encoding never links libcuda statically. Scoped to a private namespace to prevent
// symbol collisions when linked alongside other CUTLASS TUs in the same sidecar `.so`.
namespace strassen_nvfp4_sm100 {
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
}  // namespace strassen_nvfp4_sm100

#define CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL 1
#define cuTensorMapEncodeTiled strassen_nvfp4_sm100::encode_tiled

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/dispatch_policy.hpp>
#include <cutlass/epilogue/fusion/operations.hpp>
#include <cutlass/epilogue/fusion/sm100_callbacks_tma_warpspecialized.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/util/packed_stride.hpp>

#include <atomic>
#include <cstring>

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

namespace strassen_nvfp4_sm100 {
namespace {

using namespace cute;

constexpr size_t kWorkspaceAlign = 256u;
constexpr float kUe4m3ScaleFloor = 0.001953125f;  // 2^-9 (smallest UE4M3 subnormal)

constexpr size_t align_up(size_t n, size_t align) {
    return (n + align - 1u) & ~(align - 1u);
}

inline size_t swizzled_sf_bytes_raw(int rows, int k) {
    // Matches `cutlass::detail::Sm1xxBlockScaledConfig<16>::tile_atom_to_shape_SFA/B`:
    //   `SfAtom` covers 128 rows x 4 scale blocks (64 K-elements) = 512 bytes.
    const size_t mn_tiles = static_cast<size_t>((rows + 127) / 128);
    const size_t k_blocks = static_cast<size_t>(k / 16);
    const size_t k_tiles = (k_blocks + 3u) / 4u;
    return mn_tiles * k_tiles * 512u;
}

inline int resolve_sm_count(int device) {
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

template <bool IsHalf>
__device__ __forceinline__ float2 raw32_to_float2(uint32_t v) {
    if constexpr (IsHalf) {
        return __half22float2(*reinterpret_cast<const __half2*>(&v));
    } else {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    }
}

__device__ __forceinline__ uint32_t e2m1_code_sw(float q) {
    // IEEE round-to-nearest-even to E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign.
    const float a = fabsf(q);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f) +
                       static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f) +
                       static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f) +
                       static_cast<uint32_t>(a > 5.0f);
    return (q < 0.0f) ? (c | 8u) : c;
}

// Pack 8 scaled FP32 values into 1 uint32_t of `low_first` E2M1 nibbles (v[0] in bits 0..3,
// v[1] in bits 4..7, ..., v[7] in bits 28..31). On `sm_100a`/`sm_103a`, emits CUTLASS's
// chained `cvt.rn.satfinite.e2m1x2.f32` + `mov.b32 {byte0..byte3}` F2FP idiom.
__device__ __forceinline__ uint32_t pack_e2m1_x8(const float* v) {
#if defined(__CUDA_ARCH__) &&                                                        \
    (defined(CUTLASS_E2M1_HW_ENCODE) ||                                              \
     (__CUDA_ARCH__ == 1000 && defined(__CUDA_ARCH_FEAT_SM100_ALL)) ||               \
     (__CUDA_ARCH__ == 1030 && defined(__CUDA_ARCH_FEAT_SM103_ALL)))
    uint32_t bits;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}"
        : "=r"(bits)
        : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]),
          "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
    return bits;
#else
    return e2m1_code_sw(v[0]) | (e2m1_code_sw(v[1]) << 4u) |
           (e2m1_code_sw(v[2]) << 8u) | (e2m1_code_sw(v[3]) << 12u) |
           (e2m1_code_sw(v[4]) << 16u) | (e2m1_code_sw(v[5]) << 20u) |
           (e2m1_code_sw(v[6]) << 24u) | (e2m1_code_sw(v[7]) << 28u);
#endif
}

__device__ __forceinline__ uint4 load_unaligned_16b_zero_pad(
    const uint8_t* base,
    int avail_bytes) {
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    const int count = avail_bytes < 16 ? avail_bytes : 16;
    for (int i = 0; i < count; ++i) {
        words[i >> 2] |= static_cast<uint32_t>(__ldg(base + i)) << ((i & 3) * 8);
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
}

// ============================================================================
// 1. Fused Dynamic Activation Quantizer + 128x4 `SfAtom` Swizzle Kernel
//    Grid: (k_tiles = ceil_div(K / 16, 4), m_tiles = ceil_div(M, 128), 1)
//    Block: 128 threads (4 warps).
//    - 4 consecutive lanes process 4 consecutive group-16 blocks (64 BF16/FP16
//      elements = 128 contiguous bytes = 1 full L2 cache line) of one row.
//    - Writes coalesced `uint2` (8 bytes = 16 E2M1 nibbles) per lane into `a_q`.
//    - Packs 4 UE4M3 scale bytes into 1 `uint32_t` via warp shuffle, stages in
//      512B SMEM at `smem_sf[r0 * 4 + r1]`, then writes all 512 bytes of the
//      `Sm1xxBlkScaledConfig::SfAtom` tile in one coalesced 128-thread store.
//    - Padded tail positions (`gm >= m` or `kb >= k_blocks`) write `0` to `sfa`.
// ============================================================================
template <bool XHalf>
__global__ void __launch_bounds__(128, 4) nvfp4_sm100_quant_swizzle_a_kernel(
    const void* __restrict__ x,
    uint8_t* __restrict__ a_q,
    uint8_t* __restrict__ sfa,
    int m,
    int k,
    int k_blocks,
    int k_tiles,
    bool x_aligned16) {
    __shared__ uint32_t smem_sf[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int lane_group = lane & ~3;
    const int r0 = tid >> 2;  // 0..31 (row mod 32)
    const int kc = tid & 3;   // 0..3  (scale col mod 4)

    const int tile_k = static_cast<int>(blockIdx.x);
    const int tile_m = static_cast<int>(blockIdx.y);
    const int kb = tile_k * 4 + kc;
    const int gk = kb << 4;
    const int half_k = k >> 1;

#pragma unroll
    for (int r1 = 0; r1 < 4; ++r1) {
        const int gm = tile_m * 128 + (r1 << 5) + r0;
        uint8_t s8 = 0u;

        if (gm < m && kb < k_blocks) {
            const uint8_t* src = static_cast<const uint8_t*>(x) +
                (static_cast<int64_t>(gm) * k + gk) * 2;
            uint4 raw0;
            uint4 raw1;
            if (x_aligned16) {
                const uint4* p = reinterpret_cast<const uint4*>(src);
                raw0 = __ldg(p);
                raw1 = __ldg(p + 1);
            } else {
                raw0 = load_unaligned_16b_zero_pad(src, 16);
                raw1 = load_unaligned_16b_zero_pad(src + 16, 16);
            }

            float v[16];
            const float2 f0 = raw32_to_float2<XHalf>(raw0.x);
            const float2 f1 = raw32_to_float2<XHalf>(raw0.y);
            const float2 f2 = raw32_to_float2<XHalf>(raw0.z);
            const float2 f3 = raw32_to_float2<XHalf>(raw0.w);
            const float2 f4 = raw32_to_float2<XHalf>(raw1.x);
            const float2 f5 = raw32_to_float2<XHalf>(raw1.y);
            const float2 f6 = raw32_to_float2<XHalf>(raw1.z);
            const float2 f7 = raw32_to_float2<XHalf>(raw1.w);
            v[0] = f0.x;  v[1] = f0.y;  v[2] = f1.x;  v[3] = f1.y;
            v[4] = f2.x;  v[5] = f2.y;  v[6] = f3.x;  v[7] = f3.y;
            v[8] = f4.x;  v[9] = f4.y;  v[10] = f5.x; v[11] = f5.y;
            v[12] = f6.x; v[13] = f6.y; v[14] = f7.x; v[15] = f7.y;

            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                amax = fmaxf(amax, fabsf(v[i]));
            }

            uint2 q_packed = make_uint2(0u, 0u);
            if (amax > 0.0f) {
                const float s = fminf(fmaxf(amax * (1.0f / 6.0f), kUe4m3ScaleFloor), 448.0f);
                const __nv_fp8_storage_t s_fp8 =
                    __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
                s8 = static_cast<uint8_t>(s_fp8);
                const float s_q =
                    __half2float(__half(__nv_cvt_fp8_to_halfraw(s_fp8, __NV_E4M3)));
                const float inv_s = __frcp_rn(s_q);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    v[i] *= inv_s;
                }
                q_packed.x = pack_e2m1_x8(&v[0]);
                q_packed.y = pack_e2m1_x8(&v[8]);
            }

            // `a_q` is 256B aligned and `half_k = K/2` is 16B-aligned (`K % 32 == 0`),
            // so `a_q + gm * half_k + kb * 8` is always 8-byte aligned.
            uint8_t* dst_q = a_q + static_cast<int64_t>(gm) * half_k + (static_cast<int64_t>(kb) << 3);
            *reinterpret_cast<uint2*>(dst_q) = q_packed;
        }

        const uint32_t s_u32 = static_cast<uint32_t>(s8);
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, s_u32, lane_group | 0);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, s_u32, lane_group | 1);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, s_u32, lane_group | 2);
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, s_u32, lane_group | 3);
        if (kc == 0) {
            smem_sf[r0 * 4 + r1] = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
        }
    }

    __syncthreads();
    const int64_t atom_idx = static_cast<int64_t>(tile_m) * k_tiles + tile_k;
    uint32_t* dst_atom = reinterpret_cast<uint32_t*>(sfa + (atom_idx << 9));
    dst_atom[tid] = smem_sf[tid];
}

// ============================================================================
// 2. Weight Scale-Factor `128x4` `SfAtom` Swizzle Kernel
//    Converts linear UE4M3 `[rows, K / 16]` -> `Sm1xxBlkScaledConfig::SfAtom`
//    with zero-padded tail rows/columns.
// ============================================================================
__global__ void __launch_bounds__(128, 4) nvfp4_sm100_swizzle_scales_kernel(
    const uint8_t* __restrict__ src_linear,
    uint8_t* __restrict__ dst_swizzled,
    int rows,
    int k_blocks,
    int k_tiles,
    bool aligned4) {
    __shared__ uint32_t smem_sf[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int tile_k = static_cast<int>(blockIdx.x);
    const int tile_r = static_cast<int>(blockIdx.y);
    const int row = tile_r * 128 + tid;
    const int kb0 = tile_k * 4;

    uint32_t packed = 0u;
    if (row < rows && kb0 < k_blocks) {
        const uint8_t* row_ptr = src_linear + static_cast<int64_t>(row) * k_blocks + kb0;
        if (aligned4 && (kb0 + 4 <= k_blocks)) {
            packed = __ldg(reinterpret_cast<const uint32_t*>(row_ptr));
        } else {
            const int avail = k_blocks - kb0;
            const int count = avail < 4 ? avail : 4;
            for (int i = 0; i < count; ++i) {
                packed |= static_cast<uint32_t>(__ldg(row_ptr + i)) << (i * 8);
            }
        }
    }

    const int r0 = tid & 31;
    const int r1 = tid >> 5;
    smem_sf[r0 * 4 + r1] = packed;
    __syncthreads();

    const int64_t atom_idx = static_cast<int64_t>(tile_r) * k_tiles + tile_k;
    uint32_t* dst_atom = reinterpret_cast<uint32_t*>(dst_swizzled + (atom_idx << 9));
    dst_atom[tid] = smem_sf[tid];
}

#ifdef _MSC_VER
// MSVC Win64 C2719-safe by-value staging carrier for 128-byte-aligned `CUtensorMap` params
// (matches `strassen_win_gemm_fp8.cu`, zero raw allocations, 100% CUDA Graph safe).
constexpr size_t kParamRingSlots = 256;
constexpr size_t kParamSlotBytes = 4096;
__device__ alignas(128) unsigned char g_nvfp4_sm100_param_ring[kParamRingSlots][kParamSlotBytes];

template <typename Kernel>
struct alignas(8) MsvcSafeParams {
    static constexpr size_t kCopyBytes =
        (sizeof(typename Kernel::Params) + sizeof(uint64_t) - 1u) & ~(sizeof(uint64_t) - 1u);
    unsigned char storage[kCopyBytes];
};

template <typename Kernel>
__global__ void strassen_nvfp4_sm100_msvc_stage_params_kernel(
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
void strassen_nvfp4_sm100_msvc_tma_kernel(const typename Kernel::Params* __restrict__ params_ptr) {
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

inline cudaError_t acquire_param_slot(int device, void** out_slot) {
    static std::atomic<void*> ring_bases[64] = {};
    static std::atomic<uint32_t> ring_cursors[64] = {};
    const int dev_idx = device & 63;
    void* base = ring_bases[dev_idx].load(std::memory_order_acquire);
    if (base == nullptr) {
        const cudaError_t e = cudaGetSymbolAddress(&base, g_nvfp4_sm100_param_ring);
        if (e != cudaSuccess) {
            return e;
        }
        ring_bases[dev_idx].store(base, std::memory_order_release);
    }
    const uint32_t slot =
        ring_cursors[dev_idx].fetch_add(1u, std::memory_order_relaxed) &
        static_cast<uint32_t>(kParamRingSlots - 1u);
    *out_slot = static_cast<unsigned char*>(base) + static_cast<size_t>(slot) * kParamSlotBytes;
    return cudaSuccess;
}
#endif

// ============================================================================
// 3. CUTLASS v4.9.0 `sm_100a` `tcgen05` 1SM Block-Scaled NVFP4 GEMM
//    - Mainloop: `KernelTmaWarpSpecialized1SmNvf4Sm100` (`cta_group::1`)
//    - Tile: `128 x 128 x 256`, Cluster: `1 x 1 x 1`
//    - Epilogue: `TmaWarpSpecialized1Sm` + `Sm90EVT`:
//        `D[m, n] = Out(w_scale_2[0] * acc[m, n] + bias?[n])` (`ElementC = void`)
// ============================================================================
template <typename Out>
struct Sm100Nvfp4Gemm {
    using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using LayoutATag = cutlass::layout::RowMajor;
    static constexpr int AlignmentA = 32;

    using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using LayoutBTag = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentB = 32;

    using ElementC = void;
    using LayoutCTag = cutlass::layout::RowMajor;
    static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<Out>::value;

    using ElementD = Out;
    using LayoutDTag = cutlass::layout::RowMajor;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<Out>::value;

    using ElementAccumulator = float;
    using ElementCompute = float;
    using ArchTag = cutlass::arch::Sm100;
    using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;

    using MmaTileShape = cute::Shape<cute::_128, cute::_128, cute::_256>;
    using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;

    static constexpr cutlass::FloatRoundStyle kRound = cutlass::FloatRoundStyle::round_to_nearest;

    // Fused EVT: `Out(w_scale_2[0] * acc[m, n] + bias?[n])` with zero host sync and zero C traffic.
    using AlphaScale = cutlass::epilogue::fusion::Sm90ScalarBroadcast<
        float,
        cute::Stride<cute::_0, cute::_0, cute::_0>>;
    using BiasRow = cutlass::epilogue::fusion::Sm90RowBroadcast<
        0,
        MmaTileShape,
        Out,
        float,
        cute::Stride<cute::_0, cute::_1, cute::_0>,
        1,
        true>;
    using EVT = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<cutlass::multiply_add, Out, float, kRound>,
        AlphaScale,
        cutlass::epilogue::fusion::Sm90AccFetch,
        BiasRow>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        ArchTag,
        OperatorClass,
        MmaTileShape,
        ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator,
        ElementCompute,
        ElementC,
        LayoutCTag,
        AlignmentC,
        ElementD,
        LayoutDTag,
        AlignmentD,
        cutlass::epilogue::TmaWarpSpecialized1Sm,
        EVT>::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        ArchTag,
        OperatorClass,
        ElementA,
        LayoutATag,
        AlignmentA,
        ElementB,
        LayoutBTag,
        AlignmentB,
        ElementAccumulator,
        MmaTileShape,
        ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        cutlass::gemm::KernelTmaWarpSpecialized1SmNvf4Sm100>::CollectiveOp;

    using Kernel = cutlass::gemm::kernel::GemmUniversal<
        cute::Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue,
        void>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    using Sm1xxBlkScaledConfig = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    static typename Kernel::Arguments build_args(
        const uint8_t* a_q,
        const uint8_t* w,
        const uint8_t* sfa,
        const uint8_t* sfb,
        const float* w_scale_2,
        const void* bias,
        void* out,
        int m,
        int n,
        int k,
        int device,
        int sms) {
        using StrideA = typename Kernel::StrideA;
        using StrideB = typename Kernel::StrideB;
        using StrideD = typename Kernel::StrideD;

        const StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
        const StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
        const StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));

        const auto layout_sfa =
            Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
        const auto layout_sfb =
            Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));

        typename AlphaScale::Arguments alpha_args{};
        alpha_args.scalars[0] = 1.0f;
        alpha_args.scalar_ptrs[0] = w_scale_2;

        typename BiasRow::Arguments bias_args{};
        bias_args.ptr_row = static_cast<const Out*>(bias);
        bias_args.null_default = Out(0.0f);

        typename Kernel::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {m, n, k, 1},
            {
                reinterpret_cast<const typename ElementA::DataType*>(a_q),
                stride_a,
                reinterpret_cast<const typename ElementB::DataType*>(w),
                stride_b,
                reinterpret_cast<const typename ElementA::ScaleFactorType*>(sfa),
                layout_sfa,
                reinterpret_cast<const typename ElementB::ScaleFactorType*>(sfb),
                layout_sfb,
            },
            {
                typename EVT::Arguments{alpha_args, {}, bias_args, {}},
                nullptr,
                {},
                static_cast<Out*>(out),
                stride_d,
            },
        };

        args.hw_info.device_id = device;
        args.hw_info.sm_count = sms;
        return args;
    }

    static size_t cutlass_workspace_bytes(int m, int n, int k) {
        int device = 0;
        cudaGetDevice(&device);
        const int sms = resolve_sm_count(device);
        auto args = build_args(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k, device, sms);
        return align_up(Gemm::get_workspace_size(args), kWorkspaceAlign);
    }

    static cudaError_t launch_gemm(
        const uint8_t* a_q,
        const uint8_t* w,
        const uint8_t* sfa,
        const uint8_t* sfb,
        const float* w_scale_2,
        const void* bias,
        void* out,
        int m,
        int n,
        int k,
        void* cutlass_ws,
        size_t cutlass_ws_avail,
        cudaStream_t stream) {
        int device = 0;
        const cudaError_t dev_err = cudaGetDevice(&device);
        if (dev_err != cudaSuccess) {
            return dev_err;
        }
        const int sms = resolve_sm_count(device);
        auto args = build_args(
            a_q, w, sfa, sfb, w_scale_2, bias, out, m, n, k, device, sms);

        if (!Kernel::can_implement(args)) {
            return cudaErrorNotSupported;
        }

        const size_t needed = Gemm::get_workspace_size(args);
        if (needed > 0) {
            if (cutlass_ws == nullptr || cutlass_ws_avail < needed) {
                return cudaErrorInvalidValue;
            }
            const cutlass::Status init_st = Kernel::initialize_workspace(args, cutlass_ws, stream);
            if (init_st != cutlass::Status::kSuccess) {
                return cudaErrorUnknown;
            }
        }

        auto params = Kernel::to_underlying_arguments(args, cutlass_ws);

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
                strassen_nvfp4_sm100_msvc_tma_kernel<Kernel>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                Kernel::SharedStorageSize);
            if (e != cudaSuccess) {
                return e;
            }
            configured.fetch_or(bit, std::memory_order_relaxed);
        }

        void* raw_slot = nullptr;
        const cudaError_t slot_err = acquire_param_slot(device, &raw_slot);
        if (slot_err != cudaSuccess) {
            return slot_err;
        }
        auto* d_params = static_cast<typename Kernel::Params*>(raw_slot);

        MsvcSafeParams<Kernel> carrier{};
        std::memcpy(carrier.storage, &params, sizeof(params));
        strassen_nvfp4_sm100_msvc_stage_params_kernel<Kernel><<<1, 32, 0, stream>>>(
            d_params, carrier);
        const cudaError_t stage_err = cudaGetLastError();
        if (stage_err != cudaSuccess) {
            return stage_err;
        }

        cudaLaunchAttribute attributes[1];
        attributes[0].id = cudaLaunchAttributeClusterDimension;
        attributes[0].val.clusterDim = {
            unsigned(size<0>(ClusterShape{})), unsigned(size<1>(ClusterShape{})), 1};
        cudaLaunchConfig_t config{
            Kernel::get_grid_shape(params),
            Kernel::get_block_shape(),
            size_t(Kernel::SharedStorageSize),
            stream,
            attributes,
            1};
        return cudaLaunchKernelEx(
            &config,
            strassen_nvfp4_sm100_msvc_tma_kernel<Kernel>,
            static_cast<const typename Kernel::Params*>(d_params));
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
            unsigned(size<0>(ClusterShape{})), unsigned(size<1>(ClusterShape{})), 1};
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

struct WorkspaceLayout {
    size_t aq_off = 0;
    size_t sfa_off = 0;
    size_t sfb_off = 0;
    size_t cutlass_off = 0;
    size_t cutlass_bytes = 0;
    size_t total_bytes = 0;
};

inline WorkspaceLayout compute_workspace_layout(int m, int n, int k) {
    WorkspaceLayout wl{};
    const size_t aq_bytes = align_up(static_cast<size_t>(m) * static_cast<size_t>(k / 2), kWorkspaceAlign);
    const size_t sfa_bytes = align_up(swizzled_sf_bytes_raw(m, k), kWorkspaceAlign);
    const size_t sfb_bytes = align_up(swizzled_sf_bytes_raw(n, k), kWorkspaceAlign);
    const size_t cutlass_bf16 = Sm100Nvfp4Gemm<cutlass::bfloat16_t>::cutlass_workspace_bytes(m, n, k);
    const size_t cutlass_fp16 = Sm100Nvfp4Gemm<cutlass::half_t>::cutlass_workspace_bytes(m, n, k);
    const size_t cutlass_bytes = cutlass_bf16 > cutlass_fp16 ? cutlass_bf16 : cutlass_fp16;

    wl.aq_off = 0u;
    wl.sfa_off = aq_bytes;
    wl.sfb_off = wl.sfa_off + sfa_bytes;
    wl.cutlass_off = wl.sfb_off + sfb_bytes;
    wl.cutlass_bytes = cutlass_bytes;
    // Reserve 256B alignment slack so even a 16B-aligned caller pointer can be internally
    // aligned to 256B without exceeding `total_bytes`.
    wl.total_bytes = align_up(wl.cutlass_off + cutlass_bytes + kWorkspaceAlign, kWorkspaceAlign);
    return wl;
}

std::atomic<int> g_cached_sm100_binary{-1};

bool sm100_nvfp4_binary_available() {
    int cached = g_cached_sm100_binary.load(std::memory_order_acquire);
    if (cached >= 0) {
        return cached != 0;
    }
    int dev = 0;
    int major = 0;
    int minor = 0;
    bool ok = false;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        major == 10 && (minor == 0 || minor == 3)) {
        cudaFuncAttributes attr{};
#ifdef _MSC_VER
        auto kernel_fn = strassen_nvfp4_sm100_msvc_tma_kernel<
            typename Sm100Nvfp4Gemm<cutlass::bfloat16_t>::Kernel>;
#else
        auto kernel_fn = cutlass::device_kernel<
            typename Sm100Nvfp4Gemm<cutlass::bfloat16_t>::Kernel>;
#endif
        if (cudaFuncGetAttributes(&attr, kernel_fn) == cudaSuccess &&
            (attr.binaryVersion == 100 || attr.binaryVersion == 103)) {
            ok = true;
        }
    }
    g_cached_sm100_binary.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

cudaError_t launch_swizzle_scales(
    const uint8_t* src_linear,
    uint8_t* dst_swizzled,
    int rows,
    int k,
    cudaStream_t stream) {
    const int k_blocks = k >> 4;
    const int k_tiles = (k_blocks + 3) >> 2;
    const int row_tiles = (rows + 127) >> 7;
    const bool aligned4 =
        ((k_blocks & 3) == 0) && ((reinterpret_cast<uintptr_t>(src_linear) & 3u) == 0u);
    const dim3 grid(static_cast<unsigned int>(k_tiles), static_cast<unsigned int>(row_tiles), 1u);
    nvfp4_sm100_swizzle_scales_kernel<<<grid, 128, 0, stream>>>(
        src_linear, dst_swizzled, rows, k_blocks, k_tiles, aligned4);
    return cudaGetLastError();
}

template <bool XHalf, typename Out>
cudaError_t run_sm100_nvfp4_gemm(
    const void* x,
    const uint8_t* w,
    const uint8_t* w_scale,
    const float* w_scale_2,
    const void* bias,
    void* out,
    bool w_scale_preswizzled,
    int m,
    int n,
    int k,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (!sm100_nvfp4_binary_available()) {
        return cudaErrorNotSupported;
    }

    const WorkspaceLayout wl = compute_workspace_layout(m, n, k);
    if (workspace == nullptr || workspace_bytes < wl.total_bytes) {
        return cudaErrorInvalidValue;
    }

    const uintptr_t raw_ws = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned_ws = (raw_ws + (kWorkspaceAlign - 1u)) & ~(kWorkspaceAlign - 1u);
    const size_t align_pad = static_cast<size_t>(aligned_ws - raw_ws);
    if (align_pad + wl.cutlass_off + wl.cutlass_bytes > workspace_bytes) {
        return cudaErrorInvalidValue;
    }

    uint8_t* ws_base = reinterpret_cast<uint8_t*>(aligned_ws);
    uint8_t* a_q = ws_base + wl.aq_off;
    uint8_t* sfa = ws_base + wl.sfa_off;
    uint8_t* sfb_ws = ws_base + wl.sfb_off;
    void* cutlass_ws = (wl.cutlass_bytes > 0u) ? static_cast<void*>(ws_base + wl.cutlass_off) : nullptr;

    // 1. Dynamic BF16/FP16 activation -> NVFP4 E2M1 + pre-swizzled 128x4 `SfAtom` SFA.
    {
        const int k_blocks = k >> 4;
        const int k_tiles = (k_blocks + 3) >> 2;
        const int m_tiles = (m + 127) >> 7;
        const bool x_aligned16 = (reinterpret_cast<uintptr_t>(x) & 15u) == 0u;
        const dim3 grid(static_cast<unsigned int>(k_tiles), static_cast<unsigned int>(m_tiles), 1u);
        nvfp4_sm100_quant_swizzle_a_kernel<XHalf><<<grid, 128, 0, stream>>>(
            x, a_q, sfa, m, k, k_blocks, k_tiles, x_aligned16);
        const cudaError_t q_err = cudaGetLastError();
        if (q_err != cudaSuccess) {
            return q_err;
        }
    }

    // 2. Weight scale-factor `128x4` swizzle into workspace (skipped when pre-swizzled).
    const uint8_t* sfb_ptr = w_scale;
    if (!w_scale_preswizzled) {
        const cudaError_t sw_err = launch_swizzle_scales(w_scale, sfb_ws, n, k, stream);
        if (sw_err != cudaSuccess) {
            return sw_err;
        }
        sfb_ptr = sfb_ws;
    }

    // 3. CUTLASS v4.9.0 `sm_100a` `tcgen05` 1SM NVFP4 GEMM + fused `w_scale_2` + `bias` EVT.
    return Sm100Nvfp4Gemm<Out>::launch_gemm(
        a_q, w, sfa, sfb_ptr, w_scale_2, bias, out, m, n, k,
        cutlass_ws, wl.cutlass_bytes, stream);
}

}  // namespace
}  // namespace strassen_nvfp4_sm100

extern "C" {

STRASSEN_EXPORT int strassen_nvfp4_sm100_available(void) {
    return strassen_nvfp4_sm100::sm100_nvfp4_binary_available() ? 1 : 0;
}

STRASSEN_EXPORT int strassen_nvfp4_sm100_workspace_bytes(
    int m,
    int n,
    int k,
    size_t* out_bytes) {
    if (out_bytes == nullptr || m < 0 || n < 0 || k < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0 || n == 0 || k == 0) {
        *out_bytes = 0u;
        return static_cast<int>(cudaSuccess);
    }
    if ((k % 32) != 0 || (n % 8) != 0) {
        *out_bytes = 0u;
        return static_cast<int>(cudaErrorNotSupported);
    }
    try {
        *out_bytes = strassen_nvfp4_sm100::compute_workspace_layout(m, n, k).total_bytes;
        return static_cast<int>(cudaSuccess);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

STRASSEN_EXPORT int strassen_nvfp4_sm100_swizzled_scale_bytes(
    int rows,
    int k,
    size_t* out_bytes) {
    if (out_bytes == nullptr || rows < 0 || k < 0 || (k % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || k == 0) {
        *out_bytes = 0u;
        return static_cast<int>(cudaSuccess);
    }
    *out_bytes = strassen_nvfp4_sm100::align_up(
        strassen_nvfp4_sm100::swizzled_sf_bytes_raw(rows, k),
        strassen_nvfp4_sm100::kWorkspaceAlign);
    return static_cast<int>(cudaSuccess);
}

STRASSEN_EXPORT int strassen_nvfp4_sm100_swizzle_scales(
    const uint8_t* src_linear,
    uint8_t* dst_swizzled,
    int rows,
    int k,
    cudaStream_t stream) {
    if (rows < 0 || k < 0 || (k % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows == 0 || k == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (src_linear == nullptr || dst_swizzled == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((reinterpret_cast<uintptr_t>(dst_swizzled) & 15u) != 0u) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(
        strassen_nvfp4_sm100::launch_swizzle_scales(src_linear, dst_swizzled, rows, k, stream));
}

STRASSEN_EXPORT int strassen_nvfp4_sm100_gemm(
    const void* x,
    bool x_half,
    const uint8_t* w,
    const uint8_t* w_scale,
    const float* w_scale_2,
    const void* bias,
    void* out,
    bool out_half,
    bool w_scale_preswizzled,
    int m,
    int n,
    int k,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (m < 0 || n < 0 || k < 0 || (k % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0 || n == 0 || k == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (x == nullptr || w == nullptr || w_scale == nullptr || w_scale_2 == nullptr ||
        out == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    // Enforce CUTLASS SM100 TMA 16-byte alignment preconditions up front:
    //   - `AlignmentA = 32` (32 FP4 nibbles = 16 B), `AlignmentB = 32` -> `K % 32 == 0`
    //   - `AlignmentD = 8` (8 BF16/FP16 elems = 16 B) -> `N % 8 == 0`
    //   - `w`, `out` (and pre-swizzled `w_scale`) 16-byte aligned
    if ((k % 32) != 0 || (n % 8) != 0) {
        return static_cast<int>(cudaErrorNotSupported);
    }
    const uintptr_t ptr_align =
        reinterpret_cast<uintptr_t>(w) |
        reinterpret_cast<uintptr_t>(out) |
        (w_scale_preswizzled ? reinterpret_cast<uintptr_t>(w_scale) : uintptr_t{0});
    if ((ptr_align & 15u) != 0u) {
        return static_cast<int>(cudaErrorNotSupported);
    }

    try {
        cudaError_t err;
        if (!x_half && !out_half) {
            err = strassen_nvfp4_sm100::run_sm100_nvfp4_gemm<false, cutlass::bfloat16_t>(
                x, w, w_scale, w_scale_2, bias, out, w_scale_preswizzled,
                m, n, k, workspace, workspace_bytes, stream);
        } else if (x_half && out_half) {
            err = strassen_nvfp4_sm100::run_sm100_nvfp4_gemm<true, cutlass::half_t>(
                x, w, w_scale, w_scale_2, bias, out, w_scale_preswizzled,
                m, n, k, workspace, workspace_bytes, stream);
        } else if (!x_half && out_half) {
            err = strassen_nvfp4_sm100::run_sm100_nvfp4_gemm<false, cutlass::half_t>(
                x, w, w_scale, w_scale_2, bias, out, w_scale_preswizzled,
                m, n, k, workspace, workspace_bytes, stream);
        } else {
            err = strassen_nvfp4_sm100::run_sm100_nvfp4_gemm<true, cutlass::bfloat16_t>(
                x, w, w_scale, w_scale_2, bias, out, w_scale_preswizzled,
                m, n, k, workspace, workspace_bytes, stream);
        }
        return static_cast<int>(err);
    } catch (...) {
        const cudaError_t err = cudaGetLastError();
        return static_cast<int>(err != cudaSuccess ? err : cudaErrorUnknown);
    }
}

}  // extern "C"

#else  // !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#define STRASSEN_NVFP4_SM100_EMIT_STUB 1
#endif

#else  // !STRASSEN_NVFP4_SM100_HAS_CUTLASS
#define STRASSEN_NVFP4_SM100_EMIT_STUB 1
#endif

#if defined(STRASSEN_NVFP4_SM100_EMIT_STUB)

extern "C" {

STRASSEN_EXPORT int strassen_nvfp4_sm100_available(void) {
    return 0;
}

STRASSEN_EXPORT int strassen_nvfp4_sm100_workspace_bytes(
    int m,
    int n,
    int k,
    size_t* out_bytes) {
    if (out_bytes == nullptr || m < 0 || n < 0 || k < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *out_bytes = 0u;
    return static_cast<int>(cudaErrorNotSupported);
}

STRASSEN_EXPORT int strassen_nvfp4_sm100_swizzled_scale_bytes(
    int rows,
    int k,
    size_t* out_bytes) {
    if (out_bytes == nullptr || rows < 0 || k < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    *out_bytes = 0u;
    return static_cast<int>(cudaErrorNotSupported);
}

STRASSEN_EXPORT int strassen_nvfp4_sm100_swizzle_scales(
    const uint8_t* src_linear,
    uint8_t* dst_swizzled,
    int rows,
    int k,
    cudaStream_t stream) {
    (void)src_linear;
    (void)dst_swizzled;
    (void)rows;
    (void)k;
    (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
}

STRASSEN_EXPORT int strassen_nvfp4_sm100_gemm(
    const void* x,
    bool x_half,
    const uint8_t* w,
    const uint8_t* w_scale,
    const float* w_scale_2,
    const void* bias,
    void* out,
    bool out_half,
    bool w_scale_preswizzled,
    int m,
    int n,
    int k,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    (void)x;
    (void)x_half;
    (void)w;
    (void)w_scale;
    (void)w_scale_2;
    (void)bias;
    (void)out;
    (void)out_half;
    (void)w_scale_preswizzled;
    (void)m;
    (void)n;
    (void)k;
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    return static_cast<int>(cudaErrorNotSupported);
}

}  // extern "C"

#endif
