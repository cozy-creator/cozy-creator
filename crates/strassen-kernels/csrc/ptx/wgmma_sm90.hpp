// SPDX-License-Identifier: Apache-2.0
// Isolated inline PTX wrappers for Hopper SM90 (`wgmma`, async/tensormap proxy fences,
// `griddepcontrol`). All PTX instructions are extracted verbatim from
// `crates/strassen-kernels/csrc/{custom,adapted}/`.
#pragma once

#include <cstdint>

namespace strassen::ptx {

__device__ __forceinline__ void fence_proxy_async_shared_cta() noexcept {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_tensormap_release_gpu() noexcept {
    asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_tensormap_acquire_gpu_128(uint64_t addr) noexcept {
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(addr) : "memory");
}

__device__ __forceinline__ void griddepcontrol_launch_dependents() noexcept {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence_sync() noexcept {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group_sync() noexcept {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int kWaitGroups>
__device__ __forceinline__ void wgmma_wait_group_sync() noexcept {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(kWaitGroups) : "memory");
}

__device__ __forceinline__ void wgmma_fence_reg_i32(int32_t& r) noexcept {
    asm volatile("" : "+r"(r) :: "memory");
}

__device__ __forceinline__ void wgmma_fence_reg_u32(uint32_t& r) noexcept {
    asm volatile("" : "+r"(r) :: "memory");
}

__device__ __forceinline__ void wgmma_fence_reg_f32(float& r) noexcept {
    asm volatile("" : "+f"(r) :: "memory");
}

__device__ __forceinline__ void wgmma_m64n64k32_s32_s8_s8_ss(
    int32_t d[32], uint64_t desc_a, uint64_t desc_b, int32_t scale_d) noexcept {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        " %32, %33, p;\n"
        "}\n"
        : "+r"(d[0]),  "+r"(d[1]),  "+r"(d[2]),  "+r"(d[3]),
          "+r"(d[4]),  "+r"(d[5]),  "+r"(d[6]),  "+r"(d[7]),
          "+r"(d[8]),  "+r"(d[9]),  "+r"(d[10]), "+r"(d[11]),
          "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]),
          "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]),
          "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64k32_f32_e4m3_e4m3_rs(
    float d[32],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint64_t desc_b,
    int32_t scale_d) noexcept {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31},"
        "{%32, %33, %34, %35}, %36, p, 1, 1;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "r"(scale_d));
}

}  // namespace strassen::ptx
