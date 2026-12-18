// SPDX-License-Identifier: Apache-2.0
// Isolated inline PTX wrappers for Blackwell SM100/SM103 (`tcgen05` UMMA/TMEM, `mbarrier`,
// `elect.sync`). All PTX instructions are extracted verbatim from
// `crates/strassen-kernels/csrc/{custom,adapted}/`.
#pragma once

#include <cstdint>

namespace strassen::ptx {

[[nodiscard]] __device__ __forceinline__ uint32_t elect_one_lane_sync() noexcept {
    uint32_t pred = 0;
    uint32_t laneid = 0;
    asm volatile(
        "{\n"
        ".reg .b32 %%rx;\n"
        ".reg .pred %%px;\n"
        "elect.sync %%rx|%%px, %2;\n"
        "@%%px mov.s32 %1, 1;\n"
        "mov.s32 %0, %%rx;\n"
        "}\n"
        : "+r"(laneid), "+r"(pred)
        : "r"(0xffffffffu));
    return pred;
}

__device__ __forceinline__ void tcgen05_alloc_1sm(uint32_t dst_addr, int num_cols) noexcept {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :: "r"(dst_addr), "r"(num_cols)
        : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_dealloc_1sm(uint32_t tmem_base, int num_cols) noexcept {
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
        :: "r"(tmem_base), "r"(num_cols)
        : "memory");
}

__device__ __forceinline__ void tcgen05_mma_f8_ss_1sm(
    uint32_t tmem_c, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t scale_c) noexcept {
    const uint32_t mask[4] = {0u, 0u, 0u, 0u};
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n\t"
        "}\n"
        :: "r"(tmem_c), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(scale_c),
           "r"(mask[0]), "r"(mask[1]), "r"(mask[2]), "r"(mask[3])
        : "memory");
}

__device__ __forceinline__ void tcgen05_commit_1sm(uint32_t bar_addr) noexcept {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
        :: "r"(bar_addr)
        : "memory");
}

__device__ __forceinline__ void mbarrier_init_cta(uint32_t bar_addr, uint32_t arrive_count) noexcept {
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;\n"
        :: "r"(bar_addr), "r"(arrive_count)
        : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(
    uint32_t bar_addr, uint32_t phase, uint32_t suspend_ticks = 10000000u) noexcept {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
        "@P1 bra DONE;\n\t"
        "bra LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n"
        :: "r"(bar_addr), "r"(phase), "r"(suspend_ticks)
        : "memory");
}

__device__ __forceinline__ void fence_mbarrier_init_release_cluster() noexcept {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_after_thread_sync() noexcept {
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_fence_before_thread_sync() noexcept {
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_wait_ld_sync() noexcept {
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void tcgen05_ld_32x32b_x16_b32(
    uint32_t tmem_addr, uint32_t r[16]) noexcept {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
        : "=r"(r[0]),  "=r"(r[1]),  "=r"(r[2]),  "=r"(r[3]),
          "=r"(r[4]),  "=r"(r[5]),  "=r"(r[6]),  "=r"(r[7]),
          "=r"(r[8]),  "=r"(r[9]),  "=r"(r[10]), "=r"(r[11]),
          "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(tmem_addr));
}

}  // namespace strassen::ptx
