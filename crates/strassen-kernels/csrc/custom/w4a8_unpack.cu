// SPDX-License-Identifier: Apache-2.0
// Unpacks a `w4a8.convrot` weight (cozytensors spec §6) for INT8's product: 4-bit codes in int8.convrot's rotated basis to the INT8
// values they stand for.
//
// Each CTA builds T[b][q] = clamp(rne(f32(codebook[q] * e4m3(b))), ±127) for every group scale byte b and code q, the spec's arithmetic
// done once; three byte permutes then turn four codes into their four values.
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>

#include "export.h"
#include "kernel_table.hpp"

namespace strassen_w4a8 {
namespace {

constexpr int kTable = 256 * 16;    // T[b][q]

// The int8 levels of eight codes (code i in nibble i) from a group's 16 levels `L`, four per word:
// levels 0-7 and 8-15 permuted apart, then each byte taken by its code's top bit.
__device__ __forceinline__ uint2 levels(const uint4& L, uint32_t codes) {
    const uint32_t low = codes & 0x77777777u, pick = ((codes >> 1) & 0x44444444u) | 0x32103210u;
    const uint32_t first = __byte_perm(__byte_perm(L.x, L.y, low), __byte_perm(L.z, L.w, low), pick);
    const uint32_t lo = low >> 16, top = pick >> 16;
    return make_uint2(first, __byte_perm(__byte_perm(L.x, L.y, lo), __byte_perm(L.z, L.w, lo), top));
}

__device__ __forceinline__ float e4m3(uint32_t bits) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3);
    return __half2float(__half(h));
}

// T[b][q]: a NaN group scale (the spec refuses its decode) gives zeros.
__device__ __forceinline__ void build(int8_t* table, const float* codebook, int threads) {
    for (int i = threadIdx.x; i < kTable; i += threads) {
        const int q = i & 15;
        const float p = __fmul_rn(codebook ? __ldg(codebook + q) : float(q - 8), e4m3(i >> 4));
        table[i] = static_cast<int8_t>(p != p ? 0 : max(-127, min(127, __float2int_rn(p))));
    }
}

// One thread per 16-group: its 8 code bytes to 16 int8 levels.
__global__ void w4a8_unpack_kernel(const uint8_t* w, const uint8_t* s, const float* codebook,
                              int8_t* out, int64_t groups, uint32_t groups_a_row, int row_step) {
    __shared__ __align__(16) int8_t table[kTable];
    build(table, codebook, blockDim.x);
    __syncthreads();
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < groups;
         i += int64_t(gridDim.x) * blockDim.x) {
        const uint4 L = *reinterpret_cast<const uint4*>(table + s[i] * 16);
        const uint2 codes = *reinterpret_cast<const uint2*>(w + i * 8);
        const uint2 first = levels(L, codes.x), second = levels(L, codes.y);
        const int64_t to = row_step == 1 ? i : i + int64_t(uint32_t(i) / groups_a_row * groups_a_row) * (row_step - 1);
        *reinterpret_cast<uint4*>(out + to * 16) = make_uint4(first.x, first.y, second.x, second.y);
    }
}

}  // namespace
}  // namespace strassen_w4a8

extern "C" {

// `w` [n, k/2] codes, the even column in the low nibble; `s` [n, k/16] E4M3 group scales; `codebook` 16 levels; `out` [n, k], or with
// `row_step` 2 every other of 2n rows.
STRASSEN_EXPORT int w4a8_unpack(
    const uint8_t* w,
    const uint8_t* s,
    const float* codebook,
    int8_t* out,
    int n,
    int k,
    int row_step,
    int sms,
    cudaStream_t stream) {
    if (n < 8 || (n % 8) != 0 || k < 256 || (k % 256) != 0 || k > 32768 || row_step < 1 ||
        (reinterpret_cast<uintptr_t>(w) % 16) != 0 ||
        (reinterpret_cast<uintptr_t>(s) % 4) != 0 ||
        (reinterpret_cast<uintptr_t>(out) % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t groups = static_cast<int64_t>(n) * (k / 16);
    if (row_step > 1 && groups > UINT32_MAX) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t blocks = std::min<int64_t>((groups + 255) / 256, static_cast<int64_t>(sms) * 8);
    strassen_w4a8::w4a8_unpack_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(w, s, codebook, out, groups, k / 16, row_step);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
