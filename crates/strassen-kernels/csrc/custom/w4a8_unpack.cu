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

// Unpack two packed low-first signed 4-bit bytes (`4` nibbles in [-8, +7]) into 4 exact two's-complement
// `int8_t` bytes packed in a `uint32_t`, matching `crates/cozytensors/src/format/decode/comfy.rs`
// (`INT4_CONVROT`: `Codes::Signed`, `Order::LowFirst`, preserving exact integer values `[-8, +7]` so
// `gemm_int8_mma` produces exact dot products directly with the existing per-row FP32 `scale`).
__device__ __forceinline__ uint32_t unpack_s4_u16_to_i8x4(uint32_t two_bytes) {
    const uint32_t b0 = two_bytes & 0xFFu;
    const uint32_t b1 = (two_bytes >> 8) & 0xFFu;
    const uint32_t x = (b0 & 0x0Fu)
                     | ((b0 & 0xF0u) << 4)
                     | ((b1 & 0x0Fu) << 16)
                     | ((b1 & 0xF0u) << 20);
    // Each byte of `x` is 0x00..0x0F. Bit 3 (`0x08`) * 30 == `0xF0` (zero carry into adjacent bytes),
    // sign-extending all 4 nibbles simultaneously to exact 8-bit two's complement `[-8, +7]`.
    return x | ((x & 0x08080808u) * 30u);
}

__global__ __launch_bounds__(256) void int4_convrot_unpack_vec16_kernel(
    const uint2* __restrict__ packed_s4,
    uint4* __restrict__ out_i8,
    int64_t chunks16) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < chunks16;
         i += stride) {
        const uint2 raw = packed_s4[i];
        const uint32_t w0 = unpack_s4_u16_to_i8x4(raw.x);
        const uint32_t w1 = unpack_s4_u16_to_i8x4(raw.x >> 16);
        const uint32_t w2 = unpack_s4_u16_to_i8x4(raw.y);
        const uint32_t w3 = unpack_s4_u16_to_i8x4(raw.y >> 16);
        out_i8[i] = make_uint4(w0, w1, w2, w3);
    }
}

__global__ __launch_bounds__(256) void int4_convrot_unpack_scalar_kernel(
    const uint8_t* __restrict__ packed_s4,
    int8_t* __restrict__ out_i8,
    int64_t packed_bytes) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < packed_bytes;
         i += stride) {
        const uint8_t b = packed_s4[i];
        out_i8[i * 2 + 0] = static_cast<int8_t>((static_cast<int>(b & 0x0Fu) ^ 8) - 8);
        out_i8[i * 2 + 1] = static_cast<int8_t>((static_cast<int>((b >> 4) & 0x0Fu) ^ 8) - 8);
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

// Unpack `int4.convrot` signed 4-bit nibbles (`[n, k/2]`, low nibble = even col) into exact
// `int8_t` values in `[-8, +7]` (`[n, k]`) for direct `gemm_int8_mma` execution with per-row FP32 scales.
STRASSEN_EXPORT int int4_convrot_unpack_to_int8(
    const uint8_t* packed_s4,
    int8_t* out_i8,
    int n,
    int k,
    int sms,
    cudaStream_t stream) {
    if (n < 0 || k < 0 || (k & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (n == 0 || k == 0) {
        return static_cast<int>(cudaSuccess);
    }
    if (packed_s4 == nullptr || out_i8 == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int eff_sms = sms > 0 ? sms : 64;
    const int64_t packed_bytes = static_cast<int64_t>(n) * static_cast<int64_t>(k >> 1);
    if ((packed_bytes & 7) == 0
        && (reinterpret_cast<uintptr_t>(packed_s4) & 7u) == 0u
        && (reinterpret_cast<uintptr_t>(out_i8) & 15u) == 0u) {
        const int64_t chunks16 = packed_bytes >> 3;
        const int64_t blocks = std::max<int64_t>(
            1, std::min<int64_t>((chunks16 + 255) / 256, static_cast<int64_t>(eff_sms) * 8));
        strassen_w4a8::int4_convrot_unpack_vec16_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint2*>(packed_s4),
            reinterpret_cast<uint4*>(out_i8),
            chunks16);
    } else {
        const int64_t blocks = std::max<int64_t>(
            1, std::min<int64_t>((packed_bytes + 255) / 256, static_cast<int64_t>(eff_sms) * 8));
        strassen_w4a8::int4_convrot_unpack_scalar_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
            packed_s4,
            out_i8,
            packed_bytes);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
