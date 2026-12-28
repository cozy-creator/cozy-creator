// cr-769: comfy-kitchen's NVFP4 quantizer taken apart, and other shapes of the same work. All give the same bytes.
#include "float_utils.cuh"
#include "quant.h"
#include <cfloat>
namespace {
using bf16 = __nv_bfloat16; using Group = comfy::quantization::Group<bf16, 16>;

// Upstream's arithmetic for one group of 16 values, line for line.
__device__ __forceinline__ uint64_t codes_of(const Group& values, float tensor_scale, uint8_t& s) {
    const float maximum = comfy::quantization::group_absmax(values);
    const __nv_fp8_e4m3 scale(fminf(__fdividef(maximum * (1.0f / 6.0f), tensor_scale), 448.0f));
    const float encode = fminf(__fdividef(1.0f, float(scale) * tensor_scale), FLT_MAX);
    s = scale.__x;
    union { uint64_t word; __nv_fp4x2_storage_t pairs[8]; } packed;
#pragma unroll
    for (int i = 0; i < 8; ++i) packed.pairs[i] = __nv_cvt_float2_to_fp4x2(make_float2(float(values.values[2 * i]) * encode, float(values.values[2 * i + 1]) * encode), __NV_E2M1, cudaRoundNearest);
    return packed.word;
}
__device__ __forceinline__ Group load16(const bf16* p) { Group g; g.vectors[0] = reinterpret_cast<const float4*>(p)[0]; g.vectors[1] = reinterpret_cast<const float4*>(p)[1]; return g; }

// A thread does `loop` groups, 128 threads a block, in one line through the matrix as upstream does.
// Wide: upstream's 64-bit division for row and column; otherwise 32 bits by a reciprocal from the host.
template <bool Wide, int Part>
__global__ void line_kernel(const bf16* x, const float* one, uint64_t* out, uint8_t* scales, uint64_t columns, uint32_t recip, int loop) {
    if constexpr (Part == kEmpty) return;
    const float ts = one[0]; const uint32_t per_row = uint32_t(columns / 16), n4 = (per_row + 3) / 4;
    for (int l = 0; l < loop; ++l) {
        const uint32_t g = (blockIdx.x * uint32_t(loop) + l) * blockDim.x + threadIdx.x;
        const Group v = load16(x + uint64_t(g) * 16);
        if constexpr (Part == kRead) { if (comfy::quantization::group_absmax(v) < 0.f) out[g] = 0; continue; }
        uint8_t s; const uint64_t c = codes_of(v, ts, s);
        if constexpr (Part != kNoCodes) out[g] = c; else { if (c == 0x123456789abcdefull && s == 77) out[g] = c; }
        if constexpr (Part != kNoScales) {
            size_t at;
            if constexpr (Wide) { const uint64_t gg = uint64_t(blockIdx.x) * blockDim.x * loop + l * blockDim.x + threadIdx.x; at = comfy::scale_factor_swizzled_offset(gg / (columns / 16), gg % (columns / 16), columns / 16); }
            else {
                uint32_t row = __umulhi(g, recip), col = g - row * per_row; if (col >= per_row) { ++row; col -= per_row; }
                at = size_t((row >> 7) * n4 + (col >> 2)) * 512 + (row & 31) * 16 + ((row >> 5) & 3) * 4 + (col & 3);
            }
            scales[at] = s;
        }
    }
}

__device__ __forceinline__ float up(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 swiglu(bf16 g, bf16 u) { const float a = up(g); const float s = up(__float2bfloat16_rn(__fdiv_rn(a, 1.0f + expf(-a)))); return __float2bfloat16_rn(s * up(u)); }

// A block owns a strip of columns (a lane one group of 16) and goes down `rows` rows of it. Words: the scales of four neighbours leave as one word.
template <bool Words, bool Swiglu>
__global__ void strip_kernel(const bf16* __restrict__ x, const float* one, uint64_t* __restrict__ out, uint8_t* __restrict__ scales, int M, int K, int rows) {
    const float ts = one[0]; const int G = K / 16, n4 = (G + 3) / 4, g = blockIdx.x * blockDim.x + threadIdx.x;
    const int first = blockIdx.y * rows, last = min(first + rows, M); const int64_t stride = Swiglu ? 2 * int64_t(K) : K;
    for (int r = first; r < last; ++r) {
        uint8_t s = 0;
        if (g < G) {
            const bf16* p = x + r * stride + g * 16; Group v = load16(p);
            if constexpr (Swiglu) { const Group u = load16(p + K);
#pragma unroll
                for (int i = 0; i < 16; ++i) v.values[i] = swiglu(v.values[i], u.values[i]); }
            out[int64_t(r) * G + g] = codes_of(v, ts, s);
        }
        const size_t at = size_t((r >> 7) * n4 + (g >> 2)) * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4;
        if constexpr (Words) {
            uint32_t w = uint32_t(s) << (8 * (g & 3)); w |= __shfl_xor_sync(~0u, w, 1); w |= __shfl_xor_sync(~0u, w, 2);
            if ((g & 3) == 0 && g < G) *reinterpret_cast<uint32_t*>(scales + at) = w;
        } else if (g < G) scales[at + (g & 3)] = s;
    }
}
}  // namespace
void q_line(const void* x, const float* one, void* q, uint8_t* sc, int m, int k, bool wide, int part, int loop, int threads, cudaStream_t s) {
    const uint64_t groups = uint64_t(m) * k / 16; const int blocks = int((groups + uint64_t(threads) * loop - 1) / (uint64_t(threads) * loop)); const uint32_t recip = uint32_t(0xFFFFFFFFu / uint32_t(k / 16));
    if (groups % (uint64_t(threads) * loop)) { printf("uneven\n"); exit(1); }
#define L(W, P) line_kernel<W, P><<<blocks, threads, 0, s>>>((const bf16*)x, one, (uint64_t*)q, sc, k, recip, loop)
    if (wide) { L(true, kAll); } else switch (part) { case kAll: L(false, kAll); break; case kNoScales: L(false, kNoScales); break; case kNoCodes: L(false, kNoCodes); break; case kRead: L(false, kRead); break; default: L(false, kEmpty); }
#undef L
}
void q_strip(const void* x, const float* one, void* q, uint8_t* sc, int m, int k, int warps, int rows, bool words, bool swi, cudaStream_t s) {
    const int G = k / 16; const dim3 grid((G + 32 * warps - 1) / (32 * warps), (m + rows - 1) / rows), block(32 * warps);
#define L(W, S) strip_kernel<W, S><<<grid, block, 0, s>>>((const bf16*)x, one, (uint64_t*)q, sc, m, k, rows)
    if (swi) { if (words) L(true, true); else L(false, true); } else { if (words) L(true, false); else L(false, false); }
#undef L
}
