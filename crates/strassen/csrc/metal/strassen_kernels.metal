// Strassen Apple Silicon Metal Shading Language (MSL 3.1) compute kernels.
//
// Precision model:
// - Supports BF16 (`ushort` bit-exact IEEE-754 RNE conversions so the exact same `.metallib` runs
//   on M1/M2 `apple7`/`apple8` AND M3/M4 `apple9+` with zero hardware BF16 traps), FP16 (`half`),
//   and FP32 (`float`).
// - All reductions (RMSNorm, LayerNorm, GroupNorm, SDPA online softmax, tiled GEMM) accumulate
//   strictly in FP32.
//
// Build with `crates/strassen/scripts/build_metallib.sh`:
//   xcrun -sdk macosx metal -std=metal3.1 -O2 -c strassen_kernels.metal -o strassen_kernels.air
//   xcrun -sdk macosx metallib strassen_kernels.air -o strassen_kernels_apple.metallib

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------
// Scalar dtype conversion helpers (BF16 / FP16 / FP32)
// ---------------------------------------------------------------------------

constant uint DTYPE_BF16 = 0u;
constant uint DTYPE_F16  = 1u;
constant uint DTYPE_F32  = 2u;

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline ushort f32_to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return ushort((bits >> 16u) | 0x0040u);
    }
    uint lsb = (bits >> 16u) & 1u;
    uint rounding_bias = 0x7FFFu + lsb;
    return ushort((bits + rounding_bias) >> 16u);
}

inline float load_bf16(const device ushort* ptr, uint idx) { return bf16_to_f32(ptr[idx]); }
inline void  store_bf16(device ushort* ptr, uint idx, float v) { ptr[idx] = f32_to_bf16(v); }

inline float load_f16(const device half* ptr, uint idx) { return float(ptr[idx]); }
inline void  store_f16(device half* ptr, uint idx, float v) { ptr[idx] = half(v); }

inline float load_f32(const device float* ptr, uint idx) { return ptr[idx]; }
inline void  store_f32(device float* ptr, uint idx, float v) { ptr[idx] = v; }

inline float load_any(const device uchar* raw, uint idx, uint dtype) {
    if (dtype == DTYPE_BF16) {
        return bf16_to_f32((reinterpret_cast<const device ushort*>(raw))[idx]);
    } else if (dtype == DTYPE_F16) {
        return float((reinterpret_cast<const device half*>(raw))[idx]);
    } else {
        return (reinterpret_cast<const device float*>(raw))[idx];
    }
}

inline void store_any(device uchar* raw, uint idx, uint dtype, float v) {
    if (dtype == DTYPE_BF16) {
        (reinterpret_cast<device ushort*>(raw))[idx] = f32_to_bf16(v);
    } else if (dtype == DTYPE_F16) {
        (reinterpret_cast<device half*>(raw))[idx] = half(v);
    } else {
        (reinterpret_cast<device float*>(raw))[idx] = v;
    }
}

// ---------------------------------------------------------------------------
// Math helpers (SiLU, exact-erf GELU, tanh GELU)
// ---------------------------------------------------------------------------

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

// Abramowitz & Stegun 7.1.26 approximation to erf(x) (max abs error < 1.5e-7).
inline float erf_approx(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f
        + t * (-0.284496736f
        + t * (1.421413741f
        + t * (-1.453152027f
        + t * 1.061405429f))));
    return sign * (1.0f - poly * exp(-ax * ax));
}

inline float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865475f));
}

inline float gelu_tanh_f32(float x) {
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(inner));
}

// ---------------------------------------------------------------------------
// Shared uniform parameter structs (must match `#[repr(C)]` in metal_ffi.rs)
// ---------------------------------------------------------------------------

struct ElemParams {
    uint count;
    uint mode;
    float alpha;
    float beta;
};

struct GatedParams {
    uint rows;
    uint inner;
    uint gate_first;
    uint _pad;
};

struct GateResidualParams {
    uint rows;
    uint cols;
    uint gate_rows;
    uint rows_per_gate;
    uint has_gate;
    uint tanh_mode;
    uint _p0;
    uint _p1;
};

struct BroadcastChanParams {
    uint batch;
    uint channels;
    uint hw;
    uint is_nhwc;
};

struct CopyStridedParams {
    uint count;
    uint ndim;
    uint shape[6];
    uint src_strides[6];
    uint dst_strides[6];
};

struct CastParams {
    uint count;
    uint src_dtype;
    uint dst_dtype;
    uint _pad;
};

struct Upsample2dParams {
    uint n;
    uint c;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint is_nhwc;
    uint _pad;
};

struct Layout4dParams {
    uint n;
    uint c;
    uint h;
    uint w;
};

struct NormParams {
    uint rows;
    uint cols;
    uint has_weight;
    uint zero_center;
    uint has_bias;
    uint has_shift;
    uint has_scale;
    uint mod_rows;
    uint rows_per_mod;
    uint weight_dtype;
    float eps;
    uint bias_dtype;
};

struct GroupNormParams {
    uint batch;
    uint channels;
    uint groups;
    uint hw;
    uint has_weight;
    uint has_bias;
    uint apply_silu;
    uint weight_dtype;
    float eps;
    uint bias_dtype;
    uint _p1;
    uint _p2;
};

struct RopeParams {
    uint batch;
    uint rot_seq;
    uint heads;
    uint head_dim;
    uint rotary_dim;
    uint seq_stride;
    uint batch_stride;
    uint per_head;
    uint cos_seq_stride;
    uint cos_head_stride;
    uint _p0;
    uint _p1;
};

struct SdpaParams {
    uint batch;
    uint seq_q;
    uint seq_k;
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint causal;
    uint q_seq_stride;
    uint q_batch_stride;
    uint k_seq_stride;
    uint k_batch_stride;
    uint v_seq_stride;
    uint v_batch_stride;
    uint out_seq_stride;
    uint out_batch_stride;
    float scale;
};

struct GemmParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
    uint bias_dtype;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct Im2ColParams {
    uint n;
    uint c_in;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint kh;
    uint kw;
    uint stride_h;
    uint stride_w;
    uint pad_h;
    uint pad_w;
    uint dil_h;
    uint dil_w;
    uint _p0;
    uint _p1;
};

// ---------------------------------------------------------------------------
// Generic cast kernel
// ---------------------------------------------------------------------------

#ifndef STRASSEN_METAL_A9_ONLY

kernel void cast_dtype(
    const device uchar* src [[buffer(0)]],
    device uchar* dst       [[buffer(1)]],
    constant CastParams& p  [[buffer(2)]],
    uint gid                [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    float v = load_any(src, gid, p.src_dtype);
    store_any(dst, gid, p.dst_dtype, v);
}

// ---------------------------------------------------------------------------
// Per-dtype kernel family macro (BF16 / FP16 / FP32)
// ---------------------------------------------------------------------------

#define DEFINE_STRASSEN_KERNELS(SUFFIX, T, LOAD, STORE)                                         \
                                                                                                \
kernel void silu_##SUFFIX(                                                                      \
    const device T* x       [[buffer(0)]],                                                      \
    device T* out           [[buffer(1)]],                                                      \
    constant ElemParams& p  [[buffer(2)]],                                                      \
    uint gid                [[thread_position_in_grid]])                                        \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    STORE(out, gid, silu_f32(LOAD(x, gid)));                                                    \
}                                                                                               \
                                                                                                \
kernel void gelu_##SUFFIX(                                                                      \
    const device T* x       [[buffer(0)]],                                                      \
    device T* out           [[buffer(1)]],                                                      \
    constant ElemParams& p  [[buffer(2)]],                                                      \
    uint gid                [[thread_position_in_grid]])                                        \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    float v = LOAD(x, gid);                                                                     \
    float y = (p.mode == 0u) ? gelu_erf_f32(v) : gelu_tanh_f32(v);                              \
    STORE(out, gid, y);                                                                         \
}                                                                                               \
                                                                                                \
kernel void swiglu_##SUFFIX(                                                                    \
    const device T* x        [[buffer(0)]],                                                     \
    device T* out            [[buffer(1)]],                                                     \
    constant GatedParams& p  [[buffer(2)]],                                                     \
    uint gid                 [[thread_position_in_grid]])                                       \
{                                                                                               \
    uint total = p.rows * p.inner;                                                              \
    if (gid >= total) return;                                                                   \
    uint r = gid / p.inner;                                                                     \
    uint c = gid - r * p.inner;                                                                 \
    uint base = r * (p.inner * 2u);                                                             \
    float a = LOAD(x, base + c);                                                                \
    float b = LOAD(x, base + p.inner + c);                                                      \
    float gate = (p.gate_first != 0u) ? a : b;                                                  \
    float up   = (p.gate_first != 0u) ? b : a;                                                  \
    STORE(out, gid, silu_f32(gate) * up);                                                       \
}                                                                                               \
                                                                                                \
kernel void swiglu_split_##SUFFIX(                                                              \
    const device T* gate    [[buffer(0)]],                                                      \
    const device T* up      [[buffer(1)]],                                                      \
    device T* out           [[buffer(2)]],                                                      \
    constant ElemParams& p  [[buffer(3)]],                                                      \
    uint gid                [[thread_position_in_grid]])                                        \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    STORE(out, gid, silu_f32(LOAD(gate, gid)) * LOAD(up, gid));                                 \
}                                                                                               \
                                                                                                \
kernel void geglu_##SUFFIX(                                                                     \
    const device T* x        [[buffer(0)]],                                                     \
    device T* out            [[buffer(1)]],                                                     \
    constant GatedParams& p  [[buffer(2)]],                                                     \
    uint gid                 [[thread_position_in_grid]])                                       \
{                                                                                               \
    uint total = p.rows * p.inner;                                                              \
    if (gid >= total) return;                                                                   \
    uint r = gid / p.inner;                                                                     \
    uint c = gid - r * p.inner;                                                                 \
    uint base = r * (p.inner * 2u);                                                             \
    float val  = LOAD(x, base + c);                                                             \
    float gate = LOAD(x, base + p.inner + c);                                                   \
    STORE(out, gid, val * gelu_erf_f32(gate));                                                  \
}                                                                                               \
                                                                                                \
kernel void sigmoid_mul_##SUFFIX(                                                               \
    const device T* x       [[buffer(0)]],                                                      \
    const device T* gate    [[buffer(1)]],                                                      \
    device T* out           [[buffer(2)]],                                                      \
    constant ElemParams& p  [[buffer(3)]],                                                      \
    uint gid                [[thread_position_in_grid]])                                        \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    float g = 1.0f / (1.0f + exp(-LOAD(gate, gid)));                                            \
    STORE(out, gid, LOAD(x, gid) * g);                                                          \
}                                                                                               \
                                                                                                \
kernel void add_in_place_##SUFFIX(                                                              \
    device T* x             [[buffer(0)]],                                                      \
    const device T* y       [[buffer(1)]],                                                      \
    constant ElemParams& p  [[buffer(2)]],                                                      \
    uint gid                [[thread_position_in_grid]])                                        \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    STORE(x, gid, LOAD(x, gid) + LOAD(y, gid));                                                 \
}                                                                                               \
                                                                                                \
kernel void scale_in_place_##SUFFIX(                                                            \
    device T* x             [[buffer(0)]],                                                      \
    constant ElemParams& p  [[buffer(1)]],                                                      \
    uint gid                [[thread_position_in_grid]])                                        \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    STORE(x, gid, LOAD(x, gid) * p.alpha);                                                      \
}                                                                                               \
                                                                                                \
kernel void gate_residual_in_place_##SUFFIX(                                                    \
    device T* x                       [[buffer(0)]],                                            \
    const device T* y                 [[buffer(1)]],                                            \
    const device T* gate              [[buffer(2)]],                                            \
    constant GateResidualParams& p    [[buffer(3)]],                                            \
    uint gid                          [[thread_position_in_grid]])                              \
{                                                                                               \
    uint total = p.rows * p.cols;                                                               \
    if (gid >= total) return;                                                                   \
    uint r = gid / p.cols;                                                                      \
    uint c = gid - r * p.cols;                                                                  \
    float gv = 1.0f;                                                                            \
    if (p.has_gate != 0u && p.gate_rows > 0u) {                                                 \
        uint g_row = min(r / max(p.rows_per_gate, 1u), p.gate_rows - 1u);                       \
        float raw = LOAD(gate, g_row * p.cols + c);                                             \
        gv = (p.tanh_mode != 0u) ? tanh(raw) : raw;                                             \
    }                                                                                           \
    STORE(x, gid, LOAD(x, gid) + gv * LOAD(y, gid));                                            \
}                                                                                               \
                                                                                                \
kernel void broadcast_channel_add_in_place_##SUFFIX(                                            \
    device T* x                        [[buffer(0)]],                                           \
    const device T* bias               [[buffer(1)]],                                           \
    constant BroadcastChanParams& p    [[buffer(2)]],                                           \
    uint gid                           [[thread_position_in_grid]])                             \
{                                                                                               \
    uint total = p.batch * p.channels * p.hw;                                                   \
    if (gid >= total) return;                                                                   \
    uint b, c;                                                                                  \
    if (p.is_nhwc != 0u) {                                                                      \
        c = gid % p.channels;                                                                   \
        b = gid / (p.hw * p.channels);                                                          \
    } else {                                                                                    \
        uint tmp = gid / p.hw;                                                                  \
        c = tmp % p.channels;                                                                   \
        b = tmp / p.channels;                                                                   \
    }                                                                                           \
    STORE(x, gid, LOAD(x, gid) + LOAD(bias, b * p.channels + c));                               \
}                                                                                               \
                                                                                                \
kernel void cfg_blend_##SUFFIX(                                                                 \
    const device T* uncond  [[buffer(0)]],                                                      \
    const device T* cond    [[buffer(1)]],                                                      \
    device T* out           [[buffer(2)]],                                                      \
    constant ElemParams& p  [[buffer(3)]],                                                      \
    uint gid                [[thread_position_in_grid]])                                        \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    float u = LOAD(uncond, gid);                                                                \
    float c = LOAD(cond, gid);                                                                  \
    STORE(out, gid, u + p.alpha * (c - u));                                                     \
}                                                                                               \
                                                                                                \
kernel void euler_step_in_place_##SUFFIX(                                                       \
    device T* x             [[buffer(0)]],                                                      \
    const device T* pred    [[buffer(1)]],                                                      \
    constant ElemParams& p  [[buffer(2)]],                                                      \
    uint gid                [[thread_position_in_grid]])                                        \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    STORE(x, gid, LOAD(x, gid) + p.alpha * LOAD(pred, gid));                                    \
}                                                                                               \
                                                                                                \
kernel void copy_strided_##SUFFIX(                                                              \
    const device T* src              [[buffer(0)]],                                             \
    device T* dst                    [[buffer(1)]],                                             \
    constant CopyStridedParams& p    [[buffer(2)]],                                             \
    uint gid                         [[thread_position_in_grid]])                               \
{                                                                                               \
    if (gid >= p.count) return;                                                                 \
    uint rem = gid;                                                                             \
    uint src_off = 0u;                                                                          \
    uint dst_off = 0u;                                                                          \
    for (int d = int(p.ndim) - 1; d >= 0; --d) {                                                \
        uint dim = p.shape[d];                                                                  \
        uint coord = rem % dim;                                                                 \
        rem /= dim;                                                                             \
        src_off += coord * p.src_strides[d];                                                    \
        dst_off += coord * p.dst_strides[d];                                                    \
    }                                                                                           \
    dst[dst_off] = src[src_off];                                                                \
}                                                                                               \
                                                                                                \
kernel void upsample_nearest_2d_##SUFFIX(                                                       \
    const device T* x               [[buffer(0)]],                                              \
    device T* out                   [[buffer(1)]],                                              \
    constant Upsample2dParams& p    [[buffer(2)]],                                              \
    uint gid                        [[thread_position_in_grid]])                                \
{                                                                                               \
    uint total = p.n * p.c * p.h_out * p.w_out;                                                 \
    if (gid >= total) return;                                                                   \
    uint ni, ci, oh, ow;                                                                        \
    if (p.is_nhwc != 0u) {                                                                      \
        ci = gid % p.c;                                                                         \
        uint t = gid / p.c;                                                                     \
        ow = t % p.w_out;                                                                       \
        t /= p.w_out;                                                                           \
        oh = t % p.h_out;                                                                       \
        ni = t / p.h_out;                                                                       \
    } else {                                                                                    \
        ow = gid % p.w_out;                                                                     \
        uint t = gid / p.w_out;                                                                 \
        oh = t % p.h_out;                                                                       \
        t /= p.h_out;                                                                           \
        ci = t % p.c;                                                                           \
        ni = t / p.c;                                                                           \
    }                                                                                           \
    uint ih = min((oh * p.h_in) / p.h_out, p.h_in - 1u);                                        \
    uint iw = min((ow * p.w_in) / p.w_out, p.w_in - 1u);                                        \
    uint src_idx = (p.is_nhwc != 0u)                                                            \
        ? (((ni * p.h_in + ih) * p.w_in + iw) * p.c + ci)                                       \
        : (((ni * p.c + ci) * p.h_in + ih) * p.w_in + iw);                                      \
    out[gid] = x[src_idx];                                                                      \
}                                                                                               \
                                                                                                \
kernel void nchw_to_nhwc_##SUFFIX(                                                              \
    const device T* src           [[buffer(0)]],                                                \
    device T* dst                 [[buffer(1)]],                                                \
    constant Layout4dParams& p    [[buffer(2)]],                                                \
    uint gid                      [[thread_position_in_grid]])                                  \
{                                                                                               \
    uint total = p.n * p.c * p.h * p.w;                                                         \
    if (gid >= total) return;                                                                   \
    uint ci = gid % p.c;                                                                        \
    uint t = gid / p.c;                                                                         \
    uint wi = t % p.w;                                                                          \
    t /= p.w;                                                                                   \
    uint hi = t % p.h;                                                                          \
    uint ni = t / p.h;                                                                          \
    uint src_idx = ((ni * p.c + ci) * p.h + hi) * p.w + wi;                                     \
    dst[gid] = src[src_idx];                                                                    \
}                                                                                               \
                                                                                                \
kernel void nhwc_to_nchw_##SUFFIX(                                                              \
    const device T* src           [[buffer(0)]],                                                \
    device T* dst                 [[buffer(1)]],                                                \
    constant Layout4dParams& p    [[buffer(2)]],                                                \
    uint gid                      [[thread_position_in_grid]])                                  \
{                                                                                               \
    uint total = p.n * p.c * p.h * p.w;                                                         \
    if (gid >= total) return;                                                                   \
    uint wi = gid % p.w;                                                                        \
    uint t = gid / p.w;                                                                         \
    uint hi = t % p.h;                                                                          \
    t /= p.h;                                                                                   \
    uint ci = t % p.c;                                                                          \
    uint ni = t / p.c;                                                                          \
    uint src_idx = ((ni * p.h + hi) * p.w + wi) * p.c + ci;                                     \
    dst[gid] = src[src_idx];                                                                    \
}                                                                                               \
                                                                                                \
kernel void rms_norm_##SUFFIX(                                                                  \
    const device T* x           [[buffer(0)]],                                                  \
    const device uchar* weight  [[buffer(1)]],                                                  \
    const device T* shift       [[buffer(2)]],                                                  \
    const device T* scale       [[buffer(3)]],                                                  \
    device T* out               [[buffer(4)]],                                                  \
    constant NormParams& p      [[buffer(5)]],                                                  \
    uint row                    [[threadgroup_position_in_grid]],                               \
    uint tid                    [[thread_index_in_threadgroup]],                                \
    uint tg_size                [[threads_per_threadgroup]])                                    \
{                                                                                               \
    if (row >= p.rows) return;                                                                  \
    threadgroup float shared[256];                                                              \
    uint base = row * p.cols;                                                                   \
    float sum_sq = 0.0f;                                                                        \
    for (uint c = tid; c < p.cols; c += tg_size) {                                              \
        float v = LOAD(x, base + c);                                                            \
        sum_sq += v * v;                                                                        \
    }                                                                                           \
    shared[tid] = sum_sq;                                                                       \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {                             \
        if (tid < stride) {                                                                     \
            shared[tid] += shared[tid + stride];                                                \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    float inv_rms = rsqrt(shared[0] / float(p.cols) + p.eps);                                   \
    uint m_row = (p.mod_rows > 0u)                                                              \
        ? min(row / max(p.rows_per_mod, 1u), p.mod_rows - 1u)                                   \
        : 0u;                                                                                   \
    uint m_base = m_row * p.cols;                                                               \
    for (uint c = tid; c < p.cols; c += tg_size) {                                              \
        float v = LOAD(x, base + c) * inv_rms;                                                  \
        if (p.has_weight != 0u) {                                                               \
            float w = load_any(weight, c, p.weight_dtype);                                      \
            v *= (p.zero_center != 0u) ? (1.0f + w) : w;                                        \
        }                                                                                       \
        if (p.has_scale != 0u) {                                                                \
            v *= (1.0f + LOAD(scale, m_base + c));                                              \
        }                                                                                       \
        if (p.has_shift != 0u) {                                                                \
            v += LOAD(shift, m_base + c);                                                       \
        }                                                                                       \
        STORE(out, base + c, v);                                                                \
    }                                                                                           \
}                                                                                               \
                                                                                                \
kernel void layer_norm_##SUFFIX(                                                                \
    const device T* x           [[buffer(0)]],                                                  \
    const device uchar* weight  [[buffer(1)]],                                                  \
    const device uchar* bias    [[buffer(2)]],                                                  \
    const device T* shift       [[buffer(3)]],                                                  \
    const device T* scale       [[buffer(4)]],                                                  \
    device T* out               [[buffer(5)]],                                                  \
    constant NormParams& p      [[buffer(6)]],                                                  \
    uint row                    [[threadgroup_position_in_grid]],                               \
    uint tid                    [[thread_index_in_threadgroup]],                                \
    uint tg_size                [[threads_per_threadgroup]])                                    \
{                                                                                               \
    if (row >= p.rows) return;                                                                  \
    threadgroup float shared[256];                                                              \
    uint base = row * p.cols;                                                                   \
    float sum = 0.0f;                                                                           \
    for (uint c = tid; c < p.cols; c += tg_size) {                                              \
        sum += LOAD(x, base + c);                                                               \
    }                                                                                           \
    shared[tid] = sum;                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {                             \
        if (tid < stride) {                                                                     \
            shared[tid] += shared[tid + stride];                                                \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    float mean = shared[0] / float(p.cols);                                                     \
    float var_sum = 0.0f;                                                                       \
    for (uint c = tid; c < p.cols; c += tg_size) {                                              \
        float d = LOAD(x, base + c) - mean;                                                     \
        var_sum += d * d;                                                                       \
    }                                                                                           \
    shared[tid] = var_sum;                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {                             \
        if (tid < stride) {                                                                     \
            shared[tid] += shared[tid + stride];                                                \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    float inv_std = rsqrt(shared[0] / float(p.cols) + p.eps);                                   \
    uint m_row = (p.mod_rows > 0u)                                                              \
        ? min(row / max(p.rows_per_mod, 1u), p.mod_rows - 1u)                                   \
        : 0u;                                                                                   \
    uint m_base = m_row * p.cols;                                                               \
    for (uint c = tid; c < p.cols; c += tg_size) {                                              \
        float v = (LOAD(x, base + c) - mean) * inv_std;                                         \
        if (p.has_weight != 0u) {                                                               \
            v *= load_any(weight, c, p.weight_dtype);                                           \
        }                                                                                       \
        if (p.has_bias != 0u) {                                                                 \
            v += load_any(bias, c, p.bias_dtype);                                               \
        }                                                                                       \
        if (p.has_scale != 0u) {                                                                \
            v *= (1.0f + LOAD(scale, m_base + c));                                              \
        }                                                                                       \
        if (p.has_shift != 0u) {                                                                \
            v += LOAD(shift, m_base + c);                                                       \
        }                                                                                       \
        STORE(out, base + c, v);                                                                \
    }                                                                                           \
}                                                                                               \
                                                                                                \
kernel void group_norm_##SUFFIX(                                                                \
    const device T* x           [[buffer(0)]],                                                  \
    const device uchar* weight  [[buffer(1)]],                                                  \
    const device uchar* bias    [[buffer(2)]],                                                  \
    device T* out               [[buffer(3)]],                                                  \
    constant GroupNormParams& p [[buffer(4)]],                                                  \
    uint2 tgid                  [[threadgroup_position_in_grid]],                               \
    uint tid                    [[thread_index_in_threadgroup]],                                \
    uint2 tg_dims               [[threads_per_threadgroup]])                                    \
{                                                                                               \
    uint tg_size = tg_dims.x;                                                                   \
    uint g = tgid.x;                                                                            \
    uint n = tgid.y;                                                                            \
    if (g >= p.groups || n >= p.batch) return;                                                  \
    uint cpg = p.channels / p.groups;                                                           \
    uint group_elems = cpg * p.hw;                                                              \
    uint c_start = g * cpg;                                                                     \
    uint group_base = (n * p.channels + c_start) * p.hw;                                        \
    threadgroup float shared[256];                                                              \
    float sum = 0.0f;                                                                           \
    for (uint i = tid; i < group_elems; i += tg_size) {                                         \
        sum += LOAD(x, group_base + i);                                                         \
    }                                                                                           \
    shared[tid] = sum;                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {                             \
        if (tid < stride) shared[tid] += shared[tid + stride];                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    float mean = shared[0] / float(group_elems);                                                \
    float var_sum = 0.0f;                                                                       \
    for (uint i = tid; i < group_elems; i += tg_size) {                                         \
        float d = LOAD(x, group_base + i) - mean;                                               \
        var_sum += d * d;                                                                       \
    }                                                                                           \
    shared[tid] = var_sum;                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {                             \
        if (tid < stride) shared[tid] += shared[tid + stride];                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    float inv_std = rsqrt(shared[0] / float(group_elems) + p.eps);                              \
    for (uint i = tid; i < group_elems; i += tg_size) {                                         \
        uint c = c_start + (i / p.hw);                                                          \
        float v = (LOAD(x, group_base + i) - mean) * inv_std;                                   \
        if (p.has_weight != 0u) {                                                               \
            v *= load_any(weight, c, p.weight_dtype);                                           \
        }                                                                                       \
        if (p.has_bias != 0u) {                                                                 \
            v += load_any(bias, c, p.bias_dtype);                                               \
        }                                                                                       \
        if (p.apply_silu != 0u) {                                                               \
            v = silu_f32(v);                                                                    \
        }                                                                                       \
        STORE(out, group_base + i, v);                                                          \
    }                                                                                           \
}                                                                                               \
                                                                                                \
kernel void rope_split_half_##SUFFIX(                                                           \
    device T* x                [[buffer(0)]],                                                   \
    const device float* cos_t  [[buffer(1)]],                                                   \
    const device float* sin_t  [[buffer(2)]],                                                   \
    constant RopeParams& p     [[buffer(3)]],                                                   \
    uint gid                   [[thread_position_in_grid]])                                     \
{                                                                                               \
    uint half_rot = p.rotary_dim >> 1u;                                                         \
    uint total = p.batch * p.rot_seq * p.heads * half_rot;                                      \
    if (gid >= total) return;                                                                   \
    uint i = gid % half_rot;                                                                    \
    uint t = gid / half_rot;                                                                    \
    uint h = t % p.heads;                                                                       \
    t /= p.heads;                                                                               \
    uint s = t % p.rot_seq;                                                                     \
    uint b = t / p.rot_seq;                                                                     \
    uint base = b * p.batch_stride + s * p.seq_stride + h * p.head_dim;                         \
    uint tbl_off = s * p.cos_seq_stride + ((p.per_head != 0u) ? (h * p.cos_head_stride) : 0u) + i; \
    float c = cos_t[tbl_off];                                                                   \
    float sn = sin_t[tbl_off];                                                                  \
    float x0 = LOAD(x, base + i);                                                               \
    float x1 = LOAD(x, base + half_rot + i);                                                    \
    STORE(x, base + i,            x0 * c - x1 * sn);                                            \
    STORE(x, base + half_rot + i, x1 * c + x0 * sn);                                            \
}                                                                                               \
                                                                                                \
kernel void rope_interleaved_##SUFFIX(                                                          \
    device T* x                [[buffer(0)]],                                                   \
    const device float* cos_t  [[buffer(1)]],                                                   \
    const device float* sin_t  [[buffer(2)]],                                                   \
    constant RopeParams& p     [[buffer(3)]],                                                   \
    uint gid                   [[thread_position_in_grid]])                                     \
{                                                                                               \
    uint half_rot = p.rotary_dim >> 1u;                                                         \
    uint total = p.batch * p.rot_seq * p.heads * half_rot;                                      \
    if (gid >= total) return;                                                                   \
    uint i = gid % half_rot;                                                                    \
    uint t = gid / half_rot;                                                                    \
    uint h = t % p.heads;                                                                       \
    t /= p.heads;                                                                               \
    uint s = t % p.rot_seq;                                                                     \
    uint b = t / p.rot_seq;                                                                     \
    uint base = b * p.batch_stride + s * p.seq_stride + h * p.head_dim;                         \
    uint tbl_off = s * p.cos_seq_stride + ((p.per_head != 0u) ? (h * p.cos_head_stride) : 0u) + i; \
    float c = cos_t[tbl_off];                                                                   \
    float sn = sin_t[tbl_off];                                                                  \
    float x0 = LOAD(x, base + 2u * i);                                                          \
    float x1 = LOAD(x, base + 2u * i + 1u);                                                     \
    STORE(x, base + 2u * i,      x0 * c - x1 * sn);                                             \
    STORE(x, base + 2u * i + 1u, x0 * sn + x1 * c);                                             \
}                                                                                               \
                                                                                                \
kernel void sdpa_forward_##SUFFIX(                                                              \
    const device T* q          [[buffer(0)]],                                                   \
    const device T* k          [[buffer(1)]],                                                   \
    const device T* v          [[buffer(2)]],                                                   \
    device T* out              [[buffer(3)]],                                                   \
    constant SdpaParams& p     [[buffer(4)]],                                                   \
    uint3 tgid                 [[threadgroup_position_in_grid]],                                \
    uint tid                   [[thread_index_in_threadgroup]],                                 \
    uint simd_lane             [[thread_index_in_simdgroup]],                                   \
    uint simd_id               [[simdgroup_index_in_threadgroup]])                              \
{                                                                                               \
    /* 4 SIMD groups (128 threads) per threadgroup; each SIMD group owns 1 query row. */        \
    /* Supports head_dim <= 256 (optimal for 64 and 128) with tiled K/V in threadgroup SRAM. */ \
    constexpr uint BLOCK_N = 8u;                                                                \
    constexpr uint MAX_D   = 256u;                                                              \
    uint q_idx = tgid.x * 4u + simd_id;                                                         \
    uint h     = tgid.y;                                                                        \
    uint b     = tgid.z;                                                                        \
    if (b >= p.batch || h >= p.heads) return;                                                   \
    uint heads_per_kv = max(p.heads / max(p.kv_heads, 1u), 1u);                                 \
    uint kvh = h / heads_per_kv;                                                                \
    uint d = p.head_dim;                                                                        \
    uint elems = (d + 31u) / 32u;                                                               \
    float q_reg[8];                                                                             \
    float o_acc[8];                                                                             \
    bool valid_q = (q_idx < p.seq_q);                                                           \
    uint q_base = b * p.q_batch_stride + (valid_q ? q_idx : 0u) * p.q_seq_stride + h * d;       \
    for (uint e = 0u; e < elems; ++e) {                                                         \
        uint di = simd_lane + e * 32u;                                                          \
        q_reg[e] = (valid_q && di < d) ? (LOAD(q, q_base + di) * p.scale) : 0.0f;               \
        o_acc[e] = 0.0f;                                                                        \
    }                                                                                           \
    float m_i = -INFINITY;                                                                      \
    float l_i = 0.0f;                                                                           \
    uint causal_limit = (p.causal != 0u)                                                        \
        ? min(p.seq_k, q_idx + 1u + (p.seq_k > p.seq_q ? (p.seq_k - p.seq_q) : 0u))             \
        : p.seq_k;                                                                              \
    threadgroup float k_tile[BLOCK_N * MAX_D];                                                  \
    threadgroup float v_tile[BLOCK_N * MAX_D];                                                  \
    for (uint k_start = 0u; k_start < p.seq_k; k_start += BLOCK_N) {                            \
        uint tile_n = min(BLOCK_N, p.seq_k - k_start);                                          \
        uint total_load = tile_n * d;                                                           \
        for (uint idx = tid; idx < total_load; idx += 128u) {                                   \
            uint j = idx / d;                                                                   \
            uint di = idx - j * d;                                                              \
            uint k_pos = k_start + j;                                                           \
            uint k_off = b * p.k_batch_stride + k_pos * p.k_seq_stride + kvh * d + di;          \
            uint v_off = b * p.v_batch_stride + k_pos * p.v_seq_stride + kvh * d + di;          \
            k_tile[j * d + di] = LOAD(k, k_off);                                                \
            v_tile[j * d + di] = LOAD(v, v_off);                                                \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
        if (valid_q) {                                                                          \
            for (uint j = 0u; j < tile_n; ++j) {                                                \
                uint k_pos = k_start + j;                                                       \
                if (k_pos >= causal_limit) break;                                               \
                float dot = 0.0f;                                                               \
                for (uint e = 0u; e < elems; ++e) {                                             \
                    uint di = simd_lane + e * 32u;                                              \
                    if (di < d) {                                                               \
                        dot += q_reg[e] * k_tile[j * d + di];                                   \
                    }                                                                           \
                }                                                                               \
                float score = simd_sum(dot);                                                    \
                float m_new = max(m_i, score);                                                  \
                float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);                     \
                float prob  = exp(score - m_new);                                               \
                l_i = l_i * alpha + prob;                                                       \
                for (uint e = 0u; e < elems; ++e) {                                             \
                    uint di = simd_lane + e * 32u;                                              \
                    if (di < d) {                                                               \
                        o_acc[e] = o_acc[e] * alpha + prob * v_tile[j * d + di];                \
                    }                                                                           \
                }                                                                               \
                m_i = m_new;                                                                    \
            }                                                                                   \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    if (valid_q) {                                                                              \
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;                                       \
        uint o_base = b * p.out_batch_stride + q_idx * p.out_seq_stride + h * d;                \
        for (uint e = 0u; e < elems; ++e) {                                                     \
            uint di = simd_lane + e * 32u;                                                      \
            if (di < d) {                                                                       \
                STORE(out, o_base + di, o_acc[e] * inv_l);                                      \
            }                                                                                   \
        }                                                                                       \
    }                                                                                           \
}                                                                                               \
                                                                                                \
kernel void gemm_tiled_##SUFFIX(                                                                \
    const device T* A          [[buffer(0)]],                                                   \
    const device T* B          [[buffer(1)]],                                                   \
    const device uchar* bias   [[buffer(2)]],                                                   \
    device T* C                [[buffer(3)]],                                                   \
    constant GemmParams& p     [[buffer(4)]],                                                   \
    uint2 tgid                 [[threadgroup_position_in_grid]],                                \
    uint2 ltid                 [[thread_position_in_threadgroup]])                              \
{                                                                                               \
    /* C[M, N] = A[M, K] * B[N, K]^T + bias?[N], 16x16 tiled FP32 accumulation. */              \
    constexpr uint TILE = 16u;                                                                  \
    threadgroup float As[TILE][TILE];                                                           \
    threadgroup float Bs[TILE][TILE];                                                           \
    uint row = tgid.y * TILE + ltid.y;                                                          \
    uint col = tgid.x * TILE + ltid.x;                                                          \
    float acc = 0.0f;                                                                           \
    for (uint k0 = 0u; k0 < p.k; k0 += TILE) {                                                  \
        uint a_col = k0 + ltid.x;                                                               \
        uint b_k   = k0 + ltid.y;                                                               \
        As[ltid.y][ltid.x] = (row < p.m && a_col < p.k) ? LOAD(A, row * p.k + a_col) : 0.0f;    \
        Bs[ltid.y][ltid.x] = (col < p.n && b_k < p.k)   ? LOAD(B, col * p.k + b_k)   : 0.0f;    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
        for (uint kk = 0u; kk < TILE; ++kk) {                                                   \
            acc = fma(As[ltid.y][kk], Bs[kk][ltid.x], acc);                                     \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    if (row < p.m && col < p.n) {                                                               \
        if (p.has_bias != 0u) {                                                                 \
            acc += load_any(bias, col, p.bias_dtype);                                           \
        }                                                                                       \
        STORE(C, row * p.n + col, acc);                                                         \
    }                                                                                           \
}                                                                                               \
                                                                                                \
kernel void im2col_2d_##SUFFIX(                                                                 \
    const device T* x          [[buffer(0)]],                                                   \
    device T* col              [[buffer(1)]],                                                   \
    constant Im2ColParams& p   [[buffer(2)]],                                                   \
    uint gid                   [[thread_position_in_grid]])                                     \
{                                                                                               \
    uint k_cols = p.c_in * p.kh * p.kw;                                                         \
    uint spatial = p.h_out * p.w_out;                                                           \
    uint total = p.n * spatial * k_cols;                                                        \
    if (gid >= total) return;                                                                   \
    uint kc = gid % k_cols;                                                                     \
    uint row = gid / k_cols;                                                                    \
    uint kw_i = kc % p.kw;                                                                      \
    uint tmp_k = kc / p.kw;                                                                     \
    uint kh_i = tmp_k % p.kh;                                                                   \
    uint ci = tmp_k / p.kh;                                                                     \
    uint ow = row % p.w_out;                                                                    \
    uint tmp_r = row / p.w_out;                                                                 \
    uint oh = tmp_r % p.h_out;                                                                  \
    uint ni = tmp_r / p.h_out;                                                                  \
    int ih = int(oh * p.stride_h + kh_i * p.dil_h) - int(p.pad_h);                              \
    int iw = int(ow * p.stride_w + kw_i * p.dil_w) - int(p.pad_w);                              \
    float val = 0.0f;                                                                           \
    if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {                           \
        uint src_idx = ((ni * p.c_in + ci) * p.h_in + uint(ih)) * p.w_in + uint(iw);            \
        val = LOAD(x, src_idx);                                                                 \
    }                                                                                           \
    STORE(col, gid, val);                                                                       \
}

DEFINE_STRASSEN_KERNELS(bf16, ushort, load_bf16, store_bf16)
DEFINE_STRASSEN_KERNELS(f16,  half,   load_f16,  store_f16)
DEFINE_STRASSEN_KERNELS(f32,  float,  load_f32,  store_f32)

// ---------------------------------------------------------------------------
// High-throughput `simdgroup_matrix` MMA GEMM (`gemm_sgm_*`) & Skinny-M GEMV
// (`gemv_simd_*`) + `simdgroup_matrix` FlashAttention (`flash_sdpa_sgm_*`)
// ---------------------------------------------------------------------------

#define DEFINE_GEMV_SIMD(SUFFIX, T, LOAD, STORE)                                                \
kernel void gemv_simd_##SUFFIX(                                                                 \
    const device T* A          [[buffer(0)]],                                                   \
    const device T* B          [[buffer(1)]],                                                   \
    const device uchar* bias   [[buffer(2)]],                                                   \
    device T* C                [[buffer(3)]],                                                   \
    constant GemmParams& p     [[buffer(4)]],                                                   \
    uint tgid                  [[threadgroup_position_in_grid]],                                \
    uint simd_lane             [[thread_index_in_simdgroup]],                                   \
    uint simd_id               [[simdgroup_index_in_threadgroup]])                              \
{                                                                                               \
    uint col = tgid * 4u + simd_id;                                                             \
    if (col >= p.n) return;                                                                     \
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};                            \
    uint b_base = col * p.k;                                                                    \
    for (uint kk = simd_lane; kk < p.k; kk += 32u) {                                            \
        float bv = LOAD(B, b_base + kk);                                                        \
        for (uint rm = 0u; rm < p.m; ++rm) {                                                    \
            acc[rm] = fma(LOAD(A, rm * p.k + kk), bv, acc[rm]);                                 \
        }                                                                                       \
    }                                                                                           \
    float b_val = (p.has_bias != 0u) ? load_any(bias, col, p.bias_dtype) : 0.0f;                \
    for (uint rm = 0u; rm < p.m; ++rm) {                                                        \
        float sum = simd_sum(acc[rm]);                                                          \
        if (simd_lane == 0u) {                                                                  \
            STORE(C, rm * p.n + col, sum + b_val);                                              \
        }                                                                                       \
    }                                                                                           \
}

DEFINE_GEMV_SIMD(bf16, ushort, load_bf16, store_bf16)
DEFINE_GEMV_SIMD(f16,  half,   load_f16,  store_f16)
DEFINE_GEMV_SIMD(f32,  float,  load_f32,  store_f32)

#endif  // !STRASSEN_METAL_A9_ONLY

// `simdgroup_matrix` MMA GEMM (64x64 output tile, 4 simdgroups = 128 threads, 2x2 simdgroup layout).
// `MMA_T` is `half` (f16), `float` (bf16_a7 / f32), or `bfloat` (bf16_a9 on Apple9+).
#define DEFINE_GEMM_SGM(NAME, T, MMA_T, BK_VAL, LOAD_TO_MMA, STORE_F32)                         \
kernel void gemm_sgm_##NAME(                                                                    \
    const device T* A          [[buffer(0)]],                                                   \
    const device T* B          [[buffer(1)]],                                                   \
    const device uchar* bias   [[buffer(2)]],                                                   \
    device T* C                [[buffer(3)]],                                                   \
    constant GemmParams& p     [[buffer(4)]],                                                   \
    uint2 tgid                 [[threadgroup_position_in_grid]],                                \
    uint tid                   [[thread_index_in_threadgroup]],                                 \
    uint simd_lane             [[thread_index_in_simdgroup]],                                   \
    uint simd_id               [[simdgroup_index_in_threadgroup]])                              \
{                                                                                               \
    constexpr uint BM = 64u;                                                                    \
    constexpr uint BN = 64u;                                                                    \
    constexpr uint BK = BK_VAL;                                                                 \
    constexpr uint STRIDE = BK + 4u;                                                            \
    threadgroup MMA_T As[BM][STRIDE];                                                           \
    threadgroup MMA_T Bs[BN][STRIDE];                                                           \
    threadgroup float stage[4][8][8];                                                           \
    uint block_m = tgid.y * BM;                                                                 \
    uint block_n = tgid.x * BN;                                                                 \
    uint warp_m = (simd_id >> 1u) * 32u;                                                        \
    uint warp_n = (simd_id & 1u) * 32u;                                                         \
    simdgroup_float8x8 acc[4][4];                                                               \
    for (uint mi = 0u; mi < 4u; ++mi) {                                                         \
        for (uint ni = 0u; ni < 4u; ++ni) {                                                     \
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                      \
        }                                                                                       \
    }                                                                                           \
    constexpr uint TILE_ELEMS = BM * BK;                                                        \
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {                                                    \
        for (uint idx = tid; idx < TILE_ELEMS; idx += 128u) {                                   \
            uint r = idx / BK;                                                                  \
            uint c = idx - r * BK;                                                              \
            uint gm = block_m + r;                                                              \
            uint gn = block_n + r;                                                              \
            uint gk = k0 + c;                                                                   \
            As[r][c] = (gm < p.m && gk < p.k) ? LOAD_TO_MMA(A, gm * p.k + gk) : MMA_T(0.0f);    \
            Bs[r][c] = (gn < p.n && gk < p.k) ? LOAD_TO_MMA(B, gn * p.k + gk) : MMA_T(0.0f);    \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
        for (uint ks = 0u; ks < BK; ks += 8u) {                                                 \
            simdgroup_matrix<MMA_T, 8, 8> a_frag[4];                                            \
            simdgroup_matrix<MMA_T, 8, 8> b_frag[4];                                            \
            for (uint mi = 0u; mi < 4u; ++mi) {                                                 \
                simdgroup_load(a_frag[mi], &As[warp_m + mi * 8u][ks], STRIDE);                  \
            }                                                                                   \
            for (uint ni = 0u; ni < 4u; ++ni) {                                                 \
                simdgroup_load(b_frag[ni], &Bs[warp_n + ni * 8u][ks], STRIDE,                   \
                               ulong2(0u, 0u), true);                                           \
            }                                                                                   \
            for (uint mi = 0u; mi < 4u; ++mi) {                                                 \
                for (uint ni = 0u; ni < 4u; ++ni) {                                             \
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni],          \
                                                  acc[mi][ni]);                                 \
                }                                                                               \
            }                                                                                   \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    for (uint mi = 0u; mi < 4u; ++mi) {                                                         \
        for (uint ni = 0u; ni < 4u; ++ni) {                                                     \
            simdgroup_store(acc[mi][ni], &stage[simd_id][0][0], 8u);                            \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                      \
            for (uint pass = 0u; pass < 2u; ++pass) {                                           \
                uint elem = simd_lane + pass * 32u;                                             \
                uint lr = elem >> 3u;                                                           \
                uint lc = elem & 7u;                                                            \
                uint gm = block_m + warp_m + mi * 8u + lr;                                      \
                uint gn = block_n + warp_n + ni * 8u + lc;                                      \
                if (gm < p.m && gn < p.n) {                                                     \
                    float v = stage[simd_id][lr][lc];                                           \
                    if (p.has_bias != 0u) {                                                     \
                        v += load_any(bias, gn, p.bias_dtype);                                  \
                    }                                                                           \
                    STORE_F32(C, gm * p.n + gn, v);                                             \
                }                                                                               \
            }                                                                                   \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                      \
        }                                                                                       \
    }                                                                                           \
}

#ifndef STRASSEN_METAL_A9_ONLY
inline float load_bf16_to_f32(const device ushort* ptr, uint idx) { return load_bf16(ptr, idx); }
inline half  load_f16_to_half(const device half* ptr, uint idx)   { return ptr[idx]; }
inline float load_f32_to_f32(const device float* ptr, uint idx)   { return ptr[idx]; }

DEFINE_GEMM_SGM(bf16_a7, ushort, float, 16u, load_bf16_to_f32, store_bf16)
DEFINE_GEMM_SGM(f16,     half,   half,  32u, load_f16_to_half, store_f16)
DEFINE_GEMM_SGM(f32,     float,  float, 16u, load_f32_to_f32,  store_f32)
#endif

// `simdgroup_matrix` FlashAttention (BQ = 32, head_dim <= 128, GQA + bottom-right causal mask).
// 4 simdgroups (128 threads); each simdgroup owns 8 query rows across all head_dim <= 128.
#define DEFINE_FLASH_SDPA_SGM(NAME, T, MMA_T, BK_VAL, LOAD_F32, TO_MMA, STORE_F32)              \
kernel void flash_sdpa_sgm_##NAME(                                                              \
    const device T* q          [[buffer(0)]],                                                   \
    const device T* k          [[buffer(1)]],                                                   \
    const device T* v          [[buffer(2)]],                                                   \
    device T* out              [[buffer(3)]],                                                   \
    constant SdpaParams& p     [[buffer(4)]],                                                   \
    uint3 tgid                 [[threadgroup_position_in_grid]],                                \
    uint tid                   [[thread_index_in_threadgroup]],                                 \
    uint simd_lane             [[thread_index_in_simdgroup]],                                   \
    uint simd_id               [[simdgroup_index_in_threadgroup]])                              \
{                                                                                               \
    constexpr uint BQ = 32u;                                                                    \
    constexpr uint BK = BK_VAL;                                                                 \
    constexpr uint D_MAX = 128u;                                                                \
    uint q_block = tgid.x * BQ;                                                                 \
    uint h       = tgid.y;                                                                      \
    uint b       = tgid.z;                                                                      \
    if (b >= p.batch || h >= p.heads) return;                                                   \
    uint heads_per_kv = max(p.heads / max(p.kv_heads, 1u), 1u);                                 \
    uint kvh = h / heads_per_kv;                                                                \
    uint d = p.head_dim;                                                                        \
    uint d_tiles = (d + 7u) >> 3u;                                                              \
    uint r_base = simd_id * 8u;                                                                 \
    threadgroup MMA_T Q_tile[BQ][D_MAX];                                                        \
    threadgroup MMA_T KV_tile[BK][D_MAX];                                                       \
    threadgroup float S_tile[BQ][BK];                                                           \
    threadgroup MMA_T P_tile[BQ][BK];                                                           \
    threadgroup float o_stage[4][8][8];                                                         \
    threadgroup float row_m[BQ];                                                                \
    threadgroup float row_l[BQ];                                                                \
    threadgroup float row_alpha[BQ];                                                            \
    if (tid < BQ) {                                                                             \
        row_m[tid] = -INFINITY;                                                                 \
        row_l[tid] = 0.0f;                                                                      \
        row_alpha[tid] = 1.0f;                                                                  \
    }                                                                                           \
    for (uint idx = tid; idx < BQ * D_MAX; idx += 128u) {                                       \
        uint r = idx / D_MAX;                                                                   \
        uint di = idx - r * D_MAX;                                                              \
        uint q_idx = q_block + r;                                                               \
        float qv = (q_idx < p.seq_q && di < d)                                                  \
            ? (LOAD_F32(q, b * p.q_batch_stride + q_idx * p.q_seq_stride + h * d + di)          \
               * p.scale)                                                                       \
            : 0.0f;                                                                             \
        Q_tile[r][di] = TO_MMA(qv);                                                             \
    }                                                                                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
    simdgroup_float8x8 o_acc[16];                                                               \
    for (uint kd = 0u; kd < d_tiles; ++kd) {                                                    \
        o_acc[kd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                            \
    }                                                                                           \
    uint causal_shift = (p.seq_k > p.seq_q) ? (p.seq_k - p.seq_q) : 0u;                         \
    uint block_k_limit = (p.causal != 0u)                                                       \
        ? min(p.seq_k, q_block + BQ + causal_shift)                                             \
        : p.seq_k;                                                                              \
    for (uint k_start = 0u; k_start < block_k_limit; k_start += BK) {                           \
        for (uint idx = tid; idx < BK * D_MAX; idx += 128u) {                                   \
            uint j = idx / D_MAX;                                                               \
            uint di = idx - j * D_MAX;                                                          \
            uint k_pos = k_start + j;                                                           \
            float kv = (k_pos < p.seq_k && di < d)                                              \
                ? LOAD_F32(k, b * p.k_batch_stride + k_pos * p.k_seq_stride + kvh * d + di)     \
                : 0.0f;                                                                         \
            KV_tile[j][di] = TO_MMA(kv);                                                        \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
        constexpr uint K_TILES = BK / 8u;                                                       \
        for (uint kb = 0u; kb < K_TILES; ++kb) {                                                \
            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);         \
            for (uint kd = 0u; kd < d_tiles; ++kd) {                                            \
                simdgroup_matrix<MMA_T, 8, 8> q_frag;                                           \
                simdgroup_matrix<MMA_T, 8, 8> k_frag;                                           \
                simdgroup_load(q_frag, &Q_tile[r_base][kd * 8u], D_MAX);                        \
                simdgroup_load(k_frag, &KV_tile[kb * 8u][kd * 8u], D_MAX,                       \
                               ulong2(0u, 0u), true);                                           \
                simdgroup_multiply_accumulate(s_acc, q_frag, k_frag, s_acc);                    \
            }                                                                                   \
            simdgroup_store(s_acc, &S_tile[r_base][kb * 8u], BK);                               \
        }                                                                                       \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                          \
        for (uint r = 0u; r < 8u; ++r) {                                                        \
            uint lr = r_base + r;                                                               \
            uint q_idx = q_block + lr;                                                          \
            uint causal_lim = (p.causal != 0u)                                                  \
                ? min(p.seq_k, q_idx + 1u + causal_shift)                                       \
                : p.seq_k;                                                                      \
            bool valid_k = (q_idx < p.seq_q) && (simd_lane < BK)                                \
                && ((k_start + simd_lane) < causal_lim);                                        \
            float s_val = valid_k ? S_tile[lr][simd_lane] : -INFINITY;                          \
            float r_max = simd_max(s_val);                                                      \
            float m_old = row_m[lr];                                                            \
            float m_new = max(m_old, r_max);                                                    \
            float alpha = (m_old == -INFINITY || m_new == -INFINITY)                            \
                ? 0.0f : exp(m_old - m_new);                                                    \
            float prob = (valid_k && m_new != -INFINITY) ? exp(s_val - m_new) : 0.0f;           \
            float r_sum = simd_sum(prob);                                                       \
            if (simd_lane == 0u) {                                                              \
                row_m[lr] = m_new;                                                              \
                row_l[lr] = row_l[lr] * alpha + r_sum;                                          \
                row_alpha[lr] = alpha;                                                          \
            }                                                                                   \
            if (simd_lane < BK) {                                                               \
                P_tile[lr][simd_lane] = TO_MMA(prob);                                           \
            }                                                                                   \
        }                                                                                       \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                          \
        for (uint kd = 0u; kd < d_tiles; ++kd) {                                                \
            simdgroup_store(o_acc[kd], &o_stage[simd_id][0][0], 8u);                            \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                      \
            for (uint pass = 0u; pass < 2u; ++pass) {                                           \
                uint elem = simd_lane + pass * 32u;                                             \
                uint rr = elem >> 3u;                                                           \
                uint cc = elem & 7u;                                                            \
                o_stage[simd_id][rr][cc] *= row_alpha[r_base + rr];                             \
            }                                                                                   \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                      \
            simdgroup_load(o_acc[kd], &o_stage[simd_id][0][0], 8u);                             \
            simdgroup_barrier(mem_flags::mem_threadgroup);                                      \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
        for (uint idx = tid; idx < BK * D_MAX; idx += 128u) {                                   \
            uint j = idx / D_MAX;                                                               \
            uint di = idx - j * D_MAX;                                                          \
            uint k_pos = k_start + j;                                                           \
            float vv = (k_pos < p.seq_k && di < d)                                              \
                ? LOAD_F32(v, b * p.v_batch_stride + k_pos * p.v_seq_stride + kvh * d + di)     \
                : 0.0f;                                                                         \
            KV_tile[j][di] = TO_MMA(vv);                                                        \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
        for (uint kd = 0u; kd < d_tiles; ++kd) {                                                \
            for (uint kb = 0u; kb < K_TILES; ++kb) {                                            \
                simdgroup_matrix<MMA_T, 8, 8> p_frag;                                           \
                simdgroup_matrix<MMA_T, 8, 8> v_frag;                                           \
                simdgroup_load(p_frag, &P_tile[r_base][kb * 8u], BK);                           \
                simdgroup_load(v_frag, &KV_tile[kb * 8u][kd * 8u], D_MAX);                      \
                simdgroup_multiply_accumulate(o_acc[kd], p_frag, v_frag, o_acc[kd]);            \
            }                                                                                   \
        }                                                                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
    }                                                                                           \
    for (uint kd = 0u; kd < d_tiles; ++kd) {                                                    \
        simdgroup_store(o_acc[kd], &o_stage[simd_id][0][0], 8u);                                \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                          \
        for (uint pass = 0u; pass < 2u; ++pass) {                                               \
            uint elem = simd_lane + pass * 32u;                                                 \
            uint rr = elem >> 3u;                                                               \
            uint cc = elem & 7u;                                                                \
            uint q_idx = q_block + r_base + rr;                                                 \
            uint di = kd * 8u + cc;                                                             \
            if (q_idx < p.seq_q && di < d) {                                                    \
                float l = row_l[r_base + rr];                                                   \
                float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;                                   \
                uint o_off = b * p.out_batch_stride + q_idx * p.out_seq_stride + h * d + di;    \
                STORE_F32(out, o_off, o_stage[simd_id][rr][cc] * inv_l);                        \
            }                                                                                   \
        }                                                                                       \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                          \
    }                                                                                           \
}

#ifndef STRASSEN_METAL_A9_ONLY
inline float to_f32_mma(float v) { return v; }
inline half  to_f16_mma(float v) { return half(v); }

DEFINE_FLASH_SDPA_SGM(bf16_a7, ushort, float, 16u, load_bf16, to_f32_mma, store_bf16)
DEFINE_FLASH_SDPA_SGM(f16,     half,   half,  32u, load_f16,  to_f16_mma, store_f16)
DEFINE_FLASH_SDPA_SGM(f32,     float,  float, 16u, load_f32,  to_f32_mma, store_f32)
#endif  // !STRASSEN_METAL_A9_ONLY

// ---------------------------------------------------------------------------
// Apple9+ (M3/M4/M5) native hardware `bfloat` (`simdgroup_bfloat8x8`) kernels
// Compiled into the universal `.metallib` via `-std=metal3.1 -DSTRASSEN_METAL_NATIVE_BF16=1`
// and at runtime via `MetalContext` when `supports_apple9()` is true.
// ---------------------------------------------------------------------------
#if defined(STRASSEN_METAL_NATIVE_BF16) && defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline bfloat load_bf16_to_bfloat(const device ushort* ptr, uint idx) {
    return as_type<bfloat>(ptr[idx]);
}
inline bfloat to_bf16_mma(float v) { return bfloat(v); }

DEFINE_GEMM_SGM(bf16_a9, ushort, bfloat, 32u, load_bf16_to_bfloat, store_bf16)
DEFINE_FLASH_SDPA_SGM(bf16_a9, ushort, bfloat, 32u, load_bf16, to_bf16_mma, store_bf16)
#endif
