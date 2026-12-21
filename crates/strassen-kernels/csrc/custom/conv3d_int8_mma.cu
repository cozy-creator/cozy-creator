// SPDX-License-Identifier: Apache-2.0
// `_kernels._conv`'s int8-convrot launchers (cr-327, `conv8.cuh`): C entry points the binding (`../conv.cpp`) calls with
// raw device pointers. `config` names a tile shape the Python side picks by tensor-core family (`accel.fusion._conv8`).
// Imported from cozy-runtime commit b0aa48046191e42d6f70b10334f1e1b95dc15e3c (`kernels/csrc/conv/conv8.cu`).
#include "export.h"
#include "kernel_table.hpp"
#include "conv3d_int8_mma.cuh"

namespace {

// -1 when the config does not serve the shape (input channels not whole K steps) or this card's shared memory.
template <typename OutT, int BM, int BN, int BK, int WM, int WN, int STAGES>
int run(const conv8::ConvParams &p, cudaStream_t stream) {
  if (!conv8::conv_fits<BK, STAGES>(p.C)) return -1;
  int device = 0;
  const cudaError_t init_err =
      strassen::kernels::ensure_kernel_attrs_for_current_device(stream, &device);
  if (init_err != cudaSuccess) return static_cast<int>(init_err);
  const int optin = strassen::kernels::device_max_optin_smem(device);
  if (optin <= 0 || conv8::conv_smem<OutT, BM, BN, BK, WM, WN, STAGES>() > static_cast<size_t>(optin)) return -1;
  return conv8::launch_conv<OutT, BM, BN, BK, WM, WN, STAGES>(p, stream);
}

template <typename OutT>
int conv_config(const conv8::ConvParams &p, int config, cudaStream_t stream) {
  switch (config) {
    // 128x128 output tiles, eight 64x32 warps: K steps of 128 bytes in three stages (99 KB, every card), or of
    // 64 bytes in four (65 KB), or of 128 bytes in four (132 KB: sm80, sm90 and sm100's larger shared memory).
    case 0: return run<OutT, 128, 128, 128, 64, 32, 3>(p, stream);
    case 1: return run<OutT, 128, 128, 64, 64, 32, 4>(p, stream);
    case 2: return run<OutT, 128, 128, 128, 64, 32, 4>(p, stream);
    default: return -1;
  }
}

}  // namespace

// 0 when it ran, -1 when `config` does not serve the shape on this card, else CUDA's error.
extern "C" int conv3d_int8_mma_impl(const int8_t *x, const float *xs, const int8_t *w, const float *ws, const float *bias,
                          const void *res, void *out, int n, int d, int h, int wd, int c, int k, int t, int r, int s,
                          int pt, int pr, int ps, int z, int p, int q, bool ws_tap, bool half, int config,
                          cudaStream_t stream) {
  conv8::ConvParams prm{};
  prm.x = x, prm.xs = xs, prm.w = w, prm.ws = ws, prm.bias = bias, prm.res = res, prm.out = out;
  prm.N = n, prm.D = d, prm.H = h, prm.W = wd, prm.C = c, prm.K = k, prm.T = t, prm.R = r, prm.S = s;
  prm.pt = pt, prm.pr = pr, prm.ps = ps, prm.Z = z, prm.P = p, prm.Q = q, prm.M = n * z * p * q;
  prm.ws_tap = ws_tap ? 1 : 0;
  return half ? conv_config<__half>(prm, config, stream) : conv_config<__nv_bfloat16>(prm, config, stream);
}

extern "C" int group_norm_stats_int8_workspace_bytes(int n, int64_t voxels, int c, int groups, int sms,
                                                     size_t *out_bytes) {
  if (out_bytes == nullptr || n < 0 || voxels < 0 || c <= 0 || (c % 8) != 0 || groups <= 0 ||
      (c % groups) != 0 || ((c / groups) % 8) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (n == 0 || voxels == 0) {
    *out_bytes = 0;
    return static_cast<int>(cudaSuccess);
  }
  if (c / 8 > 256) {
    *out_bytes = 0;
    return static_cast<int>(cudaErrorNotSupported);
  }
  *out_bytes = conv8::gn_stats_workspace_bytes(n, voxels, c, groups, sms);
  return static_cast<int>(cudaSuccess);
}

extern "C" int group_norm_stats_int8(const void *x, double *acc, void *workspace, size_t workspace_bytes,
                                     int n, int64_t voxels, int c, int groups, bool half, int sms,
                                     cudaStream_t stream) {
  return half ? conv8::launch_gn_stats<__half>(static_cast<const __half *>(x), acc, workspace, workspace_bytes,
                                               n, voxels, c, groups, sms, stream)
              : conv8::launch_gn_stats<__nv_bfloat16>(static_cast<const __nv_bfloat16 *>(x), acc, workspace,
                                                      workspace_bytes, n, voxels, c, groups, sms, stream);
}

extern "C" int group_norm_silu_quantize_int8_impl(const void *x, const float *a, const float *b, int8_t *q, float *qs, int64_t voxels,
                                int64_t per_n, bool silu, bool half, int sms, cudaStream_t stream) {
  return half ? conv8::launch_norm_quant<__half>(static_cast<const __half *>(x), a, b, q, qs, voxels, per_n, silu,
                                                 true, sms, stream)
              : conv8::launch_norm_quant<__nv_bfloat16>(static_cast<const __nv_bfloat16 *>(x), a, b, q, qs, voxels,
                                                        per_n, silu, true, sms, stream);
}

extern "C" int temporal_conv_quantize_int8(const void *x, const float *a, const float *b, const float *w, const float *bias,
                                   int8_t *q, float *qs, int n, int t, int hw, bool half, int sms, cudaStream_t stream) {
  return half ? conv8::launch_temporal_quant<__half, 5>(static_cast<const __half *>(x), a, b, w, bias, q, qs, n, t, hw,
                                                        sms, stream)
              : conv8::launch_temporal_quant<__nv_bfloat16, 5>(static_cast<const __nv_bfloat16 *>(x), a, b, w, bias, q,
                                                               qs, n, t, hw, sms, stream);
}

extern "C" {

STRASSEN_EXPORT int conv3d_int8_mma(
    const int8_t *x,
    const float *xs,
    const int8_t *w,
    const float *ws,
    const float *bias,
    const void *res,
    void *out,
    int n,
    int d,
    int h,
    int wd,
    int c,
    int k,
    int t,
    int r,
    int s,
    int pt,
    int pr,
    int ps,
    int z,
    int p,
    int q,
    bool ws_tap,
    bool half,
    int config,
    cudaStream_t stream) {
  return conv3d_int8_mma_impl(
      x, xs, w, ws, bias, res, out, n, d, h, wd, c, k, t, r, s, pt, pr, ps, z, p, q, ws_tap, half,
      config, stream);
}

STRASSEN_EXPORT int group_norm_silu_quantize_int8(
    const void *x,
    const float *a,
    const float *b,
    int8_t *q,
    float *qs,
    int64_t voxels,
    int64_t per_n,
    bool silu,
    bool half,
    int sms,
    cudaStream_t stream) {
  return group_norm_silu_quantize_int8_impl(x, a, b, q, qs, voxels, per_n, silu, half, sms, stream);
}

}  // extern "C"
