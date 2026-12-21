// SPDX-License-Identifier: Apache-2.0
// Cozy Metal (MSL 3.1) bridge & LLM kernels linked alongside `kernels.metal` and unmodified
// MIT `ggml-metal` (`b13235`) into universal `strassen_kernels_apple.metallib`.
// Dtype codes (matching `kernels.metal` / `metal_ffi.rs`): 0=BF16(ushort), 1=F16, 2=F32, 3=F8_E4M3.

#include <metal_stdlib>
using namespace metal;

constant uint DTYPE_BF16 = 0u, DTYPE_F16 = 1u, DTYPE_F32 = 2u, DTYPE_F8_E4M3 = 3u;
struct BlockQ8_1 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must match ggml block_q8_1");

inline float bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16u); }
inline ushort f32_to_bf16(float x) {
    uint b = as_type<uint>(x);
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u) return ushort((b >> 16u) | 0x0040u);
    return ushort((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u);
}
inline float load_any(const device uchar* raw, ulong i, uint dt) {
    if (dt == DTYPE_BF16) return bf16_to_f32(reinterpret_cast<const device ushort*>(raw)[i]);
    if (dt == DTYPE_F16)  return float(reinterpret_cast<const device half*>(raw)[i]);
    return reinterpret_cast<const device float*>(raw)[i];
}
inline uchar f32_to_f8_e4m3fn(float x) {
    uchar s = signbit(x) ? 0x80u : 0u; x = fabs(x);
    if (isnan(x)) return 0x7Fu;
    if (x == 0.0f) return s;
    if (isinf(x) || x >= 448.0f) return s | 0x7Eu;
    if (x < 0.015625f) return s | uchar(int(rint(x * 512.0f)));
    int e = 0; float m = frexp(x, e) * 2.0f; int ee = e + 6, em = int(rint((m - 1.0f) * 8.0f));
    if (em == 8) { em = 0; ee += 1; }
    return (ee > 15 || (ee == 15 && em > 6)) ? (s | 0x7Eu) : (s | uchar(ee << 3) | uchar(em));
}
inline float exact_sigmoid_f32(float v) { float ev = exp(v >= 0.0f ? -v : v); return v >= 0.0f ? (1.0f / (1.0f + ev)) : (ev / (1.0f + ev)); }
inline float exact_softplus_f32(float v) { return v > 20.0f ? v : (v < -20.0f ? exp(v) : log(1.0f + exp(v))); }
inline float erf_approx_f32(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f, ax = fabs(x), t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - poly * exp(-ax * ax));
}
inline float apply_unary_f32(float v, uint mode, float alpha) {
    switch (mode) {
        case 0u: return max(v, 0.0f);
        case 1u: return 0.5f * v * (1.0f + erf_approx_f32(v * 0.7071067811865475f));
        case 2u: return exact_sigmoid_f32(v);
        case 3u: return 2.0f * exact_sigmoid_f32(v);
        case 4u: return (v >= 0.0f) ? v : v * alpha;
        case 5u: return exact_softplus_f32(v);
        case 6u: return 0.5f * v * (1.0f + tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        default: return v;
    }
}
inline void store_q8_1_block(device BlockQ8_1& blk, float y, uint sl) {
    float d = simd_max(fabs(y)) / 127.0f;
    int q = (d > 0.0f) ? int(round(y / d)) : 0, qs = simd_sum(q);
    blk.qs[sl] = int8_t(q);
    if (sl == 0u) blk.ds = half2(half(d), half(d * float(qs)));
}
inline void write_half_le(device uchar* blk, float d) {
    ushort bits = as_type<ushort>(half(d)); blk[0] = uchar(bits & 0xFFu); blk[1] = uchar(bits >> 8u);
}
inline float tg_reduce_sum(float val, threadgroup float* s_sg, uint sl, uint sid, uint nsg) {
    val = simd_sum(val);
    if (sl == 0u) s_sg[sid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0u) { float tot = simd_sum((sl < nsg) ? s_sg[sl] : 0.0f); if (sl == 0u) s_sg[0] = tot; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_sg[0];
}
inline void simd_argmax(thread float& bv, thread int& bi) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(bv, off); int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
}

struct BridgeElemParams { uint count; uint mode; float alpha; float beta; };
struct CopyStridedU8Params { uint count; uint ndim; uint shape[6]; uint src_strides[6]; uint dst_strides[6]; };
struct DequantQ8_1Params { uint nrows; uint ncols; uint nblocks_padded; uint _p0; };
struct QuantizeQ8_1Params { uint x_dtype; uint ne00; uint ne0_padded; uint ne1; uint ne2; uint ne3; uint _p0; uint _p1; ulong s01; ulong s02; ulong s03; };
struct RmsNormQ8_1Params { uint nrows; uint ncols; uint nblocks_padded; uint weight_dtype; uint has_weight; uint add_one_offset; uint has_norm_out; float eps; };
struct SetKvMaxParams { int n_seqs; int ntiles_x; int n_q; int kv_capacity; uint has_mask; uint _p0; uint _p1; uint _p2; };
struct KvScatterParams { int kv_type; int n_q; int n_head_kv; int head_dim; int kv_capacity; int is_ring; int _p0; int _p1; };
struct QsaParams { int m; int indexer_dim; int pool_size; int top_k_blocks; int kv_capacity; int num_pools; int _p0; int _p1; };
struct SsmConvStateParams {
    int64_t state_sc; int64_t state_sj; int64_t state_ss; int64_t cols_ss; int64_t x_st; int64_t x_ss;
    int64_t store_sc; int64_t store_sj; int64_t store_ss; int64_t n_dst; int64_t conv_w_nb1; int64_t silu_dst_nb1; int64_t silu_dst_nb2;
    int nr; int n_t; int n_s; int d_conv; uint has_cols; uint _p0; uint _p1;
};
struct L2NormParams { uint rows; uint cols; float eps; uint _p0; };
struct GdnDecayGateParams { uint rows; uint num_v_heads; uint a_log_dtype; uint dt_bias_dtype; uint has_beta; uint _p0; uint _p1; uint _p2; };
struct MoeWeightedSumParams { uint m; uint top_k; uint hidden; uint accumulate; };
struct PleParams { int table_rows; uint table_dtype; uint conv_w_dtype; int m; int num_heads; int d_ple; int kernel_size; int dilation; int hist_w; uint has_hist_in; float inv_heads; uint _p0; };
struct ArgmaxParams { int vocab_size; uint _p0; uint _p1; uint _p2; };

// ---- 1. Q8_1 dequant / quantize / fused RMSNorm + Q8_1 ----
kernel void strassen_ggml_dequant_q8_1_f32(const device BlockQ8_1* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant DequantQ8_1Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= ulong(p.nrows) * ulong(p.ncols)) return;
    ulong row = ulong(gid) / ulong(p.ncols); uint col = uint(ulong(gid) - row * ulong(p.ncols));
    const device BlockQ8_1& blk = src[row * ulong(p.nblocks_padded) + ulong(col >> 5u)];
    dst[gid] = float(blk.ds.x) * float(blk.qs[col & 31u]);
}
kernel void strassen_ggml_quantize_q8_1(const device uchar* x [[buffer(0)]], device BlockQ8_1* dst [[buffer(1)]],
    constant QuantizeQ8_1Params& p [[buffer(2)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint b = tgid.x * nsg + sid, nblocks = p.ne0_padded >> 5u;
    if (b >= nblocks || tgid.y >= p.ne1 || tgid.z >= p.ne2 * p.ne3) return;
    uint i3 = tgid.z / p.ne2, i2 = tgid.z - i3 * p.ne2, i1 = tgid.y, i0 = (b << 5u) + sl;
    float xi = (i0 < p.ne00) ? load_any(x, ulong(i3) * p.s03 + ulong(i2) * p.s02 + ulong(i1) * p.s01 + ulong(i0), p.x_dtype) : 0.0f;
    store_q8_1_block(dst[((ulong(i3) * ulong(p.ne2) + ulong(i2)) * ulong(p.ne1) + ulong(i1)) * ulong(nblocks) + ulong(b)], xi, sl);
}
inline void finish_rmsnorm_q8_1(const device float* x_row, const device uchar* weight, device BlockQ8_1* y_row,
    device float* norm_row, constant RmsNormQ8_1Params& p, float inv_rms, uint sl, uint sid, uint nsg) {
    for (uint b = sid; b < p.nblocks_padded; b += nsg) {
        uint c = (b << 5u) + sl; float y = 0.0f;
        if (c < p.ncols) {
            float w = (p.has_weight != 0u) ? (load_any(weight, c, p.weight_dtype) + (p.add_one_offset != 0u ? 1.0f : 0.0f)) : 1.0f;
            y = x_row[c] * inv_rms * w;
            if (p.has_norm_out != 0u) norm_row[c] = y;
        }
        store_q8_1_block(y_row[b], y, sl);
    }
}
kernel void strassen_ggml_rms_norm_q8_1(const device float* x [[buffer(0)]], const device uchar* weight [[buffer(1)]],
    device BlockQ8_1* dst_q8_1 [[buffer(2)]], device float* dst_norm_opt [[buffer(3)]], constant RmsNormQ8_1Params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    if (row >= p.nrows) return;
    threadgroup float s_sg[32]; const device float* xr = x + ulong(row) * ulong(p.ncols); float sq = 0.0f;
    for (uint c = tid; c < p.ncols; c += tg_size) { float v = xr[c]; sq = fma(v, v, sq); }
    float inv_rms = rsqrt(tg_reduce_sum(sq, s_sg, sl, sid, nsg) / float(p.ncols) + p.eps);
    finish_rmsnorm_q8_1(xr, weight, dst_q8_1 + ulong(row) * ulong(p.nblocks_padded), dst_norm_opt + ulong(row) * ulong(p.ncols), p, inv_rms, sl, sid, nsg);
}
kernel void strassen_ggml_add_rms_norm_q8_1(device float* hidden_inout [[buffer(0)]], const device float* residual [[buffer(1)]],
    const device uchar* weight [[buffer(2)]], device BlockQ8_1* dst_q8_1 [[buffer(3)]], device float* dst_norm_opt [[buffer(4)]],
    constant RmsNormQ8_1Params& p [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]], uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    if (row >= p.nrows) return;
    threadgroup float s_sg[32]; device float* hr = hidden_inout + ulong(row) * ulong(p.ncols); const device float* rr = residual + ulong(row) * ulong(p.ncols); float sq = 0.0f;
    for (uint c = tid; c < p.ncols; c += tg_size) { float h = hr[c] + rr[c]; hr[c] = h; sq = fma(h, h, sq); }
    float inv_rms = rsqrt(tg_reduce_sum(sq, s_sg, sl, sid, nsg) / float(p.ncols) + p.eps);
    finish_rmsnorm_q8_1(hr, weight, dst_q8_1 + ulong(row) * ulong(p.nblocks_padded), dst_norm_opt + ulong(row) * ulong(p.ncols), p, inv_rms, sl, sid, nsg);
}

// ---- 2. KV_max + causal mask, KV scatter (dense / Q8_0 / Q4_0), QSA sparse mask ----
kernel void strassen_ggml_set_kv_max(const device int* d_seq_len [[buffer(0)]], device int* kv_max_out [[buffer(1)]],
    device half* mask_f16_out [[buffer(2)]], constant SetKvMaxParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]], uint grid_size [[threads_per_grid]]) {
    if (ulong(gid) < ulong(p.n_seqs) * ulong(p.ntiles_x)) {
        int sl = clamp(d_seq_len[int(ulong(gid) / ulong(p.ntiles_x))], 0, p.kv_capacity);
        kv_max_out[gid] = (sl == 0) ? 0 : min(((sl + 127) / 128) * 128, p.kv_capacity);
    }
    if (p.has_mask != 0u) {
        half z = half(0.0f), ninf = as_type<half>(ushort(0xFC00u)); ulong total_m = ulong(p.n_seqs) * ulong(p.n_q) * ulong(p.kv_capacity);
        for (ulong idx = ulong(gid); idx < total_m; idx += ulong(grid_size)) {
            int k = int(idx % ulong(p.kv_capacity)); ulong sq = idx / ulong(p.kv_capacity);
            int q_col = int(sq % ulong(p.n_q)), s = int(sq / ulong(p.n_q));
            mask_f16_out[idx] = (k <= clamp(d_seq_len[s], 0, p.kv_capacity) - p.n_q + q_col) ? z : ninf;
        }
    }
}
inline bool kv_scatter_locate(const device int* d_pos, constant KvScatterParams& p, uint3 tgid, thread int& is_v, thread ulong& src_off, thread ulong& dst_row) {
    int t = int(tgid.x), h = int(tgid.y), s = int(tgid.z >> 1u); is_v = int(tgid.z & 1u);
    int rp = d_pos[ulong(s) * ulong(p.n_q) + ulong(t)]; if (rp < 0) return false;
    int phys = (p.is_ring != 0) ? (rp % p.kv_capacity) : rp; if (phys < 0 || phys >= p.kv_capacity) return false;
    src_off = ((ulong(s) * ulong(p.n_q) + ulong(t)) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.head_dim);
    dst_row = (ulong(s) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.kv_capacity) + ulong(phys);
    return true;
}
kernel void strassen_ggml_kv_scatter_dense(const device float* k_src [[buffer(0)]], const device float* v_src [[buffer(1)]],
    const device int* d_pos [[buffer(2)]], device uchar* k_cache [[buffer(3)]], device uchar* v_cache [[buffer(4)]],
    constant KvScatterParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint3 tg_size [[threads_per_threadgroup]]) {
    int is_v; ulong src_off, dst_row; if (!kv_scatter_locate(d_pos, p, tgid, is_v, src_off, dst_row)) return;
    const device float* src = (is_v ? v_src : k_src) + src_off; device uchar* base = is_v ? v_cache : k_cache;
    for (int i = int(tid); i < p.head_dim; i += int(tg_size.x)) {
        float v = src[i]; ulong off = dst_row * ulong(p.head_dim) + ulong(i);
        if (uint(p.kv_type) == DTYPE_F16)       reinterpret_cast<device half*>(base)[off] = half(v);
        else if (uint(p.kv_type) == DTYPE_BF16) reinterpret_cast<device ushort*>(base)[off] = f32_to_bf16(v);
        else if (uint(p.kv_type) == DTYPE_F32)  reinterpret_cast<device float*>(base)[off] = v;
        else                                    base[off] = f32_to_f8_e4m3fn(v);
    }
}
kernel void strassen_ggml_kv_scatter_q8_0(const device float* k_src [[buffer(0)]], const device float* v_src [[buffer(1)]],
    const device int* d_pos [[buffer(2)]], device uchar* k_cache [[buffer(3)]], device uchar* v_cache [[buffer(4)]],
    constant KvScatterParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    int is_v; ulong src_off, dst_row; if (!kv_scatter_locate(d_pos, p, tgid, is_v, src_off, dst_row)) return;
    int nb = p.head_dim >> 5; const device float* src = (is_v ? v_src : k_src) + src_off; device uchar* dst = (is_v ? v_cache : k_cache) + dst_row * ulong(nb) * 34ul;
    for (int b = int(sid); b < nb; b += int(nsg)) {
        float v = src[b * 32 + int(sl)], d = simd_max(fabs(v)) / 127.0f, inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        device uchar* blk = dst + ulong(b) * 34ul;
        if (sl == 0u) write_half_le(blk, d);
        blk[2u + sl] = uchar(int8_t(int(clamp(round(v * inv_d), -127.0f, 127.0f))));
    }
}
kernel void strassen_ggml_kv_scatter_q4_0(const device float* k_src [[buffer(0)]], const device float* v_src [[buffer(1)]],
    const device int* d_pos [[buffer(2)]], device uchar* k_cache [[buffer(3)]], device uchar* v_cache [[buffer(4)]],
    constant KvScatterParams& p [[buffer(5)]], uint3 tgid [[threadgroup_position_in_grid]], uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    int is_v; ulong src_off, dst_row; if (!kv_scatter_locate(d_pos, p, tgid, is_v, src_off, dst_row)) return;
    int nb = p.head_dim >> 5; const device float* src = (is_v ? v_src : k_src) + src_off; device uchar* dst = (is_v ? v_cache : k_cache) + dst_row * ulong(nb) * 18ul;
    for (int b = int(sid); b < nb; b += int(nsg)) {
        float v = src[b * 32 + int(sl)], ba = fabs(v), bs = v; uint bl = sl;
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            float oa = simd_shuffle_xor(ba, off), os = simd_shuffle_xor(bs, off); uint ol = simd_shuffle_xor(bl, off);
            if (oa > ba || (oa == ba && ol < bl)) { ba = oa; bs = os; bl = ol; }
        }
        float d = bs / -8.0f, inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint q = uint(clamp(int(floor(v * inv_d + 8.5f)), 0, 15)), q_hi = simd_shuffle_down(q, 16u);
        device uchar* blk = dst + ulong(b) * 18ul;
        if (sl == 0u) write_half_le(blk, d);
        if (sl < 16u) blk[2u + sl] = uchar((q & 0x0Fu) | ((q_hi & 0x0Fu) << 4u));
    }
}
kernel void strassen_ggml_qsa_scatter_keys(const device float* ik [[buffer(0)]], const device int* d_pos [[buffer(1)]],
    device float* key_cache [[buffer(2)]], constant QsaParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= ulong(p.m) * ulong(p.indexer_dim)) return;
    int t = int(ulong(gid) / ulong(p.indexer_dim)), c = int(ulong(gid) % ulong(p.indexer_dim)), pos = d_pos[t];
    if (pos >= 0 && pos < p.kv_capacity) key_cache[ulong(pos) * ulong(p.indexer_dim) + ulong(c)] = ik[gid];
}
kernel void strassen_ggml_qsa_update_pools(const device int* d_pos [[buffer(0)]], const device float* key_cache [[buffer(1)]],
    device float* pooled_keys [[buffer(2)]], constant QsaParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= ulong(p.m) * ulong(p.indexer_dim)) return;
    int t = int(ulong(gid) / ulong(p.indexer_dim)), c = int(ulong(gid) % ulong(p.indexer_dim)), pos = d_pos[t];
    if (pos >= 0 && pos < p.kv_capacity && ((pos + 1) % p.pool_size) == 0) {
        int pool = pos / p.pool_size, start = pool * p.pool_size; float sum = 0.0f;
        for (int j = 0; j < p.pool_size; ++j) sum += key_cache[ulong(start + j) * ulong(p.indexer_dim) + ulong(c)];
        pooled_keys[ulong(pool) * ulong(p.indexer_dim) + ulong(c)] = sum / float(p.pool_size);
    }
}
kernel void strassen_ggml_qsa_sparse_mask(const device float* iq [[buffer(0)]], const device int* d_pos [[buffer(1)]],
    const device float* pooled_keys [[buffer(2)]], device half* mask_f16_out [[buffer(3)]], constant QsaParams& p [[buffer(4)]],
    threadgroup uchar* smem [[threadgroup(0)]], uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]]) {
    int t = int(tgid); if (t >= p.m) return;
    threadgroup float* s_scores = reinterpret_cast<threadgroup float*>(smem);
    threadgroup uchar* s_sel = smem + uint(p.num_pools) * sizeof(float);
    device half* row = mask_f16_out + ulong(t) * ulong(p.kv_capacity);
    half z = half(0.0f), ninf = as_type<half>(ushort(0xFC00u)); int cur = d_pos[t];
    if (cur < 0) { for (int k = int(tid); k < p.kv_capacity; k += int(tg_size)) row[k] = ninf; return; }
    cur = min(cur, p.kv_capacity - 1);
    int my_pool = cur / p.pool_size, n_comp = min((cur + 1) / p.pool_size, p.num_pools), topk = max(p.top_k_blocks, 1);
    const device float* iq_row = iq + ulong(t) * ulong(p.indexer_dim);
    for (int i = int(tid); i < n_comp; i += int(tg_size)) {
        const device float* pk = pooled_keys + ulong(i) * ulong(p.indexer_dim); float d = 0.0f;
        for (int c = 0; c < p.indexer_dim; ++c) d = fma(iq_row[c], pk[c], d);
        s_scores[i] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n_comp; i += int(tg_size)) {
        float ms = s_scores[i]; int rank = 0;
        for (int q = 0; q < n_comp; ++q) { float sq = s_scores[q]; if (sq > ms || (sq == ms && q < i)) ++rank; }
        s_sel[i] = (rank < topk) ? uchar(1u) : uchar(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = int(tid); k < p.kv_capacity; k += int(tg_size)) {
        int pk = k / p.pool_size; row[k] = (k <= cur && (pk == my_pool || (pk < n_comp && s_sel[pk] != 0u))) ? z : ninf;
    }
}

// ---- 3. Fused SSM conv1d + state shift + SiLU ----
kernel void strassen_ggml_ssm_conv_state_f32(const device float* state [[buffer(0)]], const device int* cols [[buffer(1)]],
    const device float* x [[buffer(2)]], const device float* conv_w [[buffer(3)]], device float* store [[buffer(4)]], device float* silu_dst [[buffer(5)]],
    constant SsmConvStateParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 tg_size [[threads_per_threadgroup]]) {
    int64_t s = int64_t(tgid.x), c = int64_t(tgid.y) * int64_t(tg_size.x) + int64_t(tid);
    if (s >= int64_t(p.n_s) || c >= int64_t(p.nr) || p.d_conv < 2 || p.d_conv > 8) return;
    int64_t sw = p.conv_w_nb1 / 4, sy = p.silu_dst_nb1 / 4, dm1 = int64_t(p.d_conv - 1);
    const device float* w_row = conv_w + c * sw, * s_seq = state + s * p.state_ss + c * p.state_sc, * x_seq = x + s * p.x_ss + c;
    device float* y_seq = reinterpret_cast<device float*>(reinterpret_cast<device uchar*>(silu_dst) + s * p.silu_dst_nb2);
    float w[8], win[7], xv[8];
    for (int j = 0; j < p.d_conv; ++j) w[j] = w_row[j];
    for (int j = 0; j < p.d_conv - 1; ++j) win[j] = s_seq[((p.has_cols != 0u) ? int64_t(cols[s * p.cols_ss + j]) : int64_t(j)) * p.state_sj];
    for (int64_t i = 0; i < int64_t(p.n_t); ++i) {
        if (i == 0) { for (int j = 0; j < p.d_conv; ++j) xv[j] = (j < p.d_conv - 1) ? win[j] : x_seq[(int64_t(j) - dm1) * p.x_st]; }
        else { int64_t k = i + dm1; xv[(i - 1) % p.d_conv] = (k < dm1) ? win[k] : x_seq[(k - dm1) * p.x_st]; }
        float sf = 0.0f; for (int j = 0; j < p.d_conv; ++j) sf = fma(xv[(i + j) % p.d_conv], w[j], sf);
        y_seq[i * sy + c] = sf / (1.0f + exp(-sf));
    }
    device float* dst_s = store + s * p.store_ss + c * p.store_sc; int64_t first = dm1 + int64_t(p.n_t) - p.n_dst;
    for (int64_t k = 0; k < p.n_dst; ++k) { int64_t idx = first + k; dst_s[k * p.store_sj] = (idx < dm1) ? win[idx] : x_seq[(idx - dm1) * p.x_st]; }
}

// ---- 4. Missing general `qwen-lm` Metal kernels ----
#define DEFINE_MUL_UNARY(SUFFIX, T, TO_F32, FROM_F32) \
kernel void mul_##SUFFIX(const device T* a [[buffer(0)]], const device T* b [[buffer(1)]], device T* out [[buffer(2)]], \
    constant BridgeElemParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) { if (gid < p.count) out[gid] = FROM_F32(TO_F32(a[gid]) * TO_F32(b[gid])); } \
kernel void unary_##SUFFIX(const device T* x [[buffer(0)]], device T* out [[buffer(1)]], \
    constant BridgeElemParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) { if (gid < p.count) out[gid] = FROM_F32(apply_unary_f32(TO_F32(x[gid]), p.mode, p.alpha)); }
DEFINE_MUL_UNARY(bf16, ushort, bf16_to_f32, f32_to_bf16)
DEFINE_MUL_UNARY(f16,  half,   float,       half)
DEFINE_MUL_UNARY(f32,  float,  float,       float)

kernel void l2_normalize_rows_f32(const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant L2NormParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float s_sg[32]; ulong base = ulong(row) * ulong(p.cols); float sq = 0.0f;
    for (uint c = tid; c < p.cols; c += tg_size) { float v = src[base + c]; sq = fma(v, v, sq); }
    float inv = 1.0f / max(sqrt(tg_reduce_sum(sq, s_sg, sl, sid, nsg)), p.eps);
    for (uint c = tid; c < p.cols; c += tg_size) dst[base + c] = src[base + c] * inv;
}
kernel void gdn_decay_gate_f32(const device float* a [[buffer(0)]], const device uchar* a_log [[buffer(1)]], const device uchar* dt_bias [[buffer(2)]],
    const device float* b_opt [[buffer(3)]], device float* g_out [[buffer(4)]], device float* beta_out_opt [[buffer(5)]],
    constant GdnDecayGateParams& p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= ulong(p.rows) * ulong(p.num_v_heads)) return;
    uint h = uint(ulong(gid) % ulong(p.num_v_heads));
    g_out[gid] = -exp(clamp(load_any(a_log, h, p.a_log_dtype), -20.0f, 20.0f)) * exact_softplus_f32(a[gid] + load_any(dt_bias, h, p.dt_bias_dtype));
    if (p.has_beta != 0u) beta_out_opt[gid] = exact_sigmoid_f32(b_opt[gid]);
}
kernel void moe_weighted_sum_f32(const device float* expert_out [[buffer(0)]], const device float* weights [[buffer(1)]],
    device float* dst [[buffer(2)]], constant MoeWeightedSumParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= ulong(p.m) * ulong(p.hidden)) return;
    ulong t = ulong(gid) / ulong(p.hidden), c = ulong(gid) % ulong(p.hidden), wb = t * ulong(p.top_k); float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) acc = fma(expert_out[(wb + k) * ulong(p.hidden) + c], weights[wb + k], acc);
    dst[gid] = (p.accumulate != 0u) ? (dst[gid] + acc) : acc;
}
inline float ple_gather_col(const device uchar* table, const device int* hr, constant PleParams& p, int t, int c) {
    float acc = 0.0f; ulong base = ulong(t) * ulong(p.num_heads);
    for (int h = 0; h < p.num_heads; ++h) {
        int r = hr[base + ulong(h)];
        if (r >= 0 && r < p.table_rows) acc += load_any(table, ulong(r) * ulong(p.d_ple) + ulong(c), p.table_dtype) * p.inv_heads;
    }
    return acc;
}
kernel void ple_gather_conv_f32(const device uchar* table [[buffer(0)]], const device int* hash_rows [[buffer(1)]], const device uchar* conv_w [[buffer(2)]],
    const device float* hist_in [[buffer(3)]], device float* conved_out [[buffer(4)]], constant PleParams& p [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= ulong(p.m) * ulong(p.d_ple)) return;
    int t = int(ulong(gid) / ulong(p.d_ple)), c = int(ulong(gid) % ulong(p.d_ple)); float acc = 0.0f;
    ulong wb = ulong(c) * ulong(p.kernel_size), hb = ulong(c) * ulong(p.hist_w);
    for (int tap = 0; tap < p.kernel_size; ++tap) {
        int lag = (p.kernel_size - 1 - tap) * p.dilation; float samp = 0.0f;
        if (lag <= t) samp = ple_gather_col(table, hash_rows, p, t - lag, c);
        else if (p.has_hist_in != 0u && (lag - t) <= p.hist_w) samp = hist_in[hb + ulong(p.hist_w - (lag - t))];
        acc = fma(samp, load_any(conv_w, wb + ulong(tap), p.conv_w_dtype), acc);
    }
    conved_out[gid] = acc;
}
kernel void ple_update_hist_f32(const device uchar* table [[buffer(0)]], const device int* hash_rows [[buffer(1)]], const device float* hist_in [[buffer(2)]],
    device float* hist_out [[buffer(3)]], constant PleParams& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    if (ulong(gid) >= ulong(p.d_ple) * ulong(p.hist_w)) return;
    int c = int(ulong(gid) / ulong(p.hist_w)), j = int(ulong(gid) % ulong(p.hist_w)), oe = p.hist_w - 1 - j;
    hist_out[gid] = (oe < p.m) ? ple_gather_col(table, hash_rows, p, p.m - 1 - oe, c) : hist_in[ulong(c) * ulong(p.hist_w) + ulong(j + p.m)];
}
kernel void argmax_f32(const device float* logits [[buffer(0)]], device int* dst_token_id [[buffer(1)]], constant ArgmaxParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]], uint tg_size [[threads_per_threadgroup]],
    uint sl [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float sv[32]; threadgroup int si[32]; float bv = -INFINITY; int bi = 2147483647;
    for (int i = int(tid); i < p.vocab_size; i += int(tg_size)) { float v = logits[i]; if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; } }
    simd_argmax(bv, bi);
    if (sl == 0u) { sv[sid] = bv; si[sid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sid == 0u) {
        float wv = (sl < nsg) ? sv[sl] : -INFINITY; int wi = (sl < nsg) ? si[sl] : 2147483647;
        simd_argmax(wv, wi);
        if (sl == 0u) dst_token_id[0] = (wi == 2147483647) ? 0 : wi;
    }
}
kernel void copy_strided_u8(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
    constant CopyStridedU8Params& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) return;
    uint rem = gid, src_off = 0u, dst_off = 0u;
    for (int d = int(p.ndim) - 1; d >= 0; --d) { uint dim = p.shape[d], coord = rem % dim; rem /= dim; src_off += coord * p.src_strides[d]; dst_off += coord * p.dst_strides[d]; }
    dst[dst_off] = src[src_off];
}
