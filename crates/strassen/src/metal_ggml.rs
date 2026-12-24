//! Safe (`#![forbid(unsafe_code)]`) Apple Metal GGML & LLM kernel dispatch (`cr-401`, PR-L8b).
//!
//! Mirrors upstream MIT `ggml-metal` (`b13235`) constant-buffer `ggml_metal_kargs_*` ABI structs,
//! `FC_*` function constants (`crates/strassen-kernels/csrc/metal/ggml_metal_abi_check.cpp`), and
//! `ggml_bridge.metal` parameter structs onto Strassen's shared `MTLCommandBuffer` & `varena` pool.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use std::mem::{offset_of, size_of};
use std::sync::Arc;
use varena::metal::MetalBufferHandle;

use crate::metal_ffi::{CopyStridedParams, ElemParams, MTLSize, MetalBufSlice, MetalContext, MetalDType, MetalFnConst, to_u32};
use crate::DType;
use crate::v1::ctx::StepCtx;
use crate::exec::ggml_types::{GGML_QK8_1, GgmlGluOp, GgmlRopeMode, GgmlType};
use crate::v1::nn::ggml::{GgmlFattnVecConfig, GgmlGdnConfig, GgmlMmvqFusion, GgmlRopeParams, GgmlSsmConvConfig, GgmlSsmConvStateConfig, GgmlTopkMoeConfig};
use crate::v1::nn::ops::UnaryOp;
use crate::v1::tensor::Tensor;
use crate::{Error, Result};

// Upstream `ggml-metal-impl.h` (`b13235`) function-constant offsets (`FC_*`).
pub(crate) const FC_FLASH_ATTN_EXT_PAD: u32 = 100; pub(crate) const FC_FLASH_ATTN_EXT_BLK: u32 = 200; pub(crate) const FC_FLASH_ATTN_EXT: u32 = 300;
pub(crate) const FC_FLASH_ATTN_EXT_VEC: u32 = 400; pub(crate) const FC_FLASH_ATTN_EXT_VEC_REDUCE: u32 = 500; pub(crate) const FC_MUL_MV: u32 = 600;
pub(crate) const FC_MUL_MM: u32 = 700; pub(crate) const FC_ROPE: u32 = 800; pub(crate) const FC_SSM_CONV: u32 = 900;
pub(crate) const FC_GATED_DELTA_NET: u32 = 1600; pub(crate) const FC_TOPK_MOE: u32 = 1800; pub(crate) const FC_MOE_REDUCE: u32 = 1900; pub(crate) const FC_MUL_MV_MMA: u32 = 2300;

macro_rules! c_structs {
    ($($vis:vis struct $name:ident { $($f:ident: $t:ty),* $(,)? })*) => {
        $(#[repr(C)] #[derive(Debug, Clone, Copy)] #[allow(dead_code)] $vis struct $name { $($vis $f: $t),* })*
    };
}

// Upstream `ggml-metal-impl.h` (`b13235`) kargs + `ggml_bridge.metal` param structs.
c_structs! {
    pub(crate) struct GgmlMetalKargsMulMv { ne00: i32, ne01: i32, ne02: i32, nb00: u64, nb01: u64, nb02: u64, nb03: u64, ne10: i32, ne11: i32, ne12: i32, nb10: u64, nb11: u64, nb12: u64, nb13: u64, ne0: i32, ne1: i32, nr0: i32, r2: i16, r3: i16 }
    pub(crate) struct GgmlMetalKargsMulMvExt { ne00: i32, ne01: i32, ne02: i32, nb00: u64, nb01: u64, nb02: u64, nb03: u64, ne10: i32, ne11: i32, ne12: i32, nb10: u64, nb11: u64, nb12: u64, nb13: u64, ne0: i32, ne1: i32, r2: i16, r3: i16 }
    pub(crate) struct GgmlMetalKargsMulMvId { nei0: i32, nei1: i32, nbi1: u64, ne00: i32, ne01: i32, ne02: i32, nb00: u64, nb01: u64, nb02: u64, ne10: i32, ne11: i32, ne12: i32, ne13: i32, nb10: u64, nb11: u64, nb12: u64, ne0: i32, ne1: i32, nb1: u64, nr0: i32 }
    pub(crate) struct GgmlMetalKargsMulMm { ne00: i32, ne02: i32, nb01: u64, nb02: u64, nb03: u64, ne12: i32, nb10: u64, nb11: u64, nb12: u64, nb13: u64, ne0: i32, ne1: i32, r2: i16, r3: i16 }
    pub(crate) struct GgmlMetalKargsMulMmId { ne00: i32, ne02: i32, nb01: u64, nb02: u64, nb03: u64, ne11: i32, nb10: u64, nb11: u64, nb12: u64, nb13: u64, ne20: i32, ne0: i32, ne1: i32, r2: i16, r3: i16 }
    pub(crate) struct GgmlMetalKargsMulMmIdMap0 { ne10: i32, ne11: i32, nb11: u64, nb12: u64, ne21: i32, ne20: i32, nb21: u64 }
    pub(crate) struct GgmlMetalKargsMulMmIdZero { ne0: i32, nb1: u64, nb2: u64, nb21: u64 }
    pub(crate) struct GgmlMetalKargsFlashAttnExt { ne01: i32, ne02: i32, ne03: i32, nb01: u64, nb02: u64, nb03: u64, ne11: i32, ne_12_2: i32, ne_12_3: i32, ns10: i32, nb11: u64, nb12: u64, nb13: u64, ns20: i32, nb21: u64, nb22: u64, nb23: u64, ne31: i32, ne32: i32, ne33: i32, nb31: u64, nb32: u64, nb33: u64, ne1: i32, ne2: i32, ne3: i32, scale: f32, max_bias: f32, m0: f32, m1: f32, n_head_log2: i32, logit_softcap: f32 }
    pub(crate) struct GgmlMetalKargsFlashAttnExtVec { ne01: i32, ne02: i32, ne03: i32, nb01: u64, nb02: u64, nb03: u64, ne11: i32, ne_12_2: i32, ne_12_3: i32, ns10: i32, nb11: u64, nb12: u64, nb13: u64, ns20: i32, nb21: u64, nb22: u64, nb23: u64, ne31: i32, ne32: i32, ne33: i32, nb31: u64, nb32: u64, nb33: u64, ne1: i32, ne2: i32, ne3: i32, scale: f32, max_bias: f32, m0: f32, m1: f32, n_head_log2: i32, logit_softcap: f32, n_kv_max_padded: i32 }
    pub(crate) struct GgmlMetalKargsFlashAttnExtVecReduce { nrows: i32 }
    pub(crate) struct GgmlMetalKargsFlashAttnExtPad { ne11: i32, ne_12_2: i32, ne_12_3: i32, nb11: u64, nb12: u64, nb13: u64, nb21: u64, nb22: u64, nb23: u64, ne31: i32, ne32: i32, ne33: i32, nb31: u64, nb32: u64, nb33: u64 }
    pub(crate) struct GgmlMetalKargsFlashAttnExtBlk { ne01: i32, ne30: i32, ne31: i32, ne32: i32, ne33: i32, nb31: u64, nb32: u64, nb33: u64 }
    pub(crate) struct GgmlMetalKargsFlashAttnExtVecIdx { ne30: i32, ne31: i32, ne32: i32, ne33: i32, nb31: u64, nb32: u64, nb33: u64, n_kv_max: i32, n_kv_max_padded: i32 }
    pub(crate) struct GgmlMetalKargsGatedDeltaNet { ne00: i32, ne01: i32, ne02: i32, ne03: i32, nb00: u64, nb01: u64, nb02: u64, nb03: u64, ne10: i32, ne11: i32, ne12: i32, ne13: i32, nb10: u64, nb11: u64, nb12: u64, nb13: u64, ne20: i32, ne21: i32, ne22: i32, ne23: i32, nb20: u64, nb21: u64, nb22: u64, nb23: u64, ns02: i32, ns12: i32, ns22: i32, ne0: i32, ne1: i32, ne2: i32, ne3: i32, nb0: u64, nb1: u64, nb2: u64, nb3: u64, nb_out: u64, n_pend: i32, keep: i32, nb61: u64, nb62: u64, nb63: u64, nb71: u64, nb72: u64, nb73: u64, nb81: u64, nb82: u64, nb83: u64 }
    pub(crate) struct GgmlMetalKargsSsmConv { ne00: i64, ne01: i64, ne02: i64, nb00: u64, nb01: u64, nb02: u64, ne11: i64, nb10: u64, nb11: u64, ne0: i64, ne1: i64, ne2: i64, nb0: u64, nb1: u64, nb2: u64 }
    pub(crate) struct GgmlMetalKargsRope { ne00: i32, ne01: i32, ne02: i32, ne03: i32, nb00: u64, nb01: u64, nb02: u64, nb03: u64, ne0: i32, ne1: i32, ne2: i32, ne3: i32, nb0: u64, nb1: u64, nb2: u64, nb3: u64, n_past: i32, n_dims: i32, n_offs: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32, sect_0: i32, sect_1: i32, sect_2: i32, sect_3: i32, src2: bool, inplace: bool }
    pub(crate) struct GgmlMetalKargsGetRows { ne00t: i32, ne00: i32, nb01: u64, nb02: u64, nb03: u64, ne10: i32, nb10: u64, nb11: u64, nb12: u64, nb1: u64, nb2: u64, nb3: u64 }
    pub(crate) struct GgmlMetalKargsTopkMoe { ne01: i32, nb01: u64, nb1_ids: u64, clamp: f32, bias: f32, scale: f32 }
    pub(crate) struct GgmlMetalKargsMoeReduce { ne00: i32, ne02: i32 }
    pub(crate) struct GgmlMetalKargsArgsort { ne00: i32, ne01: i32, ne02: i32, ne03: i32, nb00: u64, nb01: u64, nb02: u64, nb03: u64, ne0: i32, ne1: i32, ne2: i32, ne3: i32, top_k: i32 }
    pub(crate) struct GgmlMetalKargsArgsortMerge { ne00: i64, ne01: i64, ne02: i64, ne03: i64, nb00: u64, nb01: u64, nb02: u64, nb03: u64, ne0: i32, ne1: i32, ne2: i32, ne3: i32, top_k: i32, len: i32 }
    struct DequantQ8_1Params { nrows: u32, ncols: u32, nblocks_padded: u32, _p0: u32 }
    struct QuantizeQ8_1Params { x_dtype: u32, ne00: u32, ne0_padded: u32, ne1: u32, ne2: u32, ne3: u32, _p0: u32, _p1: u32, s01: u64, s02: u64, s03: u64 }
    struct RmsNormQ8_1Params { nrows: u32, ncols: u32, nblocks_padded: u32, weight_dtype: u32, has_weight: u32, add_one_offset: u32, has_norm_out: u32, eps: f32 }
    struct SetKvMaxParams { n_seqs: i32, ntiles_x: i32, n_q: i32, kv_capacity: i32, has_mask: u32, _p0: u32, _p1: u32, _p2: u32 }
    struct KvScatterParams { kv_type: i32, n_q: i32, n_head_kv: i32, head_dim: i32, kv_capacity: i32, is_ring: i32, _p0: i32, _p1: i32 }
    struct QsaParams { m: i32, indexer_dim: i32, pool_size: i32, top_k_blocks: i32, kv_capacity: i32, num_pools: i32, _p0: i32, _p1: i32 }
    struct SsmConvStateParams { state_sc: i64, state_sj: i64, state_ss: i64, cols_ss: i64, x_st: i64, x_ss: i64, store_sc: i64, store_sj: i64, store_ss: i64, n_dst: i64, conv_w_nb1: i64, silu_dst_nb1: i64, silu_dst_nb2: i64, nr: i32, n_t: i32, n_s: i32, d_conv: i32, has_cols: u32, _p0: u32, _p1: u32 }
    struct L2NormParams { rows: u32, cols: u32, eps: f32, _p0: u32 }
    struct GdnDecayGateParams { rows: u32, num_v_heads: u32, a_log_dtype: u32, dt_bias_dtype: u32, has_beta: u32, _p0: u32, _p1: u32, _p2: u32 }
    struct MoeWeightedSumParams { m: u32, top_k: u32, hidden: u32, accumulate: u32 }
    struct PleParams { table_rows: i32, table_dtype: u32, conv_w_dtype: u32, m: i32, num_heads: i32, d_ple: i32, kernel_size: i32, dilation: i32, hist_w: i32, has_hist_in: u32, inv_heads: f32, _p0: u32 }
    struct ArgmaxParams { vocab_size: i32, _p0: u32, _p1: u32, _p2: u32 }
}

// Compile-time ABI guards mirroring `crates/strassen-kernels/csrc/metal/ggml_metal_abi_check.cpp`.
const _: () = {
    assert!(FC_FLASH_ATTN_EXT_PAD == 100 && FC_FLASH_ATTN_EXT_BLK == 200 && FC_FLASH_ATTN_EXT == 300 && FC_FLASH_ATTN_EXT_VEC == 400 && FC_FLASH_ATTN_EXT_VEC_REDUCE == 500);
    assert!(FC_MUL_MV == 600 && FC_MUL_MM == 700 && FC_ROPE == 800 && FC_SSM_CONV == 900 && FC_GATED_DELTA_NET == 1600 && FC_TOPK_MOE == 1800 && FC_MOE_REDUCE == 1900 && FC_MUL_MV_MMA == 2300);
    assert!(size_of::<GgmlMetalKargsMulMv>() == 112 && offset_of!(GgmlMetalKargsMulMv, nb00) == 16 && offset_of!(GgmlMetalKargsMulMv, nb10) == 64 && offset_of!(GgmlMetalKargsMulMv, nr0) == 104 && offset_of!(GgmlMetalKargsMulMv, r2) == 108 && offset_of!(GgmlMetalKargsMulMv, r3) == 110);
    assert!(size_of::<GgmlMetalKargsMulMvExt>() == 112 && offset_of!(GgmlMetalKargsMulMvExt, r2) == 104 && size_of::<GgmlMetalKargsMulMmIdMap0>() == 40 && size_of::<GgmlMetalKargsMulMmIdZero>() == 32);
    assert!(size_of::<GgmlMetalKargsMulMvId>() == 120 && offset_of!(GgmlMetalKargsMulMvId, nbi1) == 8 && offset_of!(GgmlMetalKargsMulMvId, nb00) == 32 && offset_of!(GgmlMetalKargsMulMvId, nb10) == 72 && offset_of!(GgmlMetalKargsMulMvId, nb1) == 104 && offset_of!(GgmlMetalKargsMulMvId, nr0) == 112);
    assert!(size_of::<GgmlMetalKargsMulMm>() == 88 && offset_of!(GgmlMetalKargsMulMm, nb01) == 8 && offset_of!(GgmlMetalKargsMulMm, nb10) == 40 && offset_of!(GgmlMetalKargsMulMm, r2) == 80);
    assert!(size_of::<GgmlMetalKargsMulMmId>() == 88 && offset_of!(GgmlMetalKargsMulMmId, nb10) == 40 && offset_of!(GgmlMetalKargsMulMmId, ne20) == 72 && offset_of!(GgmlMetalKargsMulMmId, r2) == 84);
    assert!(size_of::<GgmlMetalKargsFlashAttnExt>() == 192 && offset_of!(GgmlMetalKargsFlashAttnExt, scale) == 164 && offset_of!(GgmlMetalKargsFlashAttnExt, logit_softcap) == 184 && size_of::<GgmlMetalKargsFlashAttnExtVec>() == 192 && offset_of!(GgmlMetalKargsFlashAttnExtVec, n_kv_max_padded) == 188);
    assert!(size_of::<GgmlMetalKargsFlashAttnExtVecReduce>() == 4 && size_of::<GgmlMetalKargsFlashAttnExtPad>() == 104 && size_of::<GgmlMetalKargsFlashAttnExtBlk>() == 48 && size_of::<GgmlMetalKargsFlashAttnExtVecIdx>() == 48);
    assert!(size_of::<GgmlMetalKargsGatedDeltaNet>() == 296 && offset_of!(GgmlMetalKargsGatedDeltaNet, ns02) == 144 && offset_of!(GgmlMetalKargsGatedDeltaNet, nb_out) == 208 && offset_of!(GgmlMetalKargsGatedDeltaNet, nb83) == 288);
    assert!(size_of::<GgmlMetalKargsSsmConv>() == 120 && offset_of!(GgmlMetalKargsSsmConv, nb00) == 24 && offset_of!(GgmlMetalKargsSsmConv, nb2) == 112 && size_of::<GgmlMetalKargsMoeReduce>() == 8);
    assert!(size_of::<GgmlMetalKargsRope>() == 160 && offset_of!(GgmlMetalKargsRope, n_past) == 96 && offset_of!(GgmlMetalKargsRope, freq_base) == 112 && offset_of!(GgmlMetalKargsRope, src2) == 152 && offset_of!(GgmlMetalKargsRope, inplace) == 153);
    assert!(size_of::<GgmlMetalKargsGetRows>() == 88 && offset_of!(GgmlMetalKargsGetRows, nb01) == 8 && offset_of!(GgmlMetalKargsGetRows, nb10) == 40 && offset_of!(GgmlMetalKargsGetRows, nb3) == 80);
    assert!(size_of::<GgmlMetalKargsTopkMoe>() == 40 && offset_of!(GgmlMetalKargsTopkMoe, nb01) == 8 && offset_of!(GgmlMetalKargsTopkMoe, clamp) == 24 && offset_of!(GgmlMetalKargsTopkMoe, scale) == 32);
    assert!(size_of::<GgmlMetalKargsArgsort>() == 72 && offset_of!(GgmlMetalKargsArgsort, nb00) == 16 && offset_of!(GgmlMetalKargsArgsort, top_k) == 64 && size_of::<GgmlMetalKargsArgsortMerge>() == 88);
    assert!(size_of::<DequantQ8_1Params>() == 16 && size_of::<QuantizeQ8_1Params>() == 56 && size_of::<RmsNormQ8_1Params>() == 32 && size_of::<SetKvMaxParams>() == 32 && size_of::<KvScatterParams>() == 32 && size_of::<QsaParams>() == 32);
    assert!(size_of::<SsmConvStateParams>() == 136 && size_of::<L2NormParams>() == 16 && size_of::<GdnDecayGateParams>() == 32 && size_of::<MoeWeightedSumParams>() == 16 && size_of::<PleParams>() == 48 && size_of::<ArgmaxParams>() == 16);
};

// Pure-Rust tiling, naming & dispatch helpers matching `ggml-metal-device.cpp` / `ops.cpp`.
pub(crate) fn ggml_metal_type_name(ty: GgmlType) -> Result<&'static str> {
    match ty {
        GgmlType::F32 => Ok("f32"), GgmlType::F16 => Ok("f16"), GgmlType::Bf16 => Ok("bf16"), GgmlType::I32 => Ok("i32"), GgmlType::F8E4m3 => Ok("f8_e4m3"),
        GgmlType::Q4_0 => Ok("q4_0"), GgmlType::Q4_1 => Ok("q4_1"), GgmlType::Q5_0 => Ok("q5_0"), GgmlType::Q5_1 => Ok("q5_1"), GgmlType::Q8_0 => Ok("q8_0"),
        GgmlType::Q4K => Ok("q4_K"), GgmlType::Q5K => Ok("q5_K"), GgmlType::Q6K => Ok("q6_K"), GgmlType::Q8_1 => Err(Error::Unsupported("no Metal kernel for Q8_1".into())),
    }
}
pub(crate) fn mul_mv_tile_params(ty: GgmlType) -> Result<(i32, i32, usize, bool)> {
    match ty {
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => Ok((4, 2, 0, false)), GgmlType::Q8_0 => Ok((2, 4, 256, true)),
        GgmlType::Q4K | GgmlType::Q6K => Ok((2, 2, 0, false)), GgmlType::Q5K => Ok((1, 2, 0, false)),
        o => Err(Error::Unsupported(format!("Metal ggml mul_mv unsupported weight_type {o:?}"))),
    }
}
#[inline] pub(crate) const fn mul_mm_id_map0_supported(tk: usize) -> bool { matches!(tk, 1 | 2 | 4 | 5 | 6 | 8 | 9 | 10 | 16 | 22) }
#[inline] pub(crate) fn mul_mm_id_max_tiles(ne: usize, tk: usize, nt: usize) -> usize { let nr = tk * nt; nr.min(nr.div_ceil(32) + ne.min(nr) - 1) }
#[inline] pub(crate) fn mul_mm_id_extra_bytes(ne: usize, tk: usize, nt: usize) -> (usize, usize) { (4 * (1 + 3 * mul_mm_id_max_tiles(ne, tk, nt)), 4 * (tk * nt + ne)) }
#[inline] pub(crate) const fn fattn_vec_tmp_bytes(cfg: &GgmlFattnVecConfig) -> usize { cfg.n_seqs * cfg.n_q * cfg.n_head_q * 32 * (cfg.head_dim + 2) * 4 }
#[inline] fn sl(r: &(Arc<MetalBufferHandle>, usize)) -> MetalBufSlice<'_> { MetalBufSlice::new(&r.0, r.1) }
#[inline] fn sl_off(r: &(Arc<MetalBufferHandle>, usize), d: usize) -> MetalBufSlice<'_> { MetalBufSlice::new(&r.0, r.1 + d) }
#[inline] fn to_i32(v: usize, n: &str) -> Result<i32> { i32::try_from(v).map_err(|_| Error::Config(format!("Metal ggml {n}={v} overflows i32"))) }
#[inline] fn pad16(n: usize) -> usize { n.div_ceil(16) * 16 }
#[inline] fn req_c(t: &Tensor, n: &str, dt: Option<DType>) -> Result<()> { t.validate_live()?; if !t.is_contiguous() || dt.is_some_and(|d| t.dtype() != d) { return Err(Error::Config(format!("Metal ggml `{n}` invalid contiguity/dtype {}", t.dtype()))); } Ok(()) }
#[inline] fn ggml<P: Copy>(m: &MetalContext, f: &str, c: &[MetalFnConst], b: &[MetalBufSlice<'_>], p: &P, g: MTLSize, tg: MTLSize, sm: usize) -> Result<()> { m.encode_compute_with_constants(f, c, b, p, true, g, tg, true, sm) }
#[inline] fn bridge<P: Copy>(m: &MetalContext, f: &str, b: &[MetalBufSlice<'_>], p: &P, g: MTLSize, tg: MTLSize, sm: usize) -> Result<()> { m.encode_compute_with_constants(f, &[], b, p, false, g, tg, true, sm) }

fn dequant_q8_1(m: &MetalContext, src: MetalBufSlice<'_>, dst: MetalBufSlice<'_>, nr: usize, nc: usize) -> Result<()> {
    let p = DequantQ8_1Params { nrows: to_u32(nr, "nr")?, ncols: to_u32(nc, "nc")?, nblocks_padded: to_u32(GgmlType::padded_k(nc) / GGML_QK8_1, "nb")?, _p0: 0 };
    m.dispatch_1d("strassen_ggml_dequant_q8_1_f32", &[src, dst], &p, nr * nc)
}
fn ensure_f32(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    if x.dtype() == DType::F32 { return Ok(x.clone()); }
    let m = ctx.engine().metal_inner()?; let out = ctx.alloc(x.dim_vec(), DType::F32)?;
    let (xr, or) = (m.resolve_tensor(x)?, m.resolve_tensor_mut(&out)?);
    m.ctx().cast_dtype(sl(&xr), sl(&or), x.numel(), MetalDType::from_dtype(x.dtype())?, MetalDType::F32)?;
    Ok(out)
}
fn apply_glu_f32(m: &MetalContext, gate: MetalBufSlice<'_>, up: MetalBufSlice<'_>, dst: MetalBufSlice<'_>, count: usize, op: GgmlGluOp, lim: f32) -> Result<()> {
    if lim != 0.0 { return Err(Error::Unsupported(format!("Metal ggml GLU limit={lim} unsupported"))); }
    if op == GgmlGluOp::Swiglu { return m.swiglu_split(gate, up, dst, count, MetalDType::F32); }
    let mode = match op { GgmlGluOp::Reglu => 0, GgmlGluOp::GegluErf => 1, GgmlGluOp::Geglu => 6, o => return Err(Error::Unsupported(format!("Metal ggml GLU {o:?} unsupported"))) };
    let p = ElemParams { count: to_u32(count, "glu")?, mode, alpha: 0.0, beta: 0.0 };
    m.dispatch_1d("unary_f32", &[gate, dst], &p, count)?;
    m.dispatch_1d("mul_f32", &[dst, up, dst], &ElemParams { mode: 0, ..p }, count)
}
fn run_mul_mv(mctx: &MetalContext, w: MetalBufSlice<'_>, ty: GgmlType, x: MetalBufSlice<'_>, dst: MetalBufSlice<'_>, nr: usize, nc: usize, m: usize) -> Result<()> {
    let (nr0, nsg, smem, div_nr0) = mul_mv_tile_params(ty)?;
    let rb = ty.row_bytes(nc)? as u64; let (nb02, nb11) = (rb * nr as u64, (nc * 4) as u64);
    let args = GgmlMetalKargsMulMv { ne00: to_i32(nc, "nc")?, ne01: to_i32(nr, "nr")?, ne02: 1, nb00: ty.type_size() as u64, nb01: rb, nb02, nb03: nb02, ne10: to_i32(nc, "nc")?, ne11: to_i32(m, "m")?, ne12: 1, nb10: 4, nb11, nb12: nb11 * m as u64, nb13: nb11 * m as u64, ne0: to_i32(nr, "nr")?, ne1: to_i32(m, "m")?, nr0, r2: 1, r3: 1 };
    let c = [MetalFnConst::I16(FC_MUL_MV, nsg as i16), MetalFnConst::I16(FC_MUL_MV + 2, 1), MetalFnConst::I16(FC_MUL_MV + 3, 1), MetalFnConst::I16(FC_MUL_MV + 4, 1), MetalFnConst::Bool(FC_MUL_MV + 5, false)];
    let step = if div_nr0 { nr0 as usize } else { (nr0 * nsg) as usize };
    ggml(mctx, &format!("kernel_mul_mv_{}_f32", ggml_metal_type_name(ty)?), &c, &[w, x, dst], &args, MTLSize::d3(nr.div_ceil(step), m, 1), MTLSize::d3(32, nsg as usize, 1), smem)
}
fn run_mul_mm(mctx: &MetalContext, w: MetalBufSlice<'_>, ty: GgmlType, x: MetalBufSlice<'_>, dst: MetalBufSlice<'_>, nr: usize, nc: usize, m: usize) -> Result<()> {
    let rb = ty.row_bytes(nc)? as u64; let (nb02, nb11) = (rb * nr as u64, (nc * 4) as u64);
    let (bc_in, bc_out) = (!nc.is_multiple_of(32), !nr.is_multiple_of(64) || !m.is_multiple_of(32));
    let args = GgmlMetalKargsMulMm { ne00: to_i32(nc, "nc")?, ne02: 1, nb01: rb, nb02, nb03: nb02, ne12: 1, nb10: 4, nb11, nb12: nb11 * m as u64, nb13: nb11 * m as u64, ne0: to_i32(nr, "nr")?, ne1: to_i32(m, "m")?, r2: 1, r3: 1 };
    let c = [MetalFnConst::Bool(FC_MUL_MM, bc_in), MetalFnConst::Bool(FC_MUL_MM + 1, bc_out), MetalFnConst::I16(FC_MUL_MM + 2, 1), MetalFnConst::I16(FC_MUL_MM + 3, 1), MetalFnConst::I16(FC_MUL_MM + 4, 1), MetalFnConst::I16(FC_MUL_MM + 5, 1)];
    ggml(mctx, &format!("kernel_mul_mm_{}_f32", ggml_metal_type_name(ty)?), &c, &[w, x, dst], &args, MTLSize::d3(m.div_ceil(32), nr.div_ceil(64), 1), MTLSize::d3(32, 4, 1), if bc_out { 8192 } else { 6144 })
}
fn run_mul_mv_id(mctx: &MetalContext, w: MetalBufSlice<'_>, ty: GgmlType, x: MetalBufSlice<'_>, ids: MetalBufSlice<'_>, dst: MetalBufSlice<'_>, ne: usize, nr: usize, nc: usize, nt: usize, tk: usize, ncy: usize, ids_st: usize) -> Result<()> {
    let (nr0, nsg, smem, div_nr0) = mul_mv_tile_params(ty)?;
    let rb = ty.row_bytes(nc)? as u64; let nb11 = (nc * 4) as u64;
    let args = GgmlMetalKargsMulMvId { nei0: to_i32(tk, "tk")?, nei1: to_i32(nt, "nt")?, nbi1: (ids_st * 4) as u64, ne00: to_i32(nc, "nc")?, ne01: to_i32(nr, "nr")?, ne02: to_i32(ne, "ne")?, nb00: ty.type_size() as u64, nb01: rb, nb02: rb * nr as u64, ne10: to_i32(nc, "nc")?, ne11: to_i32(ncy, "ncy")?, ne12: to_i32(nt, "nt")?, ne13: 1, nb10: 4, nb11, nb12: nb11 * ncy as u64, ne0: to_i32(nr, "nr")?, ne1: to_i32(tk, "tk")?, nb1: (nr * 4) as u64, nr0 };
    let c = [MetalFnConst::I16(FC_MUL_MV, nsg as i16), MetalFnConst::I16(FC_MUL_MV + 2, 1), MetalFnConst::I16(FC_MUL_MV + 3, 1), MetalFnConst::I16(FC_MUL_MV + 4, 1), MetalFnConst::Bool(FC_MUL_MV + 5, false)];
    let step = if div_nr0 { nr0 as usize } else { (nr0 * nsg) as usize };
    ggml(mctx, &format!("kernel_mul_mv_id_{}_f32", ggml_metal_type_name(ty)?), &c, &[w, x, dst, ids], &args, MTLSize::d3(nr.div_ceil(step), 1, tk * nt), MTLSize::d3(32, nsg as usize, 1), smem)
}
fn run_maybe_gated(s: &StepCtx, w: MetalBufSlice<'_>, dst: MetalBufSlice<'_>, out_n: usize, nr: usize, batch: usize, gate: Option<(&Tensor, GgmlGluOp, f32)>, xb: Option<&Tensor>, gb: Option<&Tensor>, mut run_one: impl FnMut(MetalBufSlice<'_>, MetalBufSlice<'_>) -> Result<()>) -> Result<()> {
    let m = s.engine().metal_inner()?; let mctx = m.ctx();
    let add_b = |d: MetalBufSlice<'_>, b: &Tensor| -> Result<()> {
        req_c(b, "bias", Some(DType::F32))?; if b.numel() != nr { return Err(Error::Config("Metal ggml bias len != nrows".into())); }
        let br = m.resolve_tensor(b)?; mctx.broadcast_channel_add_in_place(d, sl(&br), 1, nr, batch, true, MetalDType::F32)
    };
    if let Some((g, op, lim)) = gate {
        req_c(g, "gate", Some(DType::U8))?;
        let (up_t, gt_t) = (s.alloc([out_n], DType::F32)?, s.alloc([out_n], DType::F32)?);
        let (gr, ur, gtr) = (m.resolve_tensor(g)?, m.resolve_tensor_mut(&up_t)?, m.resolve_tensor_mut(&gt_t)?);
        run_one(w, sl(&ur))?; run_one(sl(&gr), sl(&gtr))?;
        if let Some(b) = xb { add_b(sl(&ur), b)?; }
        if let Some(b) = gb { add_b(sl(&gtr), b)?; }
        return apply_glu_f32(mctx, sl(&gtr), sl(&ur), dst, out_n, op, lim);
    }
    run_one(w, dst)?; if let Some(b) = xb { add_b(dst, b)?; }
    Ok(())
}

// ---- GGML Metal dispatch entrypoints (`v1::nn::ggml`) ----
pub(crate) fn quantize_q8_1(ctx: &StepCtx, x: &Tensor, vy_out: &mut Tensor, nr: usize, nc: usize) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let (xr, yr) = (m.resolve_tensor(x)?, m.resolve_tensor_mut(vy_out)?); let pad = GgmlType::padded_k(nc);
    let p = QuantizeQ8_1Params { x_dtype: MetalDType::from_dtype(x.dtype())?.code(), ne00: to_u32(nc, "nc")?, ne0_padded: to_u32(pad, "pad")?, ne1: to_u32(nr, "nr")?, ne2: 1, ne3: 1, _p0: 0, _p1: 0, s01: nc as u64, s02: (nr * nc) as u64, s03: (nr * nc) as u64 };
    bridge(m.ctx(), "strassen_ggml_quantize_q8_1", &[sl(&xr), sl(&yr)], &p, MTLSize::d3((pad / GGML_QK8_1).div_ceil(4), nr, 1), MTLSize::d1(128), 0)
}
pub(crate) fn rms_norm_q8_1(ctx: &StepCtx, x: &Tensor, res: Option<&Tensor>, w: Option<&Tensor>, eps: f32, add1: bool, dq8: &mut Tensor, dnorm: Option<&mut Tensor>, nr: usize, nc: usize) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let (xr, q8r) = (if res.is_some() { m.resolve_tensor_mut(x)? } else { m.resolve_tensor(x)? }, m.resolve_tensor_mut(dq8)?);
    let wr = w.map(|t| Ok::<_, Error>((m.resolve_tensor(t)?, MetalDType::from_dtype(t.dtype())?))).transpose()?;
    let nrm = dnorm.map(|t| m.resolve_tensor_mut(t)).transpose()?;
    let p = RmsNormQ8_1Params { nrows: to_u32(nr, "nr")?, ncols: to_u32(nc, "nc")?, nblocks_padded: to_u32(GgmlType::padded_k(nc) / GGML_QK8_1, "nb")?, weight_dtype: wr.as_ref().map_or(MetalDType::F32.code(), |(_, d)| d.code()), has_weight: u32::from(wr.is_some()), add_one_offset: u32::from(add1), has_norm_out: u32::from(nrm.is_some()), eps };
    let (wsl, nsl) = (wr.as_ref().map_or_else(|| mctx.dummy_slice(), |(r, _)| sl(r)), nrm.as_ref().map_or_else(|| mctx.dummy_slice(), sl));
    if let Some(r) = res { let rr = m.resolve_tensor(r)?; bridge(mctx, "strassen_ggml_add_rms_norm_q8_1", &[sl(&xr), sl(&rr), wsl, sl(&q8r), nsl], &p, MTLSize::d1(nr), MTLSize::d1(256), 0) }
    else { bridge(mctx, "strassen_ggml_rms_norm_q8_1", &[sl(&xr), wsl, sl(&q8r), nsl], &p, MTLSize::d1(nr), MTLSize::d1(256), 0) }
}
pub(crate) fn mmvq(ctx: &StepCtx, w: &Tensor, ty: GgmlType, x_q8: &Tensor, dst: &mut Tensor, nr: usize, nc: usize, m: usize, f: Option<GgmlMmvqFusion<'_>>) -> Result<()> {
    ctx.scope(|s| {
        let mt = s.engine().metal_inner()?; let mctx = mt.ctx(); let xf = s.alloc([m, nc], DType::F32)?;
        let (xqr, xfr, wr, dr) = (mt.resolve_tensor(x_q8)?, mt.resolve_tensor_mut(&xf)?, mt.resolve_tensor(w)?, mt.resolve_tensor_mut(dst)?);
        dequant_q8_1(mctx, sl(&xqr), sl(&xfr), m, nc)?;
        run_maybe_gated(s, sl(&wr), sl(&dr), m * nr, nr, m, f.and_then(|v| v.gate.map(|g| (g, v.glu_op, v.glu_limit))), f.and_then(|v| v.x_bias), f.and_then(|v| v.gate_bias), |ws, ds| run_mul_mv(mctx, ws, ty, sl(&xfr), ds, nr, nc, m))
    })
}
pub(crate) fn moe_mmvq(ctx: &StepCtx, ew: &Tensor, ty: GgmlType, x_q8: &Tensor, ids: &Tensor, dst: &mut Tensor, ne: usize, nr: usize, nc: usize, nt: usize, tk: usize, ncy: usize, f: Option<GgmlMmvqFusion<'_>>) -> Result<()> {
    if f.is_some_and(|v| v.x_bias.is_some() || v.gate_bias.is_some()) { return Err(Error::Unsupported("Metal ggml_moe_mmvq per-expert bias unsupported".into())); }
    let ids_st = if ids.ndim() == 2 && ids.dim(0)? == nt { ids.dim(1)? } else { tk };
    ctx.scope(|s| {
        let mt = s.engine().metal_inner()?; let mctx = mt.ctx(); let xf = s.alloc([nt * ncy, nc], DType::F32)?;
        let (xqr, xfr, wr, idr, dr) = (mt.resolve_tensor(x_q8)?, mt.resolve_tensor_mut(&xf)?, mt.resolve_tensor(ew)?, mt.resolve_tensor(ids)?, mt.resolve_tensor_mut(dst)?);
        dequant_q8_1(mctx, sl(&xqr), sl(&xfr), nt * ncy, nc)?;
        run_maybe_gated(s, sl(&wr), sl(&dr), nt * tk * nr, nr, nt * tk, f.and_then(|v| v.gate.map(|g| (g, v.glu_op, v.glu_limit))), None, None, |ws, ds| run_mul_mv_id(mctx, ws, ty, sl(&xfr), sl(&idr), ds, ne, nr, nc, nt, tk, ncy, ids_st))
    })
}
pub(crate) fn mmq(ctx: &StepCtx, w: &Tensor, ty: GgmlType, x: &Tensor, out: &mut Tensor, nr: usize, nc: usize, m: usize, gate: Option<(&Tensor, GgmlGluOp, f32)>) -> Result<()> {
    let xf = ensure_f32(ctx, x)?; let mt = ctx.engine().metal_inner()?; let mctx = mt.ctx();
    let (wr, xr, or) = (mt.resolve_tensor(w)?, mt.resolve_tensor(&xf)?, mt.resolve_tensor_mut(out)?);
    run_maybe_gated(ctx, sl(&wr), sl(&or), m * nr, nr, m, gate, None, None, |ws, ds| if m >= 8 { run_mul_mm(mctx, ws, ty, sl(&xr), ds, nr, nc, m) } else { run_mul_mv(mctx, ws, ty, sl(&xr), ds, nr, nc, m) })
}
pub(crate) fn moe_mmq(ctx: &StepCtx, ew: &Tensor, ty: GgmlType, x: &Tensor, ids: &Tensor, out: &mut Tensor, ne: usize, nr: usize, nc: usize, nt: usize, tk: usize, ncy: usize, ids_st: usize, gate: Option<(&Tensor, GgmlGluOp, f32)>) -> Result<()> {
    let xf = ensure_f32(ctx, x)?; let mt = ctx.engine().metal_inner()?; let mctx = mt.ctx();
    let (wr, xr, idr, or) = (mt.resolve_tensor(ew)?, mt.resolve_tensor(&xf)?, mt.resolve_tensor(ids)?, mt.resolve_tensor_mut(out)?);
    let (map0_smem, ne_i32) = (pad16(2 * ne * 4 + ne * tk * 2), to_i32(ne, "ne")?);
    let use_mm = nt >= 8 && mul_mm_id_map0_supported(tk) && map0_smem.max(8192) <= mctx.max_threadgroup_memory_length()
        && mctx.pipeline_max_threads(&format!("kernel_mul_mm_id_map0_ne20_{tk}"), &[MetalFnConst::I32(FC_MUL_MM + 7, ne_i32)]).is_ok_and(|x| ne <= x);
    let sc = if use_mm {
        let (tb, hb) = mul_mm_id_extra_bytes(ne, tk, nt);
        let (tpe, hids) = (ctx.alloc([tb], DType::U8)?, ctx.alloc([hb], DType::U8)?);
        let (tr, hr) = (mt.resolve_tensor_mut(&tpe)?, mt.resolve_tensor_mut(&hids)?);
        let nb11 = (nc * 4) as u64;
        let m0 = GgmlMetalKargsMulMmIdMap0 { ne10: to_i32(nc, "nc")?, ne11: to_i32(ncy, "ncy")?, nb11, nb12: nb11 * ncy as u64, ne21: to_i32(nt, "nt")?, ne20: to_i32(tk, "tk")?, nb21: (ids_st * 4) as u64 };
        ggml(mctx, &format!("kernel_mul_mm_id_map0_ne20_{tk}"), &[MetalFnConst::I32(FC_MUL_MM + 7, ne_i32)], &[sl(&idr), sl(&tr), sl(&hr)], &m0, MTLSize::d1(1), MTLSize::d1(ne), map0_smem)?;
        Some((tpe, hids, tr, hr))
    } else { None };
    run_maybe_gated(ctx, sl(&wr), sl(&or), nt * tk * nr, nr, nt * tk, gate, None, None, |ws, ds| {
        if let Some((_, _, ref tr, ref hr)) = sc {
            let (nb21, rb, nb11) = ((ids_st * 4) as u64, ty.row_bytes(nc)? as u64, (nc * 4) as u64);
            let (nb02, nb12) = (rb * nr as u64, nb11 * ncy as u64);
            let z = GgmlMetalKargsMulMmIdZero { ne0: to_i32(nr, "nr")?, nb1: (nr * 4) as u64, nb2: (tk * nr * 4) as u64, nb21 };
            ggml(mctx, "kernel_mul_mm_id_zero", &[], &[sl(&idr), ds], &z, MTLSize::d2(tk, nt), MTLSize::d1(32), 0)?;
            let mm = GgmlMetalKargsMulMmId { ne00: to_i32(nc, "nc")?, ne02: ne_i32, nb01: rb, nb02, nb03: nb02 * ne as u64, ne11: to_i32(ncy, "ncy")?, nb10: 4, nb11, nb12, nb13: nb12 * nt as u64, ne20: to_i32(tk, "tk")?, ne0: to_i32(nr, "nr")?, ne1: to_i32(tk, "tk")?, r2: 1, r3: 1 };
            ggml(mctx, &format!("kernel_mul_mm_id_{}_f32", ggml_metal_type_name(ty)?), &[MetalFnConst::Bool(FC_MUL_MM, !nc.is_multiple_of(32))], &[ws, sl(&xr), sl(tr), sl(hr), ds], &mm, MTLSize::d2(mul_mm_id_max_tiles(ne, tk, nt), nr.div_ceil(64)), MTLSize::d1(128), 8192)
        } else { run_mul_mv_id(mctx, ws, ty, sl(&xr), sl(&idr), ds, ne, nr, nc, nt, tk, ncy, ids_st) }
    })
}
pub(crate) fn set_kv_max(ctx: &StepCtx, d_sl: &Tensor, kv_max: &mut Tensor, mask: Option<&mut Tensor>, ns: usize, ntx: usize, nq: usize, cap: usize) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let (sr, kr, mr) = (m.resolve_tensor(d_sl)?, m.resolve_tensor_mut(kv_max)?, mask.map(|t| m.resolve_tensor_mut(t)).transpose()?);
    let p = SetKvMaxParams { n_seqs: to_i32(ns, "ns")?, ntiles_x: to_i32(ntx, "ntx")?, n_q: to_i32(nq, "nq")?, kv_capacity: to_i32(cap, "cap")?, has_mask: u32::from(mr.is_some()), _p0: 0, _p1: 0, _p2: 0 };
    let base = ns * ntx;
    mctx.dispatch_1d("strassen_ggml_set_kv_max", &[sl(&sr), sl(&kr), mr.as_ref().map_or_else(|| mctx.dummy_slice(), sl)], &p, if mr.is_some() { (ns * nq * cap).min(65536).max(base) } else { base })
}
pub(crate) fn kv_scatter(ctx: &StepCtx, ks: &Tensor, vs: &Tensor, pos: &Tensor, kc: &mut Tensor, vc: &mut Tensor, ty: GgmlType, ns: usize, nq: usize, nhk: usize, hd: usize, cap: usize, ring: bool) -> Result<()> {
    let (f, code, tg) = match ty {
        GgmlType::Bf16 => ("strassen_ggml_kv_scatter_dense", 0, hd.min(256)), GgmlType::F16 => ("strassen_ggml_kv_scatter_dense", 1, hd.min(256)),
        GgmlType::F32 => ("strassen_ggml_kv_scatter_dense", 2, hd.min(256)), GgmlType::F8E4m3 => ("strassen_ggml_kv_scatter_dense", 3, hd.min(256)),
        GgmlType::Q8_0 => ("strassen_ggml_kv_scatter_q8_0", 0, (hd / 32).clamp(1, 8) * 32), GgmlType::Q4_0 => ("strassen_ggml_kv_scatter_q4_0", 0, (hd / 32).clamp(1, 8) * 32),
        o => return Err(Error::Unsupported(format!("Metal ggml_kv_scatter unsupported {o:?}"))),
    };
    let m = ctx.engine().metal_inner()?;
    let (ksr, vsr, pr, kcr, vcr) = (m.resolve_tensor(ks)?, m.resolve_tensor(vs)?, m.resolve_tensor(pos)?, m.resolve_tensor_mut(kc)?, m.resolve_tensor_mut(vc)?);
    let p = KvScatterParams { kv_type: code, n_q: to_i32(nq, "nq")?, n_head_kv: to_i32(nhk, "nhk")?, head_dim: to_i32(hd, "hd")?, kv_capacity: to_i32(cap, "cap")?, is_ring: i32::from(ring), _p0: 0, _p1: 0 };
    bridge(m.ctx(), f, &[sl(&ksr), sl(&vsr), sl(&pr), sl(&kcr), sl(&vcr)], &p, MTLSize::d3(nq, nhk, ns * 2), MTLSize::d1(tg), 0)
}
pub(crate) fn qsa_sparse_mask(ctx: &StepCtx, iq: Option<&Tensor>, ik: &Tensor, pos: &Tensor, kc: &mut Tensor, pk: &mut Tensor, mask: Option<&mut Tensor>, m_n: usize, id: usize, ps: usize, tk: usize, cap: usize) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx(); let np = cap.div_ceil(ps);
    let p = QsaParams { m: to_i32(m_n, "m")?, indexer_dim: to_i32(id, "id")?, pool_size: to_i32(ps, "ps")?, top_k_blocks: to_i32(tk, "tk")?, kv_capacity: to_i32(cap, "cap")?, num_pools: to_i32(np, "np")?, _p0: 0, _p1: 0 };
    let (ikr, pr, kcr, pkr) = (m.resolve_tensor(ik)?, m.resolve_tensor(pos)?, m.resolve_tensor_mut(kc)?, m.resolve_tensor_mut(pk)?);
    mctx.dispatch_1d("strassen_ggml_qsa_scatter_keys", &[sl(&ikr), sl(&pr), sl(&kcr)], &p, m_n * id)?;
    mctx.dispatch_1d("strassen_ggml_qsa_update_pools", &[sl(&pr), sl(&kcr), sl(&pkr)], &p, m_n * id)?;
    if let (Some(iq_t), Some(m_t)) = (iq, mask) {
        let (iqr, mr) = (m.resolve_tensor(iq_t)?, m.resolve_tensor_mut(m_t)?);
        bridge(mctx, "strassen_ggml_qsa_sparse_mask", &[sl(&iqr), sl(&pr), sl(&pkr), sl(&mr)], &p, MTLSize::d1(m_n), MTLSize::d1(256), pad16(np * 5))?;
    }
    Ok(())
}
pub(crate) fn fattn_vec_workspace_plan(ctx: &StepCtx, cfg: &GgmlFattnVecConfig) -> Result<(usize, i32)> {
    let mctx = ctx.engine().metal_inner()?.ctx();
    let rc = [MetalFnConst::I32(FC_FLASH_ATTN_EXT_VEC_REDUCE, cfg.head_dim as i32), MetalFnConst::I32(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1, 32)];
    Ok(if cfg.kv_capacity >= 256 && mctx.pipeline_max_threads("kernel_flash_attn_ext_vec_reduce", &rc).is_ok_and(|x| x >= 1024) { (fattn_vec_tmp_bytes(cfg), 32) } else { (0, 1) })
}
pub(crate) fn fattn_vec(ctx: &StepCtx, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, sinks: Option<&Tensor>, ws: Option<&mut Tensor>, out: &mut Tensor, cfg: &GgmlFattnVecConfig) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let (qr, kr, vr, or) = (m.resolve_tensor(q)?, m.resolve_tensor(k)?, m.resolve_tensor(v)?, m.resolve_tensor_mut(out)?);
    let mr = mask.map(|t| { req_c(t, "mask", None)?; m.resolve_tensor(t) }).transpose()?;
    let sr = sinks.map(|t| { req_c(t, "sinks", None)?; m.resolve_tensor(t) }).transpose()?;
    let wsr = ws.map(|t| { req_c(t, "workspace", None)?; Ok::<_, Error>((m.resolve_tensor_mut(t)?, t.numel() * t.dtype().byte_size())) }).transpose()?;
    let kv_rb = cfg.kv_type.row_bytes(cfg.head_dim)?; let ns10 = (kv_rb / cfg.kv_type.type_size()) as i32;
    let nrows = cfg.n_seqs * cfg.n_q * cfg.n_head_q;
    let split = cfg.parallel_blocks != 1 && wsr.as_ref().is_some_and(|(_, b)| *b >= fattn_vec_tmp_bytes(cfg)) && fattn_vec_workspace_plan(ctx, cfg)?.1 == 32;
    let nwg: usize = if split { 32 } else { 1 };
    let mut nsg: usize = 1; while 2 * nwg * nsg * 32 < cfg.kv_capacity && nsg < 4 { nsg *= 2; }
    let dk_pad = cfg.head_dim.div_ceil(128) * 128;
    let smem = pad16((dk_pad + 128 + 2 * dk_pad) * nsg * 2 + if cfg.kv_type == GgmlType::F8E4m3 { 512 } else { 0 });
    let nhl2 = 1i32 << ((cfg.n_head_q as f32).log2().floor() as u32);
    let (kv_nb2, kv_nb3) = ((cfg.kv_capacity * kv_rb) as u64, (cfg.n_head_kv * cfg.kv_capacity * kv_rb) as u64);
    let args = GgmlMetalKargsFlashAttnExtVec {
        ne01: to_i32(cfg.n_q, "nq")?, ne02: to_i32(cfg.n_head_q, "nhq")?, ne03: to_i32(cfg.n_seqs, "ns")?,
        nb01: (cfg.head_dim * 4) as u64, nb02: (cfg.n_q * cfg.head_dim * 4) as u64, nb03: (cfg.n_head_q * cfg.n_q * cfg.head_dim * 4) as u64,
        ne11: to_i32(cfg.kv_capacity, "cap")?, ne_12_2: to_i32(cfg.n_head_kv, "nhk")?, ne_12_3: to_i32(cfg.n_seqs, "ns")?,
        ns10, nb11: kv_rb as u64, nb12: kv_nb2, nb13: kv_nb3, ns20: ns10, nb21: kv_rb as u64, nb22: kv_nb2, nb23: kv_nb3,
        ne31: to_i32(cfg.n_q, "nq")?, ne32: 1, ne33: to_i32(cfg.n_seqs, "ns")?, nb31: (cfg.kv_capacity * 2) as u64, nb32: 0, nb33: (cfg.n_q * cfg.kv_capacity * 2) as u64,
        ne1: to_i32(cfg.n_head_q, "ne1")?, ne2: to_i32(cfg.n_q, "ne2")?, ne3: to_i32(cfg.n_seqs, "ne3")?,
        scale: if cfg.logit_softcap != 0.0 { cfg.scale / cfg.logit_softcap } else { cfg.scale },
        max_bias: cfg.max_bias, m0: 2.0f32.powf(-cfg.max_bias / nhl2 as f32), m1: 2.0f32.powf(-(cfg.max_bias * 0.5) / nhl2 as f32),
        n_head_log2: nhl2, logit_softcap: cfg.logit_softcap, n_kv_max_padded: 0,
    };
    let c = [MetalFnConst::Bool(FC_FLASH_ATTN_EXT_VEC, mr.is_some()), MetalFnConst::Bool(FC_FLASH_ATTN_EXT_VEC + 1, sr.is_some()), MetalFnConst::Bool(FC_FLASH_ATTN_EXT_VEC + 2, cfg.max_bias != 0.0), MetalFnConst::Bool(FC_FLASH_ATTN_EXT_VEC + 3, cfg.logit_softcap != 0.0), MetalFnConst::Bool(FC_FLASH_ATTN_EXT_VEC + 4, false), MetalFnConst::Bool(FC_FLASH_ATTN_EXT_VEC + 5, false), MetalFnConst::Bool(FC_FLASH_ATTN_EXT_VEC + 6, false), MetalFnConst::I32(FC_FLASH_ATTN_EXT_VEC + 20, ns10), MetalFnConst::I32(FC_FLASH_ATTN_EXT_VEC + 21, ns10), MetalFnConst::I32(FC_FLASH_ATTN_EXT_VEC + 22, nsg as i32), MetalFnConst::I32(FC_FLASH_ATTN_EXT_VEC + 23, nwg as i32)];
    let target = if split { sl(&wsr.as_ref().expect("checked").0) } else { sl(&or) };
    ggml(mctx, &format!("kernel_flash_attn_ext_vec_{}_dk{}_dv{}", ggml_metal_type_name(cfg.kv_type)?, cfg.head_dim, cfg.head_dim), &c, &[sl(&qr), sl(&kr), sl(&vr), mr.as_ref().map_or(sl(&qr), sl), sr.as_ref().map_or(sl(&qr), sl), mctx.dummy_slice(), target, sl(&qr)], &args, MTLSize::d3(cfg.n_q, cfg.n_head_q, cfg.n_seqs * nwg), MTLSize::d3(32, nsg, 1), smem)?;
    if split {
        let rc = [MetalFnConst::I32(FC_FLASH_ATTN_EXT_VEC_REDUCE, cfg.head_dim as i32), MetalFnConst::I32(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1, nwg as i32)];
        ggml(mctx, "kernel_flash_attn_ext_vec_reduce", &rc, &[target, sl(&or)], &GgmlMetalKargsFlashAttnExtVecReduce { nrows: to_i32(nrows, "nr")? }, MTLSize::d1(nrows), MTLSize::d1(32 * nwg), 0)?;
    }
    Ok(())
}
pub(crate) fn gdn_step(ctx: &StepCtx, q: &Tensor, k: &Tensor, v: &Tensor, g: &Tensor, beta: &Tensor, sin: &Tensor, dst: &mut Tensor, sout: &mut Tensor, cfg: &GgmlGdnConfig) -> Result<()> {
    let n_seq_q = cfg.n_seqs / cfg.rq3;
    if !matches!(cfg.s_v, 32 | 64 | 128) || (cfg.rq3 > 1 && n_seq_q > 1) { return Err(Error::Unsupported(format!("Metal ggml_gdn unsupported s_v={} rq3={}", cfg.s_v, cfg.rq3))); }
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let (qr, kr, vr, gr, br, sir, dr, sor) = (m.resolve_tensor(q)?, m.resolve_tensor(k)?, m.resolve_tensor(v)?, m.resolve_tensor(g)?, m.resolve_tensor(beta)?, m.resolve_tensor(sin)?, m.resolve_tensor_mut(dst)?, m.resolve_tensor_mut(sout)?);
    let (nsg, q_nb3) = (cfg.s_v / 32, if cfg.rq3 > 1 { 0 } else { (cfg.sq3 * 4) as u64 });
    let args = GgmlMetalKargsGatedDeltaNet {
        ne00: to_i32(cfg.s_v, "sv")?, ne01: to_i32(cfg.h_qk, "hqk")?, ne02: to_i32(cfg.n_tokens, "nt")?, ne03: to_i32(n_seq_q, "nsq")?, nb00: 4, nb01: (cfg.sq1 * 4) as u64, nb02: (cfg.sq2 * 4) as u64, nb03: q_nb3,
        ne10: to_i32(cfg.s_v, "sv")?, ne11: to_i32(cfg.h_qk, "hqk")?, ne12: to_i32(cfg.n_tokens, "nt")?, ne13: to_i32(n_seq_q, "nsq")?, nb10: 4, nb11: (cfg.sq1 * 4) as u64, nb12: (cfg.sq2 * 4) as u64, nb13: q_nb3,
        ne20: to_i32(cfg.s_v, "sv")?, ne21: to_i32(cfg.h_v, "hv")?, ne22: to_i32(cfg.n_tokens, "nt")?, ne23: to_i32(cfg.n_seqs, "ns")?, nb20: 4, nb21: (cfg.sv1 * 4) as u64, nb22: (cfg.sv2 * 4) as u64, nb23: (cfg.sv3 * 4) as u64,
        ns02: cfg.sq2 as i32, ns12: cfg.sq2 as i32, ns22: cfg.sv2 as i32, ne0: to_i32(cfg.s_v * cfg.h_v, "ne0")?, ne1: to_i32(cfg.n_tokens, "nt")?, ne2: to_i32(cfg.n_seqs, "ns")?, ne3: 1,
        nb0: 4, nb1: (cfg.s_v * cfg.h_v * 4) as u64, nb2: (cfg.n_tokens * cfg.s_v * cfg.h_v * 4) as u64, nb3: 0, nb_out: (cfg.s_v * cfg.s_v * cfg.h_v * cfg.n_seqs) as u64,
        n_pend: 0, keep: 0, nb61: 0, nb62: 0, nb63: 0, nb71: 0, nb72: 0, nb73: 0, nb81: 0, nb82: 0, nb83: 0,
    };
    let c = [MetalFnConst::I16(FC_GATED_DELTA_NET, cfg.s_v as i16), MetalFnConst::I16(FC_GATED_DELTA_NET + 1, if cfg.kda { cfg.s_v as i16 } else { 1 }), MetalFnConst::I16(FC_GATED_DELTA_NET + 2, 1), MetalFnConst::Bool(FC_GATED_DELTA_NET + 3, false)];
    ggml(mctx, &format!("kernel_gated_delta_net_f32_{nsg}"), &c, &[sl(&qr), sl(&kr), sl(&vr), sl(&gr), sl(&br), sl(&sir), sl(&dr), sl(&sor), sl(&qr), sl(&qr), sl(&qr), sl(&qr)], &args, MTLSize::d3(cfg.s_v / nsg, cfg.h_v, cfg.n_seqs), MTLSize::d3(32, nsg, 1), 0)?;
    let def_sc = 1.0f32 / (cfg.s_v as f32).sqrt();
    if cfg.scale != 0.0 && (cfg.scale - def_sc).abs() > 1e-5 { mctx.scale_in_place(sl(&dr), cfg.scale / def_sc, cfg.n_seqs * cfg.n_tokens * cfg.h_v * cfg.s_v, MetalDType::F32)?; }
    Ok(())
}
pub(crate) fn ssm_conv(ctx: &StepCtx, cx: &Tensor, cw: &Tensor, bias: Option<&Tensor>, dst: &mut Tensor, cfg: &GgmlSsmConvConfig) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let (xr, wr, dr) = (m.resolve_tensor(cx)?, m.resolve_tensor(cw)?, m.resolve_tensor_mut(dst)?);
    let (ncs, silu, s4) = (cfg.nc - 1 + cfg.n_t, cfg.apply_silu && bias.is_none(), if cfg.nc.is_multiple_of(4) { "_4" } else { "" });
    let args = GgmlMetalKargsSsmConv { ne00: ncs as i64, ne01: cfg.nr as i64, ne02: cfg.n_s as i64, nb00: 4, nb01: (ncs * 4) as u64, nb02: (cfg.nr * ncs * 4) as u64, ne11: cfg.nr as i64, nb10: 4, nb11: (cfg.nc * 4) as u64, ne0: cfg.nr as i64, ne1: cfg.n_t as i64, ne2: cfg.n_s as i64, nb0: 4, nb1: (cfg.nr * 4) as u64, nb2: (cfg.n_t * cfg.nr * 4) as u64 };
    if cfg.n_t > 1 {
        let bs = match cfg.n_t { n if n > 128 => 256, n if n > 64 => 128, n if n > 32 => 64, n if n > 16 => 32, n if n > 8 => 16, n if n > 4 => 8, _ => 2 };
        ggml(mctx, &format!("kernel_ssm_conv_f32_f32_batched{s4}"), &[MetalFnConst::I16(FC_SSM_CONV, bs as i16), MetalFnConst::Bool(FC_SSM_CONV + 1, silu), MetalFnConst::I32(FC_SSM_CONV + 2, to_i32(cfg.nc, "nc")?)], &[sl(&xr), sl(&wr), sl(&dr)], &args, MTLSize::d3(cfg.nr, cfg.n_t.div_ceil(bs), cfg.n_s), MTLSize::d1(bs), 0)?;
    } else {
        ggml(mctx, &format!("kernel_ssm_conv_f32_f32{s4}"), &[MetalFnConst::Bool(FC_SSM_CONV + 1, silu), MetalFnConst::I32(FC_SSM_CONV + 2, to_i32(cfg.nc, "nc")?)], &[sl(&xr), sl(&wr), sl(&dr)], &args, MTLSize::d3(cfg.nr, cfg.n_t, cfg.n_s), MTLSize::d1(1), 0)?;
    }
    if let Some(b) = bias {
        req_c(b, "bias", Some(DType::F32))?; let br = m.resolve_tensor(b)?;
        mctx.broadcast_channel_add_in_place(sl(&dr), sl(&br), 1, cfg.nr, cfg.n_s * cfg.n_t, true, MetalDType::F32)?;
        if cfg.apply_silu { mctx.silu(sl(&dr), sl(&dr), cfg.n_s * cfg.n_t * cfg.nr, MetalDType::F32)?; }
    }
    Ok(())
}
pub(crate) fn ssm_conv_state(ctx: &StepCtx, st: &Tensor, cols: Option<&Tensor>, x: &Tensor, cw: &Tensor, store: &mut Tensor, dst: &mut Tensor, cfg: &GgmlSsmConvStateConfig) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let (str_, xr, wr, stor, dr) = (m.resolve_tensor(st)?, m.resolve_tensor(x)?, m.resolve_tensor(cw)?, m.resolve_tensor_mut(store)?, m.resolve_tensor_mut(dst)?);
    let cr = cols.map(|c| { req_c(c, "cols", Some(DType::I32))?; m.resolve_tensor(c) }).transpose()?;
    let p = SsmConvStateParams { state_sc: cfg.state_sc, state_sj: cfg.state_sj, state_ss: cfg.state_ss, cols_ss: cfg.cols_ss, x_st: cfg.x_st, x_ss: cfg.x_ss, store_sc: cfg.store_sc, store_sj: cfg.store_sj, store_ss: cfg.store_ss, n_dst: cfg.n_dst, conv_w_nb1: i64::from(cfg.conv_w_nb1), silu_dst_nb1: i64::from(cfg.silu_dst_nb1), silu_dst_nb2: i64::from(cfg.silu_dst_nb2), nr: to_i32(cfg.nr, "nr")?, n_t: to_i32(cfg.n_t, "nt")?, n_s: to_i32(cfg.n_s, "ns")?, d_conv: to_i32(cfg.d_conv, "dc")?, has_cols: u32::from(cr.is_some()), _p0: 0, _p1: 0 };
    bridge(mctx, "strassen_ggml_ssm_conv_state_f32", &[sl(&str_), cr.as_ref().map_or_else(|| mctx.dummy_slice(), sl), sl(&xr), sl(&wr), sl(&stor), sl(&dr)], &p, MTLSize::d2(cfg.n_s, cfg.nr.div_ceil(128)), MTLSize::d1(128), 0)
}
pub(crate) fn rope(ctx: &StepCtx, src: &Tensor, pos: &Tensor, ff: Option<&Tensor>, dst_opt: Option<&mut Tensor>, p: &GgmlRopeParams) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let ffr = ff.map(|f| { req_c(f, "freq_factors", Some(DType::F32))?; m.resolve_tensor(f) }).transpose()?;
    let run = |s_sl: MetalBufSlice<'_>, d_sl: MetalBufSlice<'_>, dt: MetalDType, rp: &GgmlRopeParams| -> Result<()> {
        let (suf, eb) = match dt { MetalDType::F32 => ("f32", 4u64), MetalDType::F16 => ("f16", 2u64), MetalDType::Bf16 => unreachable!() };
        let (kind, imr) = match rp.mode { GgmlRopeMode::Neox => ("neox", false), GgmlRopeMode::MRope => ("multi", false), GgmlRopeMode::IMRope => ("multi", true), GgmlRopeMode::Vision => ("vision", false), GgmlRopeMode::Normal => ("norm", false) };
        let (f, c, pr) = (format!("kernel_rope_{kind}_{suf}"), [MetalFnConst::Bool(FC_ROPE, imr), MetalFnConst::Bool(FC_ROPE + 1, false)], m.resolve_tensor(pos)?);
        let args = GgmlMetalKargsRope { ne00: to_i32(rp.ne00, "ne00")?, ne01: to_i32(rp.ne01, "ne01")?, ne02: to_i32(rp.ne02, "ne02")?, ne03: to_i32(rp.ne03, "ne03")?, nb00: eb, nb01: rp.s01 as u64 * eb, nb02: rp.s02 as u64 * eb, nb03: rp.s03 as u64 * eb, ne0: to_i32(rp.ne00, "ne0")?, ne1: to_i32(rp.ne01, "ne1")?, ne2: to_i32(rp.ne02, "ne2")?, ne3: to_i32(rp.ne03, "ne3")?, nb0: eb, nb1: rp.s1 as u64 * eb, nb2: rp.s2 as u64 * eb, nb3: rp.s3 as u64 * eb, n_past: 0, n_dims: to_i32(rp.n_dims, "nd")?, n_offs: 0, n_ctx_orig: to_i32(rp.n_ctx_orig, "nco")?, freq_base: rp.freq_base, freq_scale: rp.freq_scale, ext_factor: rp.ext_factor, attn_factor: rp.attn_factor, beta_fast: rp.beta_fast, beta_slow: rp.beta_slow, sect_0: rp.sections[0], sect_1: rp.sections[1], sect_2: rp.sections[2], sect_3: rp.sections[3], src2: ffr.is_some(), inplace: rp.inplace };
        let nth = rp.ne00.min(1024).min(mctx.pipeline_max_threads(&f, &c)?);
        ggml(mctx, &f, &c, &[s_sl, sl(&pr), ffr.as_ref().map_or(s_sl, sl), d_sl], &args, MTLSize::d3(rp.ne01, rp.ne02, rp.ne03), MTLSize::d1(nth), 0)
    };
    let inplace = dst_opt.is_none();
    let rp = if inplace { GgmlRopeParams { s1: p.s01, s2: p.s02, s3: p.s03, inplace: true, ..*p } } else { *p };
    let dst_ref = dst_opt.as_deref().unwrap_or(src);
    if src.dtype() == dst_ref.dtype() && matches!(src.dtype(), DType::F32 | DType::Fp16) {
        let (sr, dr) = if inplace { let r = m.resolve_tensor_mut(src)?; (r.clone(), r) } else { (m.resolve_tensor(src)?, m.resolve_tensor_mut(dst_ref)?) };
        return run(sl(&sr), sl(&dr), MetalDType::from_dtype(src.dtype())?, &rp);
    }
    ctx.scope(|s| {
        let sf = ensure_f32(s, src)?; let (sfr, dr) = (m.resolve_tensor_mut(&sf)?, m.resolve_tensor_mut(dst_ref)?);
        if inplace {
            run(sl(&sfr), sl(&sfr), MetalDType::F32, &rp)?;
            return mctx.cast_dtype(sl(&sfr), sl(&dr), src.numel(), MetalDType::F32, MetalDType::from_dtype(src.dtype())?);
        }
        let rp_oop = GgmlRopeParams { inplace: false, ..rp };
        if dst_ref.dtype() == DType::F32 { return run(sl(&sfr), sl(&dr), MetalDType::F32, &rp_oop); }
        let df = s.alloc(dst_ref.dim_vec(), DType::F32)?; let dfr = m.resolve_tensor_mut(&df)?;
        run(sl(&sfr), sl(&dfr), MetalDType::F32, &rp_oop)?;
        mctx.cast_dtype(sl(&dfr), sl(&dr), dst_ref.numel(), MetalDType::F32, MetalDType::from_dtype(dst_ref.dtype())?)
    })
}
pub(crate) fn topk_moe(ctx: &StepCtx, logits: &Tensor, bias: Option<&Tensor>, w_out: &mut Tensor, ids_out: &mut Tensor, cfg: &GgmlTopkMoeConfig) -> Result<()> {
    if cfg.delayed_softmax || cfg.n_groups > 0 || cfg.n_experts > 1024 { return Err(Error::Unsupported(format!("Metal topk_moe unsupported config (delayed={}, groups={}, experts={})", cfg.delayed_softmax, cfg.n_groups, cfg.n_experts))); }
    let m = ctx.engine().metal_inner()?;
    let (lr, wr, ir) = (m.resolve_tensor(logits)?, m.resolve_tensor_mut(w_out)?, m.resolve_tensor_mut(ids_out)?);
    let br = bias.map(|b| { req_c(b, "bias", Some(DType::F32))?; m.resolve_tensor(b) }).transpose()?;
    let args = GgmlMetalKargsTopkMoe { ne01: to_i32(cfg.n_rows, "nr")?, nb01: (cfg.n_experts * 4) as u64, nb1_ids: (cfg.n_experts * 4) as u64, clamp: cfg.clamp_val, bias: cfg.norm_bias, scale: cfg.scale_val };
    let c = [MetalFnConst::Bool(FC_TOPK_MOE, cfg.with_norm), MetalFnConst::I32(FC_TOPK_MOE + 1, to_i32(cfg.n_experts, "ne")?), MetalFnConst::I32(FC_TOPK_MOE + 2, to_i32(cfg.n_expert_used, "tk")?), MetalFnConst::I32(FC_TOPK_MOE + 3, if cfg.use_sqrt_softplus { 1 } else if cfg.use_sigmoid { 2 } else { 0 }), MetalFnConst::Bool(FC_TOPK_MOE + 4, br.is_some())];
    ggml(m.ctx(), "kernel_topk_moe_f32", &c, &[sl(&lr), sl(&wr), sl(&ir), br.as_ref().map_or(sl(&lr), sl)], &args, MTLSize::d1(cfg.n_rows), MTLSize::d1(32), 0)
}
pub(crate) fn argsort_f32(ctx: &StepCtx, x: &Tensor, dst: &mut Tensor, nr: usize, nc: usize, desc: bool) -> Result<()> {
    ctx.scope(|s| {
        let m = s.engine().metal_inner()?; let mctx = m.ctx(); let ord = if desc { "desc" } else { "asc" };
        let (fs, fm) = (format!("kernel_argsort_f32_i32_{ord}"), format!("kernel_argsort_merge_f32_i32_{ord}"));
        let max_tg = mctx.pipeline_max_threads(&fs, &[])?;
        let mut nth = 1usize; while nth < nc && 2 * nth <= max_tg { nth *= 2; }
        let npr = nc.div_ceil(nth); let tmp = if npr > 1 { Some(s.alloc([nr * nc], DType::I32)?) } else { None };
        let (xr, dr, tr) = (m.resolve_tensor(x)?, m.resolve_tensor_mut(dst)?, tmp.as_ref().map(|t| m.resolve_tensor_mut(t)).transpose()?);
        let (mut cd, mut ct) = (sl(&dr), tr.as_ref().map_or(sl(&dr), sl));
        if npr > 1 && npr.next_power_of_two().trailing_zeros() % 2 == 1 { std::mem::swap(&mut cd, &mut ct); }
        let (nb01, nb02) = ((nc * 4) as u64, (nr * nc * 4) as u64);
        let args = GgmlMetalKargsArgsort { ne00: to_i32(nc, "nc")?, ne01: to_i32(nr, "nr")?, ne02: 1, ne03: 1, nb00: 4, nb01, nb02, nb03: nb02, ne0: to_i32(nc, "nc")?, ne1: to_i32(nr, "nr")?, ne2: 1, ne3: 1, top_k: nth as i32 };
        ggml(mctx, &fs, &[], &[sl(&xr), cd], &args, MTLSize::d1(npr * nr), MTLSize::d1(nth), pad16(nth * 4))?;
        let mut len = nth;
        while len < nc {
            let mn = 512.min(mctx.pipeline_max_threads(&fm, &[])?);
            let ma = GgmlMetalKargsArgsortMerge { ne00: nc as i64, ne01: nr as i64, ne02: 1, ne03: 1, nb00: 4, nb01, nb02, nb03: nb02, ne0: to_i32(nc, "nc")?, ne1: to_i32(nr, "nr")?, ne2: 1, ne3: 1, top_k: to_i32(nc, "nc")?, len: to_i32(len, "len")? };
            ggml(mctx, &fm, &[], &[sl(&xr), cd, ct], &ma, MTLSize::d1(nc.div_ceil(2 * len) * nr), MTLSize::d1(mn), 0)?;
            std::mem::swap(&mut cd, &mut ct); len <<= 1;
        }
        Ok(())
    })
}
pub(crate) fn get_rows(ctx: &StepCtx, table: &Tensor, ty: GgmlType, ids: &Tensor, dst: &mut Tensor, ne00: usize) -> Result<()> {
    let n_ids = ids.numel(); if n_ids == 0 { return Ok(()); }
    let direct = dst.dtype() == DType::F32 || (ty == GgmlType::I32 && dst.dtype() == DType::I32);
    if !direct && (!matches!(dst.dtype(), DType::Fp16 | DType::Bf16) || ty == GgmlType::I32) { return Err(Error::Unsupported(format!("Metal ggml_get_rows unsupported table={ty:?} -> dst={}", dst.dtype()))); }
    ctx.scope(|s| {
        let m = s.engine().metal_inner()?; let mctx = m.ctx(); let f = format!("kernel_get_rows_{}", ggml_metal_type_name(ty)?);
        let ne00t = if ty.is_quantized() { ne00 / 16 } else { ne00 };
        let (tb, out_rb) = ((table.numel() * table.dtype().byte_size()) as u64, (ne00 * 4) as u64);
        let args = GgmlMetalKargsGetRows { ne00t: to_i32(ne00t, "ne00t")?, ne00: to_i32(ne00, "ne00")?, nb01: ty.row_bytes(ne00)? as u64, nb02: tb, nb03: tb, ne10: to_i32(n_ids, "n")?, nb10: 4, nb11: (n_ids * 4) as u64, nb12: (n_ids * 4) as u64, nb1: out_rb, nb2: out_rb * n_ids as u64, nb3: out_rb * n_ids as u64 };
        let nth = ne00t.min(mctx.pipeline_max_threads(&f, &[])?).max(1);
        let (tr, ir, dr) = (m.resolve_tensor(table)?, m.resolve_tensor(ids)?, m.resolve_tensor_mut(dst)?);
        if direct { return ggml(mctx, &f, &[], &[sl(&tr), sl(&ir), sl(&dr)], &args, MTLSize::d1(ne00t.div_ceil(nth) * n_ids), MTLSize::d1(nth), 0); }
        let tmp = s.alloc([n_ids, ne00], DType::F32)?; let tmpr = m.resolve_tensor_mut(&tmp)?;
        ggml(mctx, &f, &[], &[sl(&tr), sl(&ir), sl(&tmpr)], &args, MTLSize::d1(ne00t.div_ceil(nth) * n_ids), MTLSize::d1(nth), 0)?;
        mctx.cast_dtype(sl(&tmpr), sl(&dr), n_ids * ne00, MetalDType::F32, MetalDType::from_dtype(dst.dtype())?)
    })
}

// ---- General `qwen-lm` Metal bridge dispatch (`nn/ops.rs` & `nn/moe.rs`) ----
pub(crate) fn mul(ctx: &StepCtx, a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    let (mdt, m) = (MetalDType::from_dtype(a.dtype())?, ctx.engine().metal_inner()?);
    let (ar, br, or) = (m.resolve_tensor(a)?, m.resolve_tensor(b)?, m.resolve_tensor_mut(out)?);
    m.ctx().dispatch_1d(&format!("mul_{}", mdt.suffix()), &[sl(&ar), sl(&br), sl(&or)], &ElemParams { count: to_u32(out.numel(), "c")?, mode: 0, alpha: 0.0, beta: 0.0 }, out.numel())
}
pub(crate) fn unary(ctx: &StepCtx, x: &Tensor, out: &Tensor, op: UnaryOp) -> Result<()> {
    let (mdt, m) = (MetalDType::from_dtype(x.dtype())?, ctx.engine().metal_inner()?); let mctx = m.ctx();
    let (xr, or) = (m.resolve_tensor(x)?, m.resolve_tensor_mut(out)?);
    if !mctx.has_ggml_kernels() { return match op { UnaryOp::GeluErf => mctx.gelu(sl(&xr), sl(&or), out.numel(), false, mdt), o => Err(Error::Unsupported(format!("Metal nn::unary({o:?}) requires universal ggml metallib"))) }; }
    let (mode, alpha) = match op { UnaryOp::Relu => (0, 0.0), UnaryOp::GeluErf => (1, 0.0), UnaryOp::Sigmoid => (2, 0.0), UnaryOp::TwoSigmoid => (3, 0.0), UnaryOp::LeakyRelu(s) => (4, s), UnaryOp::Softplus => (5, 0.0) };
    mctx.dispatch_1d(&format!("unary_{}", mdt.suffix()), &[sl(&xr), sl(&or)], &ElemParams { count: to_u32(out.numel(), "c")?, mode, alpha, beta: 0.0 }, out.numel())
}
pub(crate) fn bmm_nt_f32(ctx: &StepCtx, a: &Tensor, b: &Tensor, out: &Tensor, batches: usize, m: usize, n: usize, k: usize) -> Result<()> {
    let mt = ctx.engine().metal_inner()?; let (ar, br, or) = (mt.resolve_tensor(a)?, mt.resolve_tensor(b)?, mt.resolve_tensor_mut(out)?);
    for bi in 0..batches { mt.ctx().matmul_nt(sl_off(&ar, bi * m * k * 4), sl_off(&br, bi * n * k * 4), None, sl_off(&or, bi * m * n * 4), m, n, k, MetalDType::F32)?; }
    Ok(())
}
pub(crate) fn l2_normalize_rows_f32(ctx: &StepCtx, x: &Tensor, out: &Tensor, rows: usize, cols: usize, eps: f32) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let (xr, or) = (m.resolve_tensor(x)?, m.resolve_tensor_mut(out)?);
    bridge(m.ctx(), "l2_normalize_rows_f32", &[sl(&xr), sl(&or)], &L2NormParams { rows: to_u32(rows, "r")?, cols: to_u32(cols, "c")?, eps, _p0: 0 }, MTLSize::d1(rows), MTLSize::d1(256), 0)
}
pub(crate) fn gdn_decay_gate(ctx: &StepCtx, a: &Tensor, al: &Tensor, dtb: &Tensor, b: Option<&Tensor>, g_out: &mut Tensor, bo: Option<&mut Tensor>, rows: usize, nh: usize) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let (ar, alr, dtr, gor) = (m.resolve_tensor(a)?, m.resolve_tensor(al)?, m.resolve_tensor(dtb)?, m.resolve_tensor_mut(g_out)?);
    let (br, bor) = (b.map(|t| m.resolve_tensor(t)).transpose()?, bo.map(|t| m.resolve_tensor_mut(t)).transpose()?);
    let p = GdnDecayGateParams { rows: to_u32(rows, "r")?, num_v_heads: to_u32(nh, "h")?, a_log_dtype: MetalDType::from_dtype(al.dtype())?.code(), dt_bias_dtype: MetalDType::from_dtype(dtb.dtype())?.code(), has_beta: u32::from(br.is_some() && bor.is_some()), _p0: 0, _p1: 0, _p2: 0 };
    mctx.dispatch_1d("gdn_decay_gate_f32", &[sl(&ar), sl(&alr), sl(&dtr), br.as_ref().map_or_else(|| mctx.dummy_slice(), sl), sl(&gor), bor.as_ref().map_or_else(|| mctx.dummy_slice(), sl)], &p, rows * nh)
}
pub(crate) fn moe_weighted_sum_f32(ctx: &StepCtx, exp: &Tensor, w: &Tensor, dst: &mut Tensor, m_n: usize, tk: usize, h: usize, acc: bool) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let (er, wr, dr) = (m.resolve_tensor(exp)?, m.resolve_tensor(w)?, m.resolve_tensor_mut(dst)?);
    m.ctx().dispatch_1d("moe_weighted_sum_f32", &[sl(&er), sl(&wr), sl(&dr)], &MoeWeightedSumParams { m: to_u32(m_n, "m")?, top_k: to_u32(tk, "tk")?, hidden: to_u32(h, "h")?, accumulate: u32::from(acc) }, m_n * h)
}
pub(crate) fn ple_gather_conv_f32(ctx: &StepCtx, tab: &Tensor, hr: &Tensor, cw: &Tensor, hi: Option<&Tensor>, co: &mut Tensor, ho: Option<&mut Tensor>, tr_n: usize, m_n: usize, nh: usize, dp: usize, ks: usize, dil: usize, hw: usize) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx();
    let (tr, hrr, wr, cor) = (m.resolve_tensor(tab)?, m.resolve_tensor(hr)?, m.resolve_tensor(cw)?, m.resolve_tensor_mut(co)?);
    let (hir, hor) = (hi.map(|t| m.resolve_tensor(t)).transpose()?, ho.filter(|_| hw > 0).map(|t| m.resolve_tensor_mut(t)).transpose()?);
    let p = PleParams { table_rows: to_i32(tr_n, "tr")?, table_dtype: MetalDType::from_dtype(tab.dtype())?.code(), conv_w_dtype: MetalDType::from_dtype(cw.dtype())?.code(), m: to_i32(m_n, "m")?, num_heads: to_i32(nh, "nh")?, d_ple: to_i32(dp, "dp")?, kernel_size: to_i32(ks, "ks")?, dilation: to_i32(dil, "dil")?, hist_w: to_i32(hw, "hw")?, has_hist_in: u32::from(hir.is_some() && hw > 0), inv_heads: 1.0 / nh as f32, _p0: 0 };
    let hi_s = hir.as_ref().map_or_else(|| mctx.dummy_slice(), sl);
    mctx.dispatch_1d("ple_gather_conv_f32", &[sl(&tr), sl(&hrr), sl(&wr), hi_s, sl(&cor)], &p, m_n * dp)?;
    if let Some(hor) = hor { mctx.dispatch_1d("ple_update_hist_f32", &[sl(&tr), sl(&hrr), hi_s, sl(&hor)], &p, dp * hw)?; }
    Ok(())
}
pub(crate) fn argmax_f32(ctx: &StepCtx, logits: &Tensor, dst: &mut Tensor, vocab_size: usize) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let (lr, dr) = (m.resolve_tensor(logits)?, m.resolve_tensor_mut(dst)?);
    bridge(m.ctx(), "argmax_f32", &[sl(&lr), sl(&dr)], &ArgmaxParams { vocab_size: to_i32(vocab_size, "v")?, _p0: 0, _p1: 0, _p2: 0 }, MTLSize::d1(1), MTLSize::d1(256), 0)
}
fn dispatch_copy_u8(mctx: &MetalContext, src: MetalBufSlice<'_>, dst: MetalBufSlice<'_>, shape: &[usize], ss: &[usize], ds: &[usize]) -> Result<()> {
    let count: usize = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| Error::Config("copy_strided_u8 overflow".into()))?;
    if count == 0 { return Ok(()); }
    if shape.len() > 6 { return Err(Error::Config(format!("Metal copy_strided_u8 rank {} > 6", shape.len()))); }
    let (mut sh, mut s0, mut d0) = ([1u32; 6], [0u32; 6], [0u32; 6]);
    for i in 0..shape.len() { sh[i] = to_u32(shape[i], "sh")?; s0[i] = to_u32(ss[i], "ss")?; d0[i] = to_u32(ds[i], "ds")?; }
    mctx.dispatch_1d("copy_strided_u8", &[src, dst], &CopyStridedParams { count: to_u32(count, "c")?, ndim: shape.len() as u32, shape: sh, src_strides: s0, dst_strides: d0 }, count)
}
pub(crate) fn copy_strided_u8_tensor(ctx: &StepCtx, src: &Tensor, dst: &mut Tensor) -> Result<()> {
    if !matches!(src.dtype(), DType::U8 | DType::I32 | DType::Fp8E4m3) { return Err(Error::Unsupported(format!("Metal nn::copy_into unsupported dtype {}", src.dtype()))); }
    let m = ctx.engine().metal_inner()?; let (sr, dr) = (m.resolve_tensor(src)?, m.resolve_tensor_mut(dst)?);
    if Arc::ptr_eq(&sr.0, &dr.0) && sr.1 == dr.1 && src.strides() == dst.strides() { return Ok(()); }
    let eb = src.dtype().byte_size();
    if src.is_contiguous() && dst.is_contiguous() { return dispatch_copy_u8(m.ctx(), sl(&sr), sl(&dr), &[src.numel() * eb], &[1], &[1]); }
    let (mut sh, mut ss, mut ds) = (src.shape().to_vec(), src.strides().iter().map(|&s| s * eb).collect::<Vec<_>>(), dst.strides().iter().map(|&s| s * eb).collect::<Vec<_>>());
    if eb > 1 { sh.push(eb); ss.push(1); ds.push(1); }
    dispatch_copy_u8(m.ctx(), sl(&sr), sl(&dr), &sh, &ss, &ds)
}
pub(crate) fn copy_rows_coalesced(ctx: &StepCtx, src: &Tensor, dst: &Tensor, row_elems: usize, dtype: DType, src_rows: &[usize], dst_rows: &[usize]) -> Result<()> {
    let m = ctx.engine().metal_inner()?; let mctx = m.ctx(); let (sr, dr) = (m.resolve_tensor(src)?, m.resolve_tensor_mut(dst)?);
    let (row_bytes, mdt) = (row_elems * dtype.byte_size(), MetalDType::from_dtype(dtype).ok());
    let mut i = 0usize;
    while i < src_rows.len() {
        let (s0, d0) = (src_rows[i], dst_rows[i]); let mut run = 1usize;
        while i + run < src_rows.len() && src_rows[i + run] == s0 + run && dst_rows[i + run] == d0 + run { run += 1; }
        let (s_sl, d_sl) = (sl_off(&sr, s0 * row_bytes), sl_off(&dr, d0 * row_bytes));
        if let Some(dt) = mdt { mctx.copy_strided(s_sl, d_sl, &[run * row_elems], &[1], &[1], dt)?; } else { dispatch_copy_u8(mctx, s_sl, d_sl, &[run * row_bytes], &[1], &[1])?; }
        i += run;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ggml_metal_kargs_and_bridge_abi_layouts_match_b13235() {
        assert_eq!((size_of::<GgmlMetalKargsMulMv>(), size_of::<GgmlMetalKargsMulMvId>(), size_of::<GgmlMetalKargsMulMm>(), size_of::<GgmlMetalKargsMulMmId>()), (112, 120, 88, 88));
        assert_eq!((size_of::<GgmlMetalKargsFlashAttnExtVec>(), size_of::<GgmlMetalKargsGatedDeltaNet>(), size_of::<GgmlMetalKargsSsmConv>(), size_of::<GgmlMetalKargsRope>()), (192, 296, 120, 160));
        assert_eq!((size_of::<GgmlMetalKargsGetRows>(), size_of::<GgmlMetalKargsTopkMoe>(), size_of::<GgmlMetalKargsArgsort>(), size_of::<SsmConvStateParams>()), (88, 40, 72, 136));
        assert_eq!((mul_mv_tile_params(GgmlType::Q4K).unwrap(), mul_mv_tile_params(GgmlType::Q8_0).unwrap(), mul_mv_tile_params(GgmlType::Q5K).unwrap()), ((2, 2, 0, false), (2, 4, 256, true), (1, 2, 0, false)));
        assert_eq!((ggml_metal_type_name(GgmlType::Q4K).unwrap(), ggml_metal_type_name(GgmlType::F8E4m3).unwrap()), ("q4_K", "f8_e4m3"));
        assert!(mul_mm_id_map0_supported(8) && !mul_mm_id_map0_supported(3));
        assert_eq!(mul_mm_id_extra_bytes(16, 2, 32), (4 * (1 + 3 * 17), 4 * (64 + 16)));
    }
}
