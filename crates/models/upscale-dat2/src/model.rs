//! Pure `strassen::prelude::Ops<'g>` Dual Aggregation Transformer v2 (`DAT2`) forward math,
//! declarative `CheckpointWeightStore` mounting, aligned `TilePlan` construction (`ALIGN = 32`,
//! `edge = overlap * scale`, `Accum::F64`), and pure-media resize/alpha helpers.
//!
//! Matches `spandrel`'s `DAT` (`architectures/DAT/__arch/DAT.py`) and `upscale-models`
//! (`packages@origin/release/0.28.0`) with zero duplicated tiling, arena, VMM, or session
//! plumbing:
//! - `conv_first` (3×3, pad 1) + `before_RG.1` (`LayerNorm(1e-5)`)
//! - Residual Groups (`layers.{rg_idx}` as `ops.block` regions): alternating even `DSTB`
//!   (`AdaptiveSpatialAttention`: dual orthogonal windows, cyclic shift & `-100.0` mask,
//!   `DynamicPosBias`, AIM) and odd `DCTB` (`AdaptiveChannelAttention`: L2-normalized channel
//!   attention scaled by `temperature` and swapped AIM), followed by `SGFN` and `1conv`/`3conv`
//! - `norm` + `conv_after_body` + residual skip + `PixelShuffle` / `PixelShuffleDirect` head.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use strassen::author::{
    CheckpointMount, CheckpointWeightStore, decode_f32_slice, encode_f32_slice,
};
use strassen::exec::WeightEncoding;
use strassen::prelude::*;
use strassen::{Error, Result};
use strassen_media::resize::RoundingMode;
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

pub use strassen_media::aspect::ResolutionTier as Resolution;
pub use strassen_media::image::plane_extrema_u8;

use crate::config::{Dat2Config, ResiConnection, Upsampler};

const LAYER_NORM_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f32 = 1e-5;
const L2_NORM_EPS: f32 = 1e-12;

/// Maximum tile side in input pixels (`upscale_models/model.py`).
pub const TILE: usize = 512;

/// Overlap between adjacent tiles in input pixels (`upscale_models/model.py`).
pub const OVERLAP: usize = 32;

/// Spatial tile alignment matching canonical DAT2 `split_size = (8, 32)` (`upscale_models/model.py`).
pub const ALIGN: usize = 32;

/// Minimum spatial side supported by DAT (`SizeRequirements(minimum=16)`).
pub const MIN_SIDE: usize = 16;

/// Canonical DAT RGB channel mean subtracted before `conv_first` and re-added after reconstruction.
pub const DAT_RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];

// ============================================================================
// Pure `strassen::prelude::Ops<'g>` DAT-2 Forward Graph
// ============================================================================

fn nchw_to_blc<'g>(ops: &Ops<'g>, x: Value<'g>) -> AuthorResult<Value<'g>> {
    let [b, c, h, w] = shape4(ops, x, "nchw_to_blc")?;
    let flat = ops.reshape(x, [b, c, h * w])?;
    ops.permute(flat, &[0, 2, 1])
}

fn blc_to_nchw<'g>(ops: &Ops<'g>, x: Value<'g>, h: usize, w: usize) -> AuthorResult<Value<'g>> {
    let s = ops.shape(x)?;
    if s.len() != 3 || s[1] != h * w {
        return Err(AuthorError::InvalidShape {
            op: "blc_to_nchw".to_owned(),
            detail: format!("expected [B, {}*{}, C], got {s:?}", h, w),
        });
    }
    let [b, _, c] = [s[0], s[1], s[2]];
    let tr = ops.permute(x, &[0, 2, 1])?;
    ops.reshape(tr, [b, c, h, w])
}

fn shape4<'g>(ops: &Ops<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 4]> {
    let s = ops.shape(x)?;
    if s.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected 4D tensor, got {s:?}"),
        });
    }
    Ok([s[0], s[1], s[2], s[3]])
}

fn dynamic_pos_bias_forward<'g>(
    pos: &Ops<'g>,
    rpe_biases: Value<'g>,
    pos_dim: usize,
    num_heads: usize,
) -> AuthorResult<Value<'g>> {
    let h = pos.linear_bias("pos_proj", rpe_biases, pos_dim)?;
    let h = pos.relu(pos.layer_norm("pos1.0", h, LAYER_NORM_EPS, true)?)?;
    let h = pos.linear_bias("pos1.2", h, pos_dim)?;
    let h = pos.relu(pos.layer_norm("pos2.0", h, LAYER_NORM_EPS, true)?)?;
    let h = pos.linear_bias("pos2.2", h, pos_dim)?;
    let h = pos.relu(pos.layer_norm("pos3.0", h, LAYER_NORM_EPS, true)?)?;
    pos.linear_bias("pos3.2", h, num_heads)
}

#[allow(clippy::too_many_arguments)]
fn spatial_branch_forward<'g>(
    branch: &Ops<'g>,
    qkv_blc: Value<'g>,
    batch: usize,
    h: usize,
    w: usize,
    ph: usize,
    pw: usize,
    h_sp: usize,
    w_sp: usize,
    shift_h: usize,
    shift_w: usize,
    dim: usize,
    num_heads: usize,
) -> AuthorResult<Value<'g>> {
    let pos_dim = (dim / 4) / 4;
    let head_dim = dim / num_heads;
    let num_rpe = (2 * h_sp - 1) * (2 * w_sp - 1);
    let scale = (head_dim as f32).powf(-0.5);

    let rpe = branch.weight_tensor("rpe_biases", &[num_rpe, 2], DType::F32)?;
    let pos_t = dynamic_pos_bias_forward(&branch.sub("pos"), rpe, pos_dim, num_heads)?;
    let qkv_win =
        branch.window_partition_shift(qkv_blc, h, w, ph, pw, h_sp, w_sp, shift_h, shift_w)?;
    let attn_win = branch.window_attention(
        qkv_win,
        Some(pos_t),
        num_heads,
        h_sp,
        w_sp,
        ph,
        pw,
        shift_h,
        shift_w,
        scale,
    )?;
    branch.window_unpartition_unshift(attn_win, batch, h, w, ph, pw, h_sp, w_sp, shift_h, shift_w)
}

fn aim_dwconv<'g>(
    attn: &Ops<'g>,
    v_nchw: Value<'g>,
    dim: usize,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let h = attn.conv2d_grouped(
        "dwconv.0",
        v_nchw,
        dim,
        [3, 3],
        [1, 1],
        [1, 1],
        dim,
        BiasMode::Required,
    )?;
    let h = attn.batch_norm_2d("dwconv.1", h, BATCH_NORM_EPS, abs_var)?;
    attn.gelu_erf(h)
}

fn aim_channel_interaction<'g>(
    attn: &Ops<'g>,
    x_nchw: Value<'g>,
    dim: usize,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let mid = dim / 8;
    let h = attn.adaptive_avg_pool2d_1x1(x_nchw)?;
    let h = attn.conv2d("channel_interaction.1", h, mid, [1, 1], [1, 1], [0, 0])?;
    let h = attn.batch_norm_2d("channel_interaction.2", h, BATCH_NORM_EPS, abs_var)?;
    let h = attn.gelu_erf(h)?;
    attn.conv2d("channel_interaction.4", h, dim, [1, 1], [1, 1], [0, 0])
}

fn aim_spatial_interaction<'g>(
    attn: &Ops<'g>,
    x_nchw: Value<'g>,
    dim: usize,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let mid = dim / 16;
    let h = attn.conv2d("spatial_interaction.0", x_nchw, mid, [1, 1], [1, 1], [0, 0])?;
    let h = attn.batch_norm_2d("spatial_interaction.1", h, BATCH_NORM_EPS, abs_var)?;
    let h = attn.gelu_erf(h)?;
    attn.conv2d("spatial_interaction.3", h, 1, [1, 1], [1, 1], [0, 0])
}

fn linear_qkv<'g>(
    attn: &Ops<'g>,
    x: Value<'g>,
    out_features: usize,
    qkv_bias: bool,
) -> AuthorResult<Value<'g>> {
    if qkv_bias {
        attn.linear_bias("qkv", x, out_features)
    } else {
        attn.linear("qkv", x, out_features)
    }
}

#[allow(clippy::too_many_arguments)]
fn adaptive_spatial_attention_forward<'g>(
    attn: &Ops<'g>,
    x: Value<'g>,
    cfg: &Dat2Config,
    rg_idx: usize,
    b_idx: usize,
    batch: usize,
    h: usize,
    w: usize,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let l = h * w;
    let c = cfg.embed_dim;
    let half_c = c / 2;
    let heads_half = cfg.num_heads[rg_idx] / 2;
    let (h_sp, w_sp) = cfg.split_size;
    let max_sp = h_sp.max(w_sp);
    let ph = h + (max_sp - h % max_sp) % max_sp;
    let pw = w + (max_sp - w % max_sp) % max_sp;
    let (sh0, sw0, sh1, sw1) = if Dat2Config::is_shifted_dstb(rg_idx, b_idx) {
        let (sh, sw) = cfg.shift_size();
        (sh, sw, sw, sh)
    } else {
        (0, 0, 0, 0)
    };

    let qkv = linear_qkv(attn, x, c * 3, cfg.qkv_bias)?;
    let qkv_4d = attn.reshape(qkv, [batch, l, 3, c])?;
    let v_blc = attn.reshape(attn.slice(qkv_4d, 2, 2, 1)?, [batch, l, c])?;
    let v_nchw = blc_to_nchw(attn, v_blc, h, w)?;

    let qkv_5d = attn.reshape(qkv, [batch, l, 3, 2, half_c])?;
    let qkv0 = attn.reshape(attn.slice(qkv_5d, 3, 0, 1)?, [batch, l, 3 * half_c])?;
    let qkv1 = attn.reshape(attn.slice(qkv_5d, 3, 1, 1)?, [batch, l, 3 * half_c])?;

    let out0 = spatial_branch_forward(
        &attn.sub("attns.0"),
        qkv0,
        batch,
        h,
        w,
        ph,
        pw,
        h_sp,
        w_sp,
        sh0,
        sw0,
        half_c,
        heads_half,
    )?;
    let out1 = spatial_branch_forward(
        &attn.sub("attns.1"),
        qkv1,
        batch,
        h,
        w,
        ph,
        pw,
        w_sp,
        h_sp,
        sh1,
        sw1,
        half_c,
        heads_half,
    )?;
    let attened_blc = attn.concat(&[out0, out1], 2)?;

    // DSTB AIM order: C-Map from conv_x, S-Map from attened_x.
    let conv_x = aim_dwconv(attn, v_nchw, c, abs_var)?;
    let c_map = aim_channel_interaction(attn, conv_x, c, abs_var)?;
    let s_map = aim_spatial_interaction(attn, blc_to_nchw(attn, attened_blc, h, w)?, c, abs_var)?;
    let merged = attn.aim_gate_fuse(attened_blc, conv_x, c_map, s_map, false)?;
    attn.linear_bias("proj", merged, c)
}

#[allow(clippy::too_many_arguments)]
fn adaptive_channel_attention_forward<'g>(
    attn: &Ops<'g>,
    x: Value<'g>,
    cfg: &Dat2Config,
    rg_idx: usize,
    batch: usize,
    h: usize,
    w: usize,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let n = h * w;
    let c = cfg.embed_dim;
    let nh = cfg.num_heads[rg_idx];
    let hd = c / nh;

    let qkv = linear_qkv(attn, x, c * 3, cfg.qkv_bias)?;
    let qkv_4d = attn.reshape(qkv, [batch, n, 3, c])?;

    let q_bc = attn.permute(attn.reshape(attn.slice(qkv_4d, 2, 0, 1)?, [batch, n, c])?, &[0, 2, 1])?;
    let k_bc = attn.permute(attn.reshape(attn.slice(qkv_4d, 2, 1, 1)?, [batch, n, c])?, &[0, 2, 1])?;
    let v_bc = attn.permute(attn.reshape(attn.slice(qkv_4d, 2, 2, 1)?, [batch, n, c])?, &[0, 2, 1])?;
    let v_nchw = attn.reshape(v_bc, [batch, c, h, w])?;

    let q_bnh = attn.reshape(q_bc, [batch, nh, hd, n])?;
    let k_bnh = attn.reshape(k_bc, [batch, nh, hd, n])?;
    let q_norm = attn.l2_normalize_rows(q_bnh, L2_NORM_EPS)?;
    let k_norm = attn.l2_normalize_rows(k_bnh, L2_NORM_EPS)?;

    let scores = attn.bmm_nt(q_norm, k_norm)?;
    let scores = attn.scale_softmax_rows(scores, Some("temperature"))?;

    let v_b_nh_n_hd = attn.permute(attn.reshape(v_bc, [batch, nh, hd, n])?, &[0, 1, 3, 2])?;
    let att = attn.bmm_nt(v_b_nh_n_hd, scores)?;
    let attened_blc = attn.reshape(attn.permute(att, &[0, 2, 1, 3])?, [batch, n, c])?;

    // DCTB SWAPPED AIM order: C-Map from attened_x, S-Map from conv_x.
    let conv_x = aim_dwconv(attn, v_nchw, c, abs_var)?;
    let c_map = aim_channel_interaction(attn, blc_to_nchw(attn, attened_blc, h, w)?, c, abs_var)?;
    let s_map = aim_spatial_interaction(attn, conv_x, c, abs_var)?;
    let merged = attn.aim_gate_fuse(attened_blc, conv_x, c_map, s_map, true)?;
    attn.linear_bias("proj", merged, c)
}

fn sgfn_forward<'g>(
    ffn: &Ops<'g>,
    x: Value<'g>,
    dim: usize,
    hidden_dim: usize,
    h: usize,
    w: usize,
) -> AuthorResult<Value<'g>> {
    let half = hidden_dim / 2;
    let h_fc = ffn.gelu_erf(ffn.linear_bias("fc1", x, hidden_dim)?)?;
    let x1 = ffn.slice(h_fc, 2, 0, half)?;
    let x2 = ffn.slice(h_fc, 2, half, half)?;
    let sg = ffn.sub("sg");
    let x2 = sg.layer_norm("norm", x2, LAYER_NORM_EPS, true)?;
    let x2_nchw = blc_to_nchw(&sg, x2, h, w)?;
    let x2_conv = sg.conv2d_grouped(
        "conv",
        x2_nchw,
        half,
        [3, 3],
        [1, 1],
        [1, 1],
        half,
        BiasMode::Required,
    )?;
    let gated = ffn.mul(x1, nchw_to_blc(&sg, x2_conv)?)?;
    ffn.linear_bias("fc2", gated, dim)
}

fn resi_conv_forward<'g>(
    ops: &Ops<'g>,
    name: &str,
    x_nchw: Value<'g>,
    dim: usize,
    kind: ResiConnection,
) -> AuthorResult<Value<'g>> {
    match kind {
        ResiConnection::OneConv => ops.conv2d(name, x_nchw, dim, [3, 3], [1, 1], [1, 1]),
        ResiConnection::ThreeConv => {
            let sub = ops.sub(name);
            let mid = dim / 4;
            let h = sub.leaky_relu(sub.conv2d("0", x_nchw, mid, [3, 3], [1, 1], [1, 1])?, 0.2)?;
            let h = sub.leaky_relu(sub.conv2d("2", h, mid, [1, 1], [1, 1], [0, 0])?, 0.2)?;
            sub.conv2d("4", h, dim, [3, 3], [1, 1], [1, 1])
        }
    }
}

fn upsample_head_forward<'g>(
    ops: &Ops<'g>,
    x_nchw: Value<'g>,
    cfg: &Dat2Config,
) -> AuthorResult<Value<'g>> {
    match cfg.upsampler {
        Upsampler::PixelShuffle => {
            let nf = cfg.num_feat;
            let mut h = ops.leaky_relu(
                ops.conv2d("conv_before_upsample.0", x_nchw, nf, [3, 3], [1, 1], [1, 1])?,
                0.01,
            )?;
            let up = ops.sub("upsample");
            if cfg.scale.is_power_of_two() {
                let num_stages = cfg.scale.trailing_zeros() as usize;
                for k in 0..num_stages {
                    h = up.conv2d(&format!("{}", k * 2), h, 4 * nf, [3, 3], [1, 1], [1, 1])?;
                    h = up.pixel_shuffle_2d(h, 2)?;
                }
            } else if cfg.scale == 3 {
                h = up.conv2d("0", h, 9 * nf, [3, 3], [1, 1], [1, 1])?;
                h = up.pixel_shuffle_2d(h, 3)?;
            } else {
                return Err(AuthorError::InvalidOp {
                    op: "upsample_head".to_owned(),
                    detail: format!("DAT2 PixelShuffle unsupported scale {}", cfg.scale),
                });
            }
            ops.conv2d("conv_last", h, cfg.in_chans, [3, 3], [1, 1], [1, 1])
        }
        Upsampler::PixelShuffleDirect => {
            let out_c = cfg.scale * cfg.scale * cfg.in_chans;
            let h = ops.conv2d("upsample.0", x_nchw, out_c, [3, 3], [1, 1], [1, 1])?;
            ops.pixel_shuffle_2d(h, cfg.scale)
        }
    }
}

/// Complete strict-FP32 DAT2 forward graph recorded into `strassen::prelude::Ops<'g>`.
///
/// Expects mean-subtracted / `img_range`-scaled `[B, in_chans, H, W]` NCHW `DType::F32` input
/// and returns `[B, in_chans, H * scale, W * scale]` NCHW `DType::F32`.
pub fn dat2_forward<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    cfg: &Dat2Config,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let [batch, c_in, h, w] = shape4(ops, x, "dat2_forward")?;
    if c_in != cfg.in_chans {
        return Err(AuthorError::InvalidShape {
            op: "dat2_forward".to_owned(),
            detail: format!("input channels {c_in} != configured {}", cfg.in_chans),
        });
    }
    let dim = cfg.embed_dim;
    let hidden_dim = cfg.ffn_hidden_dim();

    // 1. Shallow feature extraction
    let feat = ops.conv2d("conv_first", x, dim, [3, 3], [1, 1], [1, 1])?;

    // 2. Deep feature extraction (each ResidualGroup is a planner block region!)
    let mut body = ops.layer_norm("before_RG.1", nchw_to_blc(ops, feat)?, LAYER_NORM_EPS, true)?;
    for rg_idx in 0..cfg.num_layers() {
        let rg_in = body;
        body = ops.block(rg_idx, "layers", |rg| {
            let mut cur = rg_in;
            for b_idx in 0..cfg.depth[rg_idx] {
                let blk = rg.sub(format!("blocks.{b_idx}"));
                let norm1 = blk.layer_norm("norm1", cur, LAYER_NORM_EPS, true)?;
                let attn_out = if b_idx.is_multiple_of(2) {
                    adaptive_spatial_attention_forward(
                        &blk.sub("attn"),
                        norm1,
                        cfg,
                        rg_idx,
                        b_idx,
                        batch,
                        h,
                        w,
                        abs_var,
                    )?
                } else {
                    adaptive_channel_attention_forward(
                        &blk.sub("attn"),
                        norm1,
                        cfg,
                        rg_idx,
                        batch,
                        h,
                        w,
                        abs_var,
                    )?
                };
                let h_mid = blk.add(cur, attn_out)?;
                let norm2 = blk.layer_norm("norm2", h_mid, LAYER_NORM_EPS, true)?;
                let ffn_out = sgfn_forward(&blk.sub("ffn"), norm2, dim, hidden_dim, h, w)?;
                cur = blk.add(h_mid, ffn_out)?;
            }
            let conv_out = resi_conv_forward(
                rg,
                "conv",
                blc_to_nchw(rg, cur, h, w)?,
                dim,
                cfg.resi_connection,
            )?;
            rg.add(rg_in, nchw_to_blc(rg, conv_out)?)
        })?;
    }

    body = ops.layer_norm("norm", body, LAYER_NORM_EPS, true)?;
    let after = resi_conv_forward(
        ops,
        "conv_after_body",
        blc_to_nchw(ops, body, h, w)?,
        dim,
        cfg.resi_connection,
    )?;
    let deep = ops.add(feat, after)?;

    // 3. Reconstruction head
    upsample_head_forward(ops, deep, cfg)
}

// ============================================================================
// Declarative `CheckpointWeightStore` Mounting, Tiling Plan & Normalization
// ============================================================================

/// Build canonical DAT `rpe_biases` mother-set `[(2*h_sp - 1) * (2*w_sp - 1), 2]`.
pub fn build_rpe_biases(h_sp: usize, w_sp: usize) -> Vec<f32> {
    let nh = 2 * h_sp - 1;
    let nw = 2 * w_sp - 1;
    let mut out = Vec::with_capacity(nh * nw * 2);
    for dh in (1 - (h_sp as isize))..(h_sp as isize) {
        for dw in (1 - (w_sp as isize))..(w_sp as isize) {
            out.push(dh as f32);
            out.push(dw as f32);
        }
    }
    out
}

fn map_author_err(err: AuthorError) -> Error {
    match err {
        AuthorError::Cancelled => Error::Cancelled,
        AuthorError::Strassen(e) => e,
        other => Error::Runtime(other.to_string()),
    }
}

fn decode_checkpoint_f32(raw: &[u8], src_dt: &CozyDtype, full_key: &str) -> Result<Vec<f32>> {
    match src_dt {
        CozyDtype::F32 => decode_f32_slice(raw, DType::F32).map_err(map_author_err),
        CozyDtype::BF16 => decode_f32_slice(raw, DType::Bf16).map_err(map_author_err),
        CozyDtype::F16 => decode_f32_slice(raw, DType::Fp16).map_err(map_author_err),
        other => Err(Error::Config(format!(
            "unsupported DAT2 weight dtype {other:?} for {full_key}"
        ))),
    }
}

fn is_eval_unused_dat2_key(key: &str) -> bool {
    key.ends_with(".relative_position_index")
        || key.ends_with(".num_batches_tracked")
        || key.contains(".attn_mask_")
}

/// Mount a TensorFS `cozytensors/1` DAT2 checkpoint component onto `store` under `slot` with
/// **0 B GPU VRAM at mount**:
/// - Strips `key_prefix` (e.g. `"model."`) and filters eval-unused buffers.
/// - Strictly verifies `layers.0.blocks.0.attn.attns.0.rpe_biases[-1] + 1 == split_size`,
///   rejecting transposed spatial attention windows loudly.
/// - Zero-copy lazy mount for FP32 checkpoints; converts F16/BF16 weights to strict FP32 once
///   into `store` overrides so upstream FP32/FP16/BF16 checkpoints all execute cleanly.
pub fn mount_dat2_checkpoint(
    store: &CheckpointWeightStore,
    slot: &str,
    checkpoint: Arc<Checkpoint>,
    component: &str,
    key_prefix: &str,
    cfg: &Dat2Config,
) -> Result<()> {
    cfg.validate()?;
    let specs = cfg.weight_specs()?;
    let comp = checkpoint.header().component(component).ok_or_else(|| {
        Error::Weights(format!(
            "upscale-dat2 checkpoint missing component {component:?}"
        ))
    })?;

    let mut src_tensors: BTreeMap<&str, (&str, &CozyDtype)> = BTreeMap::new();
    for t in &comp.tensors {
        let bare = if !key_prefix.is_empty() {
            t.key.strip_prefix(key_prefix).unwrap_or(t.key.as_str())
        } else {
            t.key.as_str()
        };
        src_tensors.insert(bare, (t.key.as_str(), &t.dtype));
    }

    // Strict `rpe_biases` last-element verification rejecting transposed windows loudly.
    let rpe_bare = "layers.0.blocks.0.attn.attns.0.rpe_biases";
    let &(rpe_full, rpe_dt) = src_tensors.get(rpe_bare).ok_or_else(|| {
        Error::Weights(format!(
            "upscale-dat2 checkpoint component {component:?} missing required {rpe_bare:?}"
        ))
    })?;
    let rpe_raw = checkpoint.read(component, rpe_full).map_err(|e| {
        Error::Weights(format!("read upscale-dat2 {component}:{rpe_full}: {e}"))
    })?;
    let rpe_vals = decode_checkpoint_f32(&rpe_raw, rpe_dt, rpe_full)?;
    if rpe_vals.len() < 2 {
        return Err(Error::Config(
            "DAT2 rpe_biases buffer has fewer than 2 elements".into(),
        ));
    }
    let rpe_last = [rpe_vals[rpe_vals.len() - 2], rpe_vals[rpe_vals.len() - 1]];
    cfg.verify_rpe_biases_last(rpe_last)?;

    let mut mount = CheckpointMount::new(slot, Arc::clone(&checkpoint), component)
        .with_key_filter(|k| !is_eval_unused_dat2_key(k));
    if !key_prefix.is_empty() {
        let owned_prefix = key_prefix.to_owned();
        mount = mount.with_key_map(move |k| k.strip_prefix(&owned_prefix).map(str::to_owned));
    }
    store.mount(mount).map_err(map_author_err)?;

    for (key, shape, dst_dt) in specs {
        if dst_dt != DType::F32 {
            continue;
        }
        let &(full_key, src_dt) = src_tensors.get(key.as_str()).ok_or_else(|| {
            Error::Weights(format!(
                "upscale-dat2 checkpoint component {component:?} missing required weight {key:?}"
            ))
        })?;
        if matches!(src_dt, CozyDtype::F32) {
            continue;
        }
        let raw = checkpoint.read(component, full_key).map_err(|e| {
            Error::Weights(format!("read upscale-dat2 weight {component}:{full_key}: {e}"))
        })?;
        let vals = decode_checkpoint_f32(&raw, src_dt, full_key)?;
        let converted = encode_f32_slice(&vals, DType::F32).map_err(map_author_err)?;
        store
            .insert_bytes(slot, key, shape, WeightEncoding::F32, converted)
            .map_err(map_author_err)?;
    }

    Ok(())
}

/// Populate deterministic synthetic FP32 DAT2 weights into `store` under `slot` for offline CPU
/// tests and opt-in CUDA parity controls.
pub fn populate_synthetic_dat2_weights(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &Dat2Config,
    seed: u64,
) -> Result<()> {
    let specs = cfg.weight_specs()?;
    for (idx, (key, shape, dtype)) in specs.into_iter().enumerate() {
        if dtype != DType::F32 {
            continue;
        }
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = if key.ends_with(".rpe_biases") {
            let (h_sp, w_sp) = if key.contains(".attns.0.") {
                cfg.split_size
            } else {
                (cfg.split_size.1, cfg.split_size.0)
            };
            build_rpe_biases(h_sp, w_sp)
        } else if key.ends_with(".running_var") || key.ends_with(".temperature") {
            vec![1.0_f32; numel]
        } else {
            let s = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(idx as u64);
            (0..numel)
                .map(|i| {
                    let h = s.wrapping_add((i as u64).wrapping_mul(1442695040888963407));
                    let bucket = ((h >> 16) % 97) as f32 - 48.0;
                    bucket * 0.005
                })
                .collect()
        };
        store
            .insert_f32(slot, &key, shape, &vals)
            .map_err(map_author_err)?;
    }
    Ok(())
}

/// Build DAT2's declarative [`TilePlan`] over a padded `[H, W]` image using `plan_tile_axis`
/// aligned to [`ALIGN`] (`32`), explicit overlap open-ramp width `edge = overlap * scale`, and
/// strict [`Accum::F64`] accumulation.
pub fn dat2_tile_plan(
    padded_h: usize,
    padded_w: usize,
    tile: usize,
    overlap: usize,
    scale: usize,
) -> AuthorResult<TilePlan> {
    TilePlan::grid_2d_aligned(
        "dat2_upscale",
        padded_h,
        padded_w,
        tile,
        overlap,
        ALIGN,
        scale,
        Window::Ramp,
        Accum::F64,
    )
}

/// Subtract DAT channel mean and scale by `cfg.img_range` on an NCHW `[C, H, W]` `f32` buffer.
pub fn normalize_nchw_f32(raw: &[f32], h: usize, w: usize, cfg: &Dat2Config) -> Vec<f32> {
    let c = cfg.in_chans;
    let hw = h * w;
    let img_range = cfg.img_range;
    let mut out = raw.to_vec();
    for ci in 0..c {
        let m_c = if c == 3 { DAT_RGB_MEAN[ci] } else { 0.0 };
        for v in &mut out[ci * hw..(ci + 1) * hw] {
            *v = (*v - m_c) * img_range;
        }
    }
    out
}

/// Invert DAT channel mean / `img_range` normalization in place on an NCHW `[C, OH, OW]` buffer.
pub fn denormalize_nchw_f32(raw: &mut [f32], oh: usize, ow: usize, cfg: &Dat2Config) {
    let c = cfg.in_chans;
    let ohw = oh * ow;
    let inv_range = 1.0 / cfg.img_range;
    for ci in 0..c {
        let m_c = if c == 3 { DAT_RGB_MEAN[ci] } else { 0.0 };
        for v in &mut raw[ci * ohw..(ci + 1) * ohw] {
            *v = *v * inv_range + m_c;
        }
    }
}

/// Crop an NCHW `[C, full_h, full_w]` buffer to `[C, crop_h, crop_w]` anchored at `(0, 0)`.
pub fn crop_nchw_f32(
    src: &[f32],
    channels: usize,
    full_h: usize,
    full_w: usize,
    crop_h: usize,
    crop_w: usize,
) -> Vec<f32> {
    if crop_h == full_h && crop_w == full_w {
        return src.to_vec();
    }
    let mut cropped = vec![0.0_f32; channels * crop_h * crop_w];
    for ci in 0..channels {
        let src_plane = &src[ci * full_h * full_w..(ci + 1) * full_h * full_w];
        let dst_plane = &mut cropped[ci * crop_h * crop_w..(ci + 1) * crop_h * crop_w];
        for r in 0..crop_h {
            dst_plane[r * crop_w..(r + 1) * crop_w]
                .copy_from_slice(&src_plane[r * full_w..r * full_w + crop_w]);
        }
    }
    cropped
}

// ============================================================================
// Pure-Media Helpers (Delegated to `strassen_media`, zero manual tiling!)
// ============================================================================

#[inline]
fn media_err(err: strassen_media::MediaError) -> Error {
    Error::Config(err.to_string())
}

/// Output `(width, height)` preserving aspect ratio with short side at `resolution`'s edge,
/// capped to the pixel area of that resolution's 16:9 canvas.
pub fn picture_size(width: usize, height: usize, resolution: Resolution) -> Result<(usize, usize)> {
    strassen_media::aspect::picture_size(width, height, resolution).map_err(media_err)
}

/// Number of network passes required before final Lanczos-3 resize (`upscale_models.passes`).
pub fn passes(
    width: usize,
    height: usize,
    target: (usize, usize),
    net_scale: usize,
) -> Result<usize> {
    if width == 0 || height == 0 || target.0 == 0 || target.1 == 0 {
        return Err(Error::Config(format!(
            "passes requires positive source ({width}x{height}) and target ({}x{}) dimensions",
            target.0, target.1
        )));
    }
    if net_scale == 0 {
        return Err(Error::Config("passes requires net_scale >= 1".into()));
    }
    if width >= target.0 && height >= target.1 {
        return Ok(0);
    }
    if net_scale == 1 {
        return Ok(1);
    }
    let target_short = target.0.min(target.1);
    let mut count = 1usize;
    let mut short = width.min(height).saturating_mul(net_scale);
    while short <= target_short / 2 {
        count += 1;
        short = short.saturating_mul(net_scale);
    }
    Ok(count)
}

/// Replicate-pad an NCHW `[1, C, H, W]` buffer on bottom/right whenever `H < 16 || W < 16`.
pub fn replicate_pad_min16(
    nchw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    strassen_media::resize::replicate_pad_nchw_f32(nchw, channels, height, width, MIN_SIDE)
        .map_err(media_err)
}

/// Convert packed RGB8 `[H, W, 3]` pixels into NCHW `[1, 3, H, W]` `f32` normalized to `[0, 1]`.
pub fn rgb8_to_nchw_f32(rgb: &[u8], width: usize, height: usize) -> Result<Vec<f32>> {
    strassen_media::image::rgb8_to_nchw_f32(rgb, width, height).map_err(media_err)
}

/// Convert NCHW `[1, 3, H, W]` `f32` in `[0, 1]` back into packed RGB8 (`clamp(0,1)*255 -> round`).
pub fn nchw_f32_to_rgb8(nchw: &[f32], width: usize, height: usize) -> Result<Vec<u8>> {
    strassen_media::image::nchw_f32_to_rgb8(nchw, width, height).map_err(media_err)
}

/// Separable Lanczos-3 resize (`a = 3`, PIL `Image.Resampling.LANCZOS`) for a single `u8` plane.
pub fn resize_lanczos3_plane_u8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>> {
    strassen_media::resize::resize_lanczos3_plane_u8(
        src,
        src_w,
        src_h,
        dst_w,
        dst_h,
        RoundingMode::TiesToEven,
    )
    .map_err(media_err)
}

/// Separable Lanczos-3 resize (`a = 3`, PIL `Image.Resampling.LANCZOS`) for packed RGB8.
pub fn resize_lanczos3_rgb8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>> {
    strassen_media::resize::resize_lanczos3_rgb8(
        src,
        src_w,
        src_h,
        dst_w,
        dst_h,
        RoundingMode::TiesToEven,
    )
    .map_err(media_err)
}

/// Packed RGB8 image buffer (delegated to [`strassen_media::RgbImage`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage(pub strassen_media::RgbImage);

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        strassen_media::RgbImage::new(width, height, data)
            .map(Self)
            .map_err(media_err)
    }
}

impl Deref for RgbImage {
    type Target = strassen_media::RgbImage;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for RgbImage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Packed RGBA8 image buffer (delegated to [`strassen_media::RgbaImage`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage(pub strassen_media::RgbaImage);

impl RgbaImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        strassen_media::RgbaImage::new(width, height, data)
            .map(Self)
            .map_err(media_err)
    }

    pub fn split_rgb_alpha(&self) -> (RgbImage, Vec<u8>) {
        let (rgb, alpha) = self.0.split_rgb_alpha();
        (RgbImage(rgb), alpha)
    }
}

impl Deref for RgbaImage {
    type Target = strassen_media::RgbaImage;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for RgbaImage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Result of [`upscale_rgba_with_fn`] / end-to-end DAT2 upscaling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpscaleOutput {
    pub width: usize,
    pub height: usize,
    pub passes: usize,
    pub rgb: Vec<u8>,
    pub alpha: Option<Vec<u8>>,
}

impl UpscaleOutput {
    /// Merge RGB (and optional alpha, defaulting to opaque `255`) into packed RGBA8 bytes.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let pixels = self.width * self.height;
        let mut out = Vec::with_capacity(pixels * 4);
        match &self.alpha {
            Some(a) => {
                for (i, px) in self.rgb.as_chunks::<3>().0.iter().enumerate() {
                    out.extend_from_slice(px);
                    out.push(a[i]);
                }
            }
            None => {
                for px in self.rgb.as_chunks::<3>().0 {
                    out.extend_from_slice(px);
                    out.push(255);
                }
            }
        }
        out
    }
}

/// Multi-pass upscale + Lanczos-3 final resize + alpha pass-through (`upscale_models/__init__.py`).
pub fn upscale_rgba_with_fn(
    input: &RgbaImage,
    resolution: Resolution,
    net_scale: usize,
    mut run_rgb_pass: impl FnMut(&RgbImage) -> Result<RgbImage>,
) -> Result<UpscaleOutput> {
    let (target_w, target_h) = picture_size(input.width, input.height, resolution)?;
    let num_passes = passes(input.width, input.height, (target_w, target_h), net_scale)?;
    let (mut made, alpha) = input.split_rgb_alpha();
    if num_passes == 0 {
        let passthrough_alpha = match plane_extrema_u8(&alpha) {
            Some((255, 255)) | None => None,
            Some(_) => Some(alpha),
        };
        return Ok(UpscaleOutput {
            width: input.width,
            height: input.height,
            passes: 0,
            rgb: made.0.data,
            alpha: passthrough_alpha,
        });
    }
    for _ in 0..num_passes {
        made = run_rgb_pass(&made)?;
    }
    let resized_rgb = resize_lanczos3_rgb8(&made.data, made.width, made.height, target_w, target_h)?;
    let resized_alpha = match plane_extrema_u8(&alpha) {
        Some((255, 255)) | None => None,
        Some(_) => Some(resize_lanczos3_plane_u8(
            &alpha,
            input.width,
            input.height,
            target_w,
            target_h,
        )?),
    };
    Ok(UpscaleOutput {
        width: target_w,
        height: target_h,
        passes: num_passes,
        rgb: resized_rgb,
        alpha: resized_alpha,
    })
}
