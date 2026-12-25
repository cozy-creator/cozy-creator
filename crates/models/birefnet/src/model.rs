//! Pure `strassen::prelude::Ops<'g>` BiRefNet architecture (`Swin-L` + `ASPPDeformable` DCNv2 +
//! `BiRefNetDecoder`), declarative `CheckpointWeightStore` mounting, and `remove_background`
//! preprocessing / alpha-matte / compositing helpers.
//!
//! Matches upstream `ZhengPeng7/BiRefNet` (`zhengpeng7/birefnet@0.1.0`) with zero duplicated
//! runtime, VMM, graph-key, or backend-conditional plumbing.

#![forbid(unsafe_code)]

use std::sync::Arc;

use strassen::author::CheckpointWeightStore;
use strassen::prelude::*;
use strassen::{Error, Result};
use tensorfs::store::Checkpoint;

use crate::config::{BiRefNetConfig, DecoderAttention, MulScaleInput, SqueezeBlock};

const LAYER_NORM_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f32 = 1e-5;

// ============================================================================
// Pure `strassen::prelude::Ops<'g>` Swin-L + ASPPDeformable + BiRefNetDecoder
// ============================================================================

fn shape4<'g>(ops: &Ops<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 4]> {
    let s = ops.shape(x)?;
    if s.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected 4D NCHW tensor, got {s:?}"),
        });
    }
    Ok([s[0], s[1], s[2], s[3]])
}

fn conv2d_req<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    out_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> AuthorResult<Value<'g>> {
    ops.conv2d_grouped(name, x, out_c, [k, k], [stride, stride], [pad, pad], 1, BiasMode::Required)
}

fn conv2d_nobias<'g>(
    ops: &Ops<'g>,
    name: &str,
    x: Value<'g>,
    out_c: usize,
    k: usize,
) -> AuthorResult<Value<'g>> {
    ops.conv2d_grouped(name, x, out_c, [k, k], [1, 1], [0, 0], 1, BiasMode::None)
}

/// Space-to-depth grid patch split matching `einops.rearrange`:
/// `b c (hg h) (wg w) -> b (c hg wg) h w`, where `hg = H / ref_h`, `wg = W / ref_w`.
pub fn image2patches_split<'g>(
    ops: &Ops<'g>,
    image: Value<'g>,
    ref_h: usize,
    ref_w: usize,
) -> AuthorResult<Value<'g>> {
    let [b, c, h, w] = shape4(ops, image, "image2patches_split")?;
    if ref_h == 0 || ref_w == 0 || !h.is_multiple_of(ref_h) || !w.is_multiple_of(ref_w) {
        return Err(AuthorError::InvalidShape {
            op: "image2patches_split".to_owned(),
            detail: format!(
                "image spatial ({h},{w}) must be positive multiples of ref ({ref_h},{ref_w})"
            ),
        });
    }
    let (grid_h, grid_w) = (h / ref_h, w / ref_w);
    if grid_h == 1 && grid_w == 1 {
        return Ok(image);
    }
    let c_out = c
        .checked_mul(grid_h)
        .and_then(|v| v.checked_mul(grid_w))
        .ok_or_else(|| AuthorError::InvalidShape {
            op: "image2patches_split".to_owned(),
            detail: "channel overflow".to_owned(),
        })?;
    let r6 = ops.reshape(image, [b, c, grid_h, ref_h, grid_w, ref_w])?;
    let p6 = ops.permute(r6, &[0, 1, 2, 4, 3, 5])?;
    ops.reshape(p6, [b, c_out, ref_h, ref_w])
}

fn patch_embed_forward<'g>(
    pe: &Ops<'g>,
    x: Value<'g>,
    cfg: &BiRefNetConfig,
) -> AuthorResult<(Value<'g>, usize, usize)> {
    let [b, _, h, w] = shape4(pe, x, "PatchEmbed")?;
    let ps = cfg.patch_size;
    let (pad_b, pad_r) = ((ps - h % ps) % ps, (ps - w % ps) % ps);
    let x_pad = pe.pad_2d(x, pad_b, pad_r)?;
    let (wh, ww) = ((h + pad_b) / ps, (w + pad_r) / ps);
    let proj = conv2d_req(pe, "proj", x_pad, cfg.embed_dim, ps, ps, 0)?;
    let mut tok = pe.permute(pe.reshape(proj, [b, cfg.embed_dim, wh * ww])?, &[0, 2, 1])?;
    if cfg.patch_norm {
        tok = pe.layer_norm("norm", tok, LAYER_NORM_EPS, true)?;
    }
    Ok((tok, wh, ww))
}

#[allow(clippy::too_many_arguments)]
fn swin_block_forward<'g>(
    blk: &Ops<'g>,
    x: Value<'g>,
    batch: usize,
    h: usize,
    w: usize,
    dim: usize,
    num_heads: usize,
    window_size: usize,
    shift_size: usize,
    mlp_hidden: usize,
    qkv_bias: bool,
) -> AuthorResult<Value<'g>> {
    let m = window_size;
    let (hp, wp) = (h + (m - h % m) % m, w + (m - w % m) % m);
    let scale = ((dim / num_heads) as f32).powf(-0.5);
    let table_rows = (2 * m - 1) * (2 * m - 1);

    let norm1 = blk.layer_norm("norm1", x, LAYER_NORM_EPS, true)?;
    let w_in = blk.window_partition_shift(norm1, h, w, hp, wp, m, m, shift_size, shift_size)?;

    let attn = blk.sub("attn");
    let qkv = if qkv_bias {
        attn.linear_bias("qkv", w_in, 3 * dim)?
    } else {
        attn.linear("qkv", w_in, 3 * dim)?
    };
    let rpb = attn.weight_tensor("relative_position_bias_table", &[table_rows, num_heads], DType::F32)?;
    let attn_win =
        attn.window_attention(qkv, Some(rpb), num_heads, m, m, hp, wp, shift_size, shift_size, scale)?;
    let attn_proj = attn.linear_bias("proj", attn_win, dim)?;
    let merged =
        blk.window_unpartition_unshift(attn_proj, batch, h, w, hp, wp, m, m, shift_size, shift_size)?;
    let x1 = blk.add(x, merged)?;

    let norm2 = blk.layer_norm("norm2", x1, LAYER_NORM_EPS, true)?;
    let mlp = blk.sub("mlp");
    let fc1 = mlp.gelu_erf(mlp.linear_bias("fc1", norm2, mlp_hidden)?)?;
    blk.add(x1, mlp.linear_bias("fc2", fc1, dim)?)
}

fn patch_merging_forward<'g>(
    ds: &Ops<'g>,
    x: Value<'g>,
    batch: usize,
    h: usize,
    w: usize,
    dim: usize,
) -> AuthorResult<(Value<'g>, usize, usize)> {
    let (hp, wp) = (h + (h % 2), w + (w % 2));
    let (oh, ow) = (hp / 2, wp / 2);
    let oh_ow = oh * ow;
    // Exact Swin 2x2 order: [x0=(2y,2x), x1=(2y+1,2x), x2=(2y,2x+1), x3=(2y+1,2x+1)].
    let merged = if h.is_multiple_of(2) && w.is_multiple_of(2) {
        let p6 = ds.permute(ds.reshape(x, [batch, oh, 2, ow, 2, dim])?, &[0, 1, 3, 4, 2, 5])?;
        ds.reshape(p6, [batch, oh_ow, 4 * dim])?
    } else {
        let win = ds.window_partition_shift(x, h, w, hp, wp, 2, 2, 0, 0)?;
        let p5 = ds.permute(ds.reshape(win, [batch, oh_ow, 2, 2, dim])?, &[0, 1, 3, 2, 4])?;
        ds.reshape(p5, [batch, oh_ow, 4 * dim])?
    };
    let normed = ds.layer_norm("norm", merged, LAYER_NORM_EPS, true)?;
    Ok((ds.linear("reduction", normed, 2 * dim)?, oh, ow))
}

fn swin_forward<'g>(
    bb: &Ops<'g>,
    x: Value<'g>,
    cfg: &BiRefNetConfig,
) -> AuthorResult<[Value<'g>; 4]> {
    let [batch, _, _, _] = shape4(bb, x, "SwinTransformer")?;
    let stage_dims = cfg.backbone_stage_dims().map_err(AuthorError::Strassen)?;
    let (mut cur, mut wh, mut ww) = patch_embed_forward(&bb.sub("patch_embed"), x, cfg)?;
    let mut outs = Vec::with_capacity(4);
    let base_shift = cfg.window_size / 2;

    for (stage, &dim) in stage_dims.iter().enumerate() {
        let layer_ops = bb.sub(format!("layers.{stage}"));
        let mlp_hidden = ((dim as f64) * cfg.mlp_ratio) as usize;
        for b_idx in 0..cfg.depths[stage] {
            let shift = if b_idx.is_multiple_of(2) { 0 } else { base_shift };
            let blk_in = cur;
            cur = layer_ops.block(b_idx, "blocks", |blk| {
                swin_block_forward(
                    blk, blk_in, batch, wh, ww, dim, cfg.num_heads[stage],
                    cfg.window_size, shift, mlp_hidden, cfg.qkv_bias,
                )
            })?;
        }
        let normed = bb.layer_norm(&format!("norm{stage}"), cur, LAYER_NORM_EPS, true)?;
        outs.push(bb.reshape(bb.permute(normed, &[0, 2, 1])?, [batch, dim, wh, ww])?);
        if stage < 3 {
            (cur, wh, ww) =
                patch_merging_forward(&layer_ops.sub("downsample"), cur, batch, wh, ww, dim)?;
        }
    }

    outs.try_into().map_err(|_| AuthorError::InvalidOp {
        op: "SwinTransformer".to_owned(),
        detail: "expected 4 stage outputs".to_owned(),
    })
}

fn deformable_conv2d_forward<'g>(
    dcn: &Ops<'g>,
    x: Value<'g>,
    out_channels: usize,
    k: usize,
    padding: usize,
) -> AuthorResult<Value<'g>> {
    let k2 = k * k;
    let offset = conv2d_req(dcn, "offset_conv", x, 2 * k2, k, 1, padding)?;
    let modulator = dcn.two_sigmoid(conv2d_req(dcn, "modulator_conv", x, k2, k, 1, padding)?)?;
    dcn.deform_conv2d(
        "regular_conv", x, offset, Some(modulator), out_channels,
        [k, k], [1, 1], [padding, padding], [1, 1], 1, BiasMode::None,
    )
}

fn aspp_module_deformable_forward<'g>(
    sub: &Ops<'g>,
    x: Value<'g>,
    planes: usize,
    k: usize,
    padding: usize,
    use_bn: bool,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let mut h = deformable_conv2d_forward(&sub.sub("atrous_conv"), x, planes, k, padding)?;
    if use_bn {
        h = sub.batch_norm_2d("bn", h, BATCH_NORM_EPS, abs_var)?;
    }
    sub.relu(h)
}

fn aspp_deformable_forward<'g>(
    aspp: &Ops<'g>,
    x: Value<'g>,
    out_channels: usize,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let [_, _, target_h, target_w] = shape4(aspp, x, "ASPPDeformable")?;
    let mid = cfg.aspp_mid_channels;
    let mut branches = Vec::with_capacity(2 + cfg.aspp_parallel_block_sizes.len());
    branches.push(aspp_module_deformable_forward(
        &aspp.sub("aspp1"), x, mid, 1, 0, cfg.use_batch_norm, abs_var,
    )?);
    for (idx, &k) in cfg.aspp_parallel_block_sizes.iter().enumerate() {
        branches.push(aspp_module_deformable_forward(
            &aspp.sub(format!("aspp_deforms.{idx}")), x, mid, k, k / 2, cfg.use_batch_norm, abs_var,
        )?);
    }

    let gap = aspp.sub("global_avg_pool");
    let mut g = conv2d_nobias(&gap, "1", gap.adaptive_avg_pool2d_1x1(x)?, mid, 1)?;
    if cfg.use_batch_norm {
        g = gap.batch_norm_2d("2", g, BATCH_NORM_EPS, abs_var)?;
    }
    g = gap.interpolate_2d_bilinear(gap.relu(g)?, target_h, target_w, true)?;
    branches.push(g);

    let mut out = conv2d_nobias(aspp, "conv1", aspp.concat(&branches, 1)?, out_channels, 1)?;
    if cfg.use_batch_norm {
        out = aspp.batch_norm_2d("bn1", out, BATCH_NORM_EPS, abs_var)?;
    }
    aspp.relu(out)
}

fn basic_dec_blk_forward<'g>(
    blk: &Ops<'g>,
    x: Value<'g>,
    out_channels: usize,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let [_, in_channels, _, _] = shape4(blk, x, "BasicDecBlk")?;
    let inter = cfg.decoder_inter_channels(in_channels).map_err(AuthorError::Strassen)?;
    let mut h = conv2d_req(blk, "conv_in", x, inter, 3, 1, 1)?;
    if cfg.use_batch_norm {
        h = blk.batch_norm_2d("bn_in", h, BATCH_NORM_EPS, abs_var)?;
    }
    h = blk.relu(h)?;
    if cfg.dec_att == DecoderAttention::AsppDeformable {
        h = aspp_deformable_forward(&blk.sub("dec_att"), h, inter, cfg, abs_var)?;
    }
    h = conv2d_req(blk, "conv_out", h, out_channels, 3, 1, 1)?;
    if cfg.use_batch_norm {
        h = blk.batch_norm_2d("bn_out", h, BATCH_NORM_EPS, abs_var)?;
    }
    Ok(h)
}

fn inject_input_forward<'g>(
    dec: &Ops<'g>,
    x_img: Value<'g>,
    feat: Value<'g>,
    ipt_idx: usize,
    ipt_dims: &[(usize, usize); 5],
    cfg: &BiRefNetConfig,
) -> AuthorResult<Value<'g>> {
    if !cfg.dec_ipt {
        return Ok(feat);
    }
    let [_, _, target_h, target_w] = shape4(dec, feat, "inject_input")?;
    let patches = if cfg.dec_ipt_split {
        image2patches_split(dec, x_img, target_h, target_w)?
    } else {
        x_img
    };
    let patches = dec.interpolate_2d_bilinear(patches, target_h, target_w, true)?;
    let ipt = dec.sub(format!("ipt_blk{}", 5 - ipt_idx));
    let h1 = conv2d_req(&ipt, "conv1", patches, cfg.ipt_inter_channels, 3, 1, 1)?;
    let inj = conv2d_req(&ipt, "conv_out", h1, ipt_dims[ipt_idx].1, 3, 1, 1)?;
    dec.concat(&[feat, inj], 1)
}

fn gdt_gate_forward<'g>(
    dec: &Ops<'g>,
    p: Value<'g>,
    stage: usize,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    if !cfg.out_ref {
        return Ok(p);
    }
    let g_ops = dec.sub(format!("gdt_convs_{stage}"));
    let mut g = conv2d_req(&g_ops, "0", p, cfg.gdt_channels, 3, 1, 1)?;
    if cfg.use_batch_norm {
        g = g_ops.batch_norm_2d("1", g, BATCH_NORM_EPS, abs_var)?;
    }
    g = g_ops.relu(g)?;
    let attn = conv2d_req(&dec.sub(format!("gdt_convs_attn_{stage}")), "0", g, 1, 1, 1, 0)?;
    dec.mul_spatial_gate(p, dec.sigmoid(attn)?)
}

fn decoder_forward<'g>(
    dec: &Ops<'g>,
    x_img: Value<'g>,
    [x1, x2, x3, x4]: [Value<'g>; 4],
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let ch = cfg.lateral_channels().map_err(AuthorError::Strassen)?;
    let ipt_dims = cfg.ipt_block_channels().map_err(AuthorError::Strassen)?;
    let [_, _, img_h, img_w] = shape4(dec, x_img, "BiRefNetDecoder")?;

    let mut cur = x4;
    for (stage, ipt_idx, skip, out_ch) in [(4, 0, x3, ch[1]), (3, 1, x2, ch[2]), (2, 2, x1, ch[3])] {
        let [_, _, th, tw] = shape4(dec, skip, "BiRefNetDecoder.skip")?;
        let dec_in = inject_input_forward(dec, x_img, cur, ipt_idx, &ipt_dims, cfg)?;
        let p = dec.block_named(&format!("decoder_block{stage}"), |blk| {
            basic_dec_blk_forward(blk, dec_in, out_ch, cfg, abs_var)
        })?;
        let p = gdt_gate_forward(dec, p, stage, cfg, abs_var)?;
        let up = dec.interpolate_2d_bilinear(p, th, tw, true)?;
        let lat = conv2d_req(&dec.sub(format!("lateral_block{stage}")), "conv", skip, out_ch, 1, 1, 0)?;
        cur = dec.add(up, lat)?;
    }

    // Stage 1 -> full resolution logits
    let p1_in = inject_input_forward(dec, x_img, cur, 3, &ipt_dims, cfg)?;
    let p1 = dec.block_named("decoder_block1", |blk| {
        basic_dec_blk_forward(blk, p1_in, ch[3] / 2, cfg, abs_var)
    })?;
    let p1_up = dec.interpolate_2d_bilinear(p1, img_h, img_w, true)?;
    let p1_final = inject_input_forward(dec, x_img, p1_up, 4, &ipt_dims, cfg)?;
    conv2d_req(&dec.sub("conv_out1"), "0", p1_final, 1, 1, 1, 0)
}

/// Complete BiRefNet forward pass returning raw mask logits `[B, 1, H, W]` (`DType::Bf16`).
pub fn birefnet_logits_forward<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let [_, c, h, w] = shape4(ops, x, "birefnet_logits_forward")?;
    if c != cfg.in_channels {
        return Err(AuthorError::InvalidShape {
            op: "birefnet_logits_forward".to_owned(),
            detail: format!("input channels {c} != configured {}", cfg.in_channels),
        });
    }
    let min_div = cfg.patch_size * 8;
    if h == 0 || w == 0 || !h.is_multiple_of(min_div) || !w.is_multiple_of(min_div) {
        return Err(AuthorError::InvalidShape {
            op: "birefnet_logits_forward".to_owned(),
            detail: format!("spatial size ({h},{w}) must be positive multiples of {min_div}"),
        });
    }

    let x_bf16 = if ops.dtype(x)? == DType::Bf16 {
        x
    } else {
        ops.cast(x, DType::Bf16)?
    };
    let bb = ops.sub("bb");
    let mut xs = swin_forward(&bb, x_bf16, cfg)?;

    if cfg.mul_scl_ipt != MulScaleInput::None {
        let x_half = ops.interpolate_2d_bilinear(x_bf16, h / 2, w / 2, true)?;
        let xs_half = swin_forward(&bb, x_half, cfg)?;
        for (dst, src) in xs.iter_mut().zip(xs_half) {
            let [_, _, th, tw] = shape4(ops, *dst, "mul_scl")?;
            let up = ops.interpolate_2d_bilinear(src, th, tw, true)?;
            *dst = if cfg.mul_scl_ipt == MulScaleInput::Cat {
                ops.concat(&[*dst, up], 1)?
            } else {
                ops.add(*dst, up)?
            };
        }
    }

    let [x1, x2, x3, mut x4] = xs;
    if cfg.cxt_num > 0 {
        let [_, _, h4, w4] = shape4(ops, x4, "cxt.x4")?;
        let skip_sources = [x1, x2, x3];
        let mut parts = Vec::with_capacity(cfg.cxt_num + 1);
        for &src in &skip_sources[3 - cfg.cxt_num..] {
            parts.push(ops.interpolate_2d_bilinear(src, h4, w4, true)?);
        }
        parts.push(x4);
        x4 = ops.concat(&parts, 1)?;
    }

    let squeeze_out = cfg.lateral_channels().map_err(AuthorError::Strassen)?[0];
    match cfg.squeeze_block {
        SqueezeBlock::None => {}
        SqueezeBlock::BasicDecBlk(count) => {
            for idx in 0..count {
                let sq_in = x4;
                x4 = ops.block(idx, "squeeze_module", |blk| {
                    basic_dec_blk_forward(blk, sq_in, squeeze_out, cfg, abs_var)
                })?;
            }
        }
        SqueezeBlock::AsppDeformable(count) => {
            for idx in 0..count {
                let sq_in = x4;
                x4 = ops.block(idx, "squeeze_module", |blk| {
                    aspp_deformable_forward(blk, sq_in, squeeze_out, cfg, abs_var)
                })?;
            }
        }
    }

    decoder_forward(&ops.sub("decoder"), x_bf16, [x1, x2, x3, x4], cfg, abs_var)
}

/// Complete BiRefNet forward pass returning `sigmoid(logits)` alpha probabilities `[B, 1, H, W]`
/// in `[0, 1]` (`DType::F32`).
pub fn birefnet_alpha_forward<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'g>> {
    let logits = birefnet_logits_forward(ops, x, cfg, abs_var)?;
    ops.sigmoid(ops.cast(logits, DType::F32)?)
}

// ============================================================================
// Declarative `CheckpointWeightStore` Mounting & Synthetic Weight Helpers
// ============================================================================

/// Mount a TensorFS `cozytensors/1` BiRefNet checkpoint component into `store` under `slot`.
pub fn mount_birefnet_checkpoint(
    store: &CheckpointWeightStore,
    slot: &str,
    checkpoint: Arc<Checkpoint>,
    component: &str,
    key_prefix: &str,
    cfg: &BiRefNetConfig,
) -> Result<()> {
    let specs = cfg.weight_specs()?;
    strassen_model::mount_typed_checkpoint_component(
        store,
        slot,
        checkpoint,
        component,
        key_prefix,
        |k| !BiRefNetConfig::is_eval_unused_key(k),
        &specs,
    )
}

/// Populate deterministic synthetic BiRefNet weights into `store` under `slot` for fast offline
/// CPU unit tests and opt-in CUDA parity controls.
pub fn populate_synthetic_birefnet_weights(
    store: &CheckpointWeightStore,
    slot: &str,
    cfg: &BiRefNetConfig,
    seed: u64,
) -> Result<()> {
    for (idx, (key, shape, dtype)) in cfg.weight_specs()?.into_iter().enumerate() {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = if key.ends_with(".running_var") {
            vec![1.0_f32; numel]
        } else {
            let s = seed.wrapping_mul(6364136223846793005).wrapping_add(idx as u64);
            (0..numel)
                .map(|i| {
                    let h = s.wrapping_add((i as u64).wrapping_mul(1442695040888963407));
                    (((h >> 16) % 97) as f32 - 48.0) * 0.005
                })
                .collect()
        };
        let res = match dtype {
            DType::Bf16 => store.insert_bf16(slot, &key, shape, &vals),
            DType::F32 => store.insert_f32(slot, &key, shape, &vals),
            other => {
                return Err(Error::Config(format!(
                    "BiRefNet synthetic unsupported weight dtype {other}"
                )));
            }
        };
        res.map_err(|e| Error::Runtime(e.to_string()))?;
    }
    Ok(())
}

// ============================================================================
// Image Buffers, Preprocessing & Alpha-Matte Compositing Pipeline
// (delegated to `strassen_media::{image, mask, resize}`)
// ============================================================================

#[inline]
fn media_err(err: strassen_media::MediaError) -> Error {
    Error::Config(err.to_string())
}

macro_rules! media_wrapper {
    ($name:ident, $inner:ty, $ctor:ident, $arg:ident: $arg_ty:ty $(, $extra_derive:ident)*) => {
        #[derive(Debug, Clone, PartialEq $(, $extra_derive)*)]
        pub struct $name(pub $inner);

        impl $name {
            pub fn $ctor(width: usize, height: usize, $arg: $arg_ty) -> Result<Self> {
                <$inner>::$ctor(width, height, $arg).map(Self).map_err(media_err)
            }

            pub fn validate(&self) -> Result<()> {
                self.0.validate().map_err(media_err)
            }
        }

        impl std::ops::Deref for $name {
            type Target = $inner;
            #[inline]
            fn deref(&self) -> &Self::Target { &self.0 }
        }

        impl std::ops::DerefMut for $name {
            #[inline]
            fn deref_mut(&mut self) -> &mut Self::Target { &mut self.0 }
        }
    };
}

media_wrapper!(RgbImage, strassen_media::RgbImage, new, data: Vec<u8>, Eq);
media_wrapper!(RgbaImage, strassen_media::RgbaImage, new, data: Vec<u8>, Eq);
media_wrapper!(AlphaMatte, strassen_media::AlphaMatte, from_f32, alpha_f32: Vec<f32>);

/// Complete output of [`remove_background_with_fn`].
#[derive(Debug, Clone, PartialEq)]
pub struct BackgroundRemovalOutput {
    pub alpha: AlphaMatte,
    pub rgba_cutout: RgbaImage,
    pub white_composite: RgbImage,
}

/// Bilinear resize of a single-channel `[in_h, in_w]` `f32` plane (`align_corners = false`).
pub fn resize_bilinear_plane(
    plane: &[f32],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Result<Vec<f32>> {
    strassen_media::resize::bilinear_interpolate_planes_f32(plane, 1, in_h, in_w, out_h, out_w, false)
        .map_err(media_err)
}

/// Bilinear resize of a packed [`RgbImage`] (`align_corners = false`).
pub fn resize_bilinear_rgb8(image: &RgbImage, out_w: usize, out_h: usize) -> Result<RgbImage> {
    image.validate()?;
    let rgb = strassen_media::resize::resize_bilinear_rgb8(
        &image.data,
        image.width,
        image.height,
        out_w,
        out_h,
        strassen_media::resize::RoundingMode::TiesToEven,
    )
    .map_err(media_err)?;
    RgbImage::new(out_w, out_h, rgb)
}

/// Resize an [`RgbImage`] to `(input_size, input_size)`, scale to `[0, 1]`, and ImageNet-normalize
/// into NCHW `[1, 3, input_size, input_size]` `f32`.
pub fn preprocess_rgb_imagenet(
    image: &RgbImage,
    input_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>> {
    if input_size == 0 {
        return Err(Error::Config("preprocess_rgb_imagenet input_size must be >= 1".into()));
    }
    let resized = resize_bilinear_rgb8(image, input_size, input_size)?;
    strassen_media::image::rgb8_to_nchw_imagenet(&resized.data, input_size, input_size, mean, std)
        .map_err(media_err)
}

pub fn composite_rgba_cutout(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbaImage> {
    strassen_media::mask::composite_rgba_cutout(&image.0, &alpha.0)
        .map(RgbaImage)
        .map_err(media_err)
}

pub fn composite_on_rgb(image: &RgbImage, alpha: &AlphaMatte, bg_rgb: [u8; 3]) -> Result<RgbImage> {
    strassen_media::mask::composite_on_rgb(&image.0, &alpha.0, bg_rgb)
        .map(RgbImage)
        .map_err(media_err)
}

pub fn composite_on_white(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbImage> {
    strassen_media::mask::composite_on_white(&image.0, &alpha.0)
        .map(RgbImage)
        .map_err(media_err)
}

/// Predict only the resized [`AlphaMatte`] for `image` via `run_alpha`.
pub fn predict_alpha_with_fn(
    image: &RgbImage,
    cfg: &BiRefNetConfig,
    run_alpha: impl FnOnce(&[f32], usize) -> Result<Vec<f32>>,
) -> Result<AlphaMatte> {
    cfg.validate()?;
    if cfg.in_channels != 3 {
        return Err(Error::Config(format!(
            "remove_background requires cfg.in_channels == 3 for RGB input, got {}",
            cfg.in_channels
        )));
    }
    image.validate()?;
    let s = cfg.input_size;
    let nchw = preprocess_rgb_imagenet(image, s, cfg.imagenet_mean, cfg.imagenet_std)?;
    let raw_alpha = run_alpha(&nchw, s)?;
    let expected = s
        .checked_mul(s)
        .ok_or_else(|| Error::Config("remove_background alpha size overflow".into()))?;
    if raw_alpha.len() != expected {
        return Err(Error::Config(format!(
            "remove_background callback returned {} values, expected {expected} ({s}x{s})",
            raw_alpha.len()
        )));
    }
    let resized = resize_bilinear_plane(&raw_alpha, s, s, image.width, image.height)?;
    AlphaMatte::from_f32(image.width, image.height, resized)
}

/// End-to-end background removal pipeline parameterized by an alpha-prediction callback.
pub fn remove_background_with_fn(
    image: &RgbImage,
    cfg: &BiRefNetConfig,
    run_alpha: impl FnOnce(&[f32], usize) -> Result<Vec<f32>>,
) -> Result<BackgroundRemovalOutput> {
    let alpha = predict_alpha_with_fn(image, cfg, run_alpha)?;
    Ok(BackgroundRemovalOutput {
        rgba_cutout: composite_rgba_cutout(image, &alpha)?,
        white_composite: composite_on_white(image, &alpha)?,
        alpha,
    })
}
