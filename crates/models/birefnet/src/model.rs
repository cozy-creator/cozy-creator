//! Pure `strassen::author::Net` BiRefNet architecture (`Swin-L` + `ASPPDeformable` DCNv2 +
//! `BiRefNetDecoder`), `LocalComputeHost<CudaExecBackend>` runner, and `remove_background`
//! preprocessing / alpha-matte / compositing pipeline.
//!
//! Matches `packages/birefnet/birefnet/upstream/birefnet.py` (`zhengpeng7/birefnet@0.1.0`) and
//! `packages/birefnet/birefnet/model.py` with zero duplicated runtime, VMM, graph-key, or
//! backend-conditional plumbing.

use std::collections::BTreeMap;
use std::sync::Arc;

use strassen::author::{
    AuthorError, AuthorResult, BiasMode, ComputeOutcome, LocalComputeHost, MemoryWeightResolver,
    Net, OperationId, Request, RequestSpec, Value, WeightSlot, decode_f32_slice, encode_f32_slice,
};
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, HardwareBudget, LiveExecBackend, OomStepDownRunner,
    TensorDesc, WeightByteSource, WeightEncoding, compile_plan_ladder,
};
use strassen::tensor::DType;
use strassen::weights::WeightLoader;
use strassen::{Engine, Error, Layout, Result};
use tensorfs::format::Dtype as CozyDtype;
use tensorfs::store::Checkpoint;

use crate::config::{BiRefNetConfig, DecoderAttention, MulScaleInput, SqueezeBlock};

const LAYER_NORM_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f32 = 1e-5;

// ============================================================================
// Pure `strassen::author::Net` Swin-L + ASPPDeformable + BiRefNetDecoder Graph
// ============================================================================

fn shape4<'p>(net: &Net<'p>, x: Value<'p>, op: &str) -> AuthorResult<[usize; 4]> {
    let s = net.shape(x)?;
    if s.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected 4D NCHW tensor, got {s:?}"),
        });
    }
    Ok([s[0], s[1], s[2], s[3]])
}

/// Space-to-depth grid patch split matching `einops.rearrange`:
/// `b c (hg h) (wg w) -> b (c hg wg) h w`, where `hg = H / ref_h`, `wg = W / ref_w`.
pub fn image2patches_split<'p>(
    net: &Net<'p>,
    image: Value<'p>,
    ref_h: usize,
    ref_w: usize,
) -> AuthorResult<Value<'p>> {
    let [b, c, h, w] = shape4(net, image, "image2patches_split")?;
    if ref_h == 0 || ref_w == 0 || !h.is_multiple_of(ref_h) || !w.is_multiple_of(ref_w) {
        return Err(AuthorError::InvalidShape {
            op: "image2patches_split".to_owned(),
            detail: format!(
                "image spatial ({h},{w}) must be positive multiples of ref ({ref_h},{ref_w})"
            ),
        });
    }
    let grid_h = h / ref_h;
    let grid_w = w / ref_w;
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
    let r6 = net.reshape(image, [b, c, grid_h, ref_h, grid_w, ref_w])?;
    let p6 = net.permute(r6, &[0, 1, 2, 4, 3, 5])?;
    net.reshape(p6, [b, c_out, ref_h, ref_w])
}

fn patch_embed_forward<'p>(
    pe: &Net<'p>,
    x: Value<'p>,
    cfg: &BiRefNetConfig,
) -> AuthorResult<(Value<'p>, usize, usize)> {
    let [b, _c, h, w] = shape4(pe, x, "PatchEmbed")?;
    let ps = cfg.patch_size;
    let pad_r = (ps - w % ps) % ps;
    let pad_b = (ps - h % ps) % ps;
    let x_pad = pe.pad_2d(x, pad_b, pad_r)?;
    let wh = (h + pad_b) / ps;
    let ww = (w + pad_r) / ps;
    let proj = pe.conv2d_grouped(
        "proj",
        x_pad,
        cfg.embed_dim,
        [ps, ps],
        [ps, ps],
        [0, 0],
        1,
        BiasMode::Required,
    )?;
    let flat = pe.reshape(proj, [b, cfg.embed_dim, wh * ww])?;
    let mut tok = pe.permute(flat, &[0, 2, 1])?;
    if cfg.patch_norm {
        tok = pe.layer_norm("norm", tok, LAYER_NORM_EPS, true)?;
    }
    Ok((tok, wh, ww))
}

#[allow(clippy::too_many_arguments)]
fn swin_block_forward<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    batch: usize,
    h: usize,
    w: usize,
    dim: usize,
    num_heads: usize,
    window_size: usize,
    shift_size: usize,
    mlp_hidden: usize,
    qkv_bias: bool,
) -> AuthorResult<Value<'p>> {
    let m = window_size;
    let hp = h + (m - h % m) % m;
    let wp = w + (m - w % m) % m;
    let head_dim = dim / num_heads;
    let scale = (head_dim as f32).powf(-0.5);
    let table_side = 2 * m - 1;
    let table_rows = table_side * table_side;

    let norm1 = blk.layer_norm("norm1", x, LAYER_NORM_EPS, true)?;
    let w_in = blk.window_partition_shift(norm1, h, w, hp, wp, m, m, shift_size, shift_size)?;

    let attn = blk.sub("attn");
    let qkv = if qkv_bias {
        attn.linear_bias("qkv", w_in, 3 * dim)?
    } else {
        attn.linear("qkv", w_in, 3 * dim)?
    };
    let rpb = attn.weight_tensor("relative_position_bias_table", &[table_rows, num_heads], DType::F32)?;
    let attn_win = attn.window_attention(
        qkv,
        Some(rpb),
        num_heads,
        m,
        m,
        hp,
        wp,
        shift_size,
        shift_size,
        scale,
    )?;
    let attn_proj = attn.linear_bias("proj", attn_win, dim)?;
    let merged = blk.window_unpartition_unshift(
        attn_proj,
        batch,
        h,
        w,
        hp,
        wp,
        m,
        m,
        shift_size,
        shift_size,
    )?;
    let x1 = blk.add(x, merged)?;

    let norm2 = blk.layer_norm("norm2", x1, LAYER_NORM_EPS, true)?;
    let mlp = blk.sub("mlp");
    let fc1 = mlp.gelu_erf(mlp.linear_bias("fc1", norm2, mlp_hidden)?)?;
    let fc2 = mlp.linear_bias("fc2", fc1, dim)?;
    blk.add(x1, fc2)
}

fn patch_merging_forward<'p>(
    ds: &Net<'p>,
    x: Value<'p>,
    batch: usize,
    h: usize,
    w: usize,
    dim: usize,
) -> AuthorResult<(Value<'p>, usize, usize)> {
    let hp = h + (h % 2);
    let wp = w + (w % 2);
    let oh = hp / 2;
    let ow = wp / 2;
    let oh_ow = oh * ow;
    // Exact Swin 2x2 order: [x0=(2y,2x), x1=(2y+1,2x), x2=(2y,2x+1), x3=(2y+1,2x+1)].
    let merged = if h.is_multiple_of(2) && w.is_multiple_of(2) {
        let x6 = ds.reshape(x, [batch, oh, 2, ow, 2, dim])?;
        let p6 = ds.permute(x6, &[0, 1, 3, 4, 2, 5])?;
        ds.reshape(p6, [batch, oh_ow, 4 * dim])?
    } else {
        let win = ds.window_partition_shift(x, h, w, hp, wp, 2, 2, 0, 0)?;
        let w5 = ds.reshape(win, [batch, oh_ow, 2, 2, dim])?;
        let p5 = ds.permute(w5, &[0, 1, 3, 2, 4])?;
        ds.reshape(p5, [batch, oh_ow, 4 * dim])?
    };
    let normed = ds.layer_norm("norm", merged, LAYER_NORM_EPS, true)?;
    let reduced = ds.linear("reduction", normed, 2 * dim)?;
    Ok((reduced, oh, ow))
}

fn swin_forward<'p>(
    bb: &Net<'p>,
    x: Value<'p>,
    cfg: &BiRefNetConfig,
) -> AuthorResult<[Value<'p>; 4]> {
    let [batch, _c, _h, _w] = shape4(bb, x, "SwinTransformer")?;
    let stage_dims = cfg.backbone_stage_dims().map_err(AuthorError::Strassen)?;
    let (mut cur, mut wh, mut ww) = patch_embed_forward(&bb.sub("patch_embed"), x, cfg)?;
    let mut outs = Vec::with_capacity(4);
    let base_shift = cfg.window_size / 2;

    for (stage, &dim) in stage_dims.iter().enumerate() {
        let layer_net = bb.sub(format!("layers.{stage}"));
        let depth = cfg.depths[stage];
        let num_heads = cfg.num_heads[stage];
        let mlp_hidden = ((dim as f64) * cfg.mlp_ratio) as usize;

        for b_idx in 0..depth {
            let block_shift = if b_idx.is_multiple_of(2) { 0 } else { base_shift };
            let blk_in = cur;
            cur = layer_net.block(b_idx, "blocks", |blk| {
                swin_block_forward(
                    blk,
                    blk_in,
                    batch,
                    wh,
                    ww,
                    dim,
                    num_heads,
                    cfg.window_size,
                    block_shift,
                    mlp_hidden,
                    cfg.qkv_bias,
                )
            })?;
        }

        let normed = bb.layer_norm(&format!("norm{stage}"), cur, LAYER_NORM_EPS, true)?;
        let tr = bb.permute(normed, &[0, 2, 1])?;
        outs.push(bb.reshape(tr, [batch, dim, wh, ww])?);

        if stage < 3 {
            let (next_cur, next_h, next_w) =
                patch_merging_forward(&layer_net.sub("downsample"), cur, batch, wh, ww, dim)?;
            cur = next_cur;
            wh = next_h;
            ww = next_w;
        }
    }

    outs.try_into().map_err(|_| AuthorError::InvalidOp {
        op: "SwinTransformer".to_owned(),
        detail: "expected 4 stage outputs".to_owned(),
    })
}

#[allow(clippy::too_many_arguments)]
fn deformable_conv2d_forward<'p>(
    dcn: &Net<'p>,
    x: Value<'p>,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    bias: bool,
) -> AuthorResult<Value<'p>> {
    let k2 = kernel_size * kernel_size;
    let offset = dcn.conv2d_grouped(
        "offset_conv",
        x,
        2 * k2,
        [kernel_size, kernel_size],
        [stride, stride],
        [padding, padding],
        1,
        BiasMode::Required,
    )?;
    let mod_raw = dcn.conv2d_grouped(
        "modulator_conv",
        x,
        k2,
        [kernel_size, kernel_size],
        [stride, stride],
        [padding, padding],
        1,
        BiasMode::Required,
    )?;
    let modulator = dcn.two_sigmoid(mod_raw)?;
    dcn.deform_conv2d(
        "regular_conv",
        x,
        offset,
        Some(modulator),
        out_channels,
        [kernel_size, kernel_size],
        [stride, stride],
        [padding, padding],
        [1, 1],
        1,
        if bias { BiasMode::Required } else { BiasMode::None },
    )
}

#[allow(clippy::too_many_arguments)]
fn aspp_module_deformable_forward<'p>(
    sub: &Net<'p>,
    x: Value<'p>,
    planes: usize,
    kernel_size: usize,
    padding: usize,
    use_bn: bool,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    let mut h = deformable_conv2d_forward(
        &sub.sub("atrous_conv"),
        x,
        planes,
        kernel_size,
        1,
        padding,
        false,
    )?;
    if use_bn {
        h = sub.batch_norm_2d("bn", h, BATCH_NORM_EPS, abs_var)?;
    }
    sub.relu(h)
}

#[allow(clippy::too_many_arguments)]
fn aspp_deformable_forward<'p>(
    aspp: &Net<'p>,
    x: Value<'p>,
    out_channels: usize,
    mid_channels: usize,
    parallel_sizes: &[usize],
    use_bn: bool,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    let [_, _, target_h, target_w] = shape4(aspp, x, "ASPPDeformable")?;
    let x1 = aspp_module_deformable_forward(
        &aspp.sub("aspp1"),
        x,
        mid_channels,
        1,
        0,
        use_bn,
        abs_var,
    )?;
    let mut branches = Vec::with_capacity(2 + parallel_sizes.len());
    branches.push(x1);
    for (idx, &k) in parallel_sizes.iter().enumerate() {
        branches.push(aspp_module_deformable_forward(
            &aspp.sub(format!("aspp_deforms.{idx}")),
            x,
            mid_channels,
            k,
            k / 2,
            use_bn,
            abs_var,
        )?);
    }

    let gap = aspp.sub("global_avg_pool");
    let mut g = gap.adaptive_avg_pool2d_1x1(x)?;
    g = gap.conv2d_grouped("1", g, mid_channels, [1, 1], [1, 1], [0, 0], 1, BiasMode::None)?;
    if use_bn {
        g = gap.batch_norm_2d("2", g, BATCH_NORM_EPS, abs_var)?;
    }
    g = gap.relu(g)?;
    g = gap.interpolate_2d_bilinear(g, target_h, target_w, true)?;
    branches.push(g);

    let cat = aspp.concat(&branches, 1)?;
    let mut out = aspp.conv2d_grouped("conv1", cat, out_channels, [1, 1], [1, 1], [0, 0], 1, BiasMode::None)?;
    if use_bn {
        out = aspp.batch_norm_2d("bn1", out, BATCH_NORM_EPS, abs_var)?;
    }
    aspp.relu(out)
}

fn basic_dec_blk_forward<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    out_channels: usize,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    let [_, in_channels, _, _] = shape4(blk, x, "BasicDecBlk")?;
    let inter = cfg
        .decoder_inter_channels(in_channels)
        .map_err(AuthorError::Strassen)?;
    let mut h = blk.conv2d_grouped("conv_in", x, inter, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)?;
    if cfg.use_batch_norm {
        h = blk.batch_norm_2d("bn_in", h, BATCH_NORM_EPS, abs_var)?;
    }
    h = blk.relu(h)?;
    if cfg.dec_att == DecoderAttention::AsppDeformable {
        h = aspp_deformable_forward(
            &blk.sub("dec_att"),
            h,
            inter,
            cfg.aspp_mid_channels,
            &cfg.aspp_parallel_block_sizes,
            cfg.use_batch_norm,
            abs_var,
        )?;
    }
    h = blk.conv2d_grouped("conv_out", h, out_channels, [3, 3], [1, 1], [1, 1], 1, BiasMode::Required)?;
    if cfg.use_batch_norm {
        h = blk.batch_norm_2d("bn_out", h, BATCH_NORM_EPS, abs_var)?;
    }
    Ok(h)
}

fn inject_input_forward<'p>(
    dec: &Net<'p>,
    x_img: Value<'p>,
    feat: Value<'p>,
    ipt_idx: usize,
    ipt_dims: &[(usize, usize); 5],
    cfg: &BiRefNetConfig,
) -> AuthorResult<Value<'p>> {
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
    let stage = 5 - ipt_idx;
    let ipt = dec.sub(format!("ipt_blk{stage}"));
    let h1 = ipt.conv2d_grouped(
        "conv1",
        patches,
        cfg.ipt_inter_channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;
    let inj = ipt.conv2d_grouped(
        "conv_out",
        h1,
        ipt_dims[ipt_idx].1,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;
    dec.concat(&[feat, inj], 1)
}

fn gdt_gate_forward<'p>(
    dec: &Net<'p>,
    p: Value<'p>,
    stage: usize,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    if !cfg.out_ref {
        return Ok(p);
    }
    let g_net = dec.sub(format!("gdt_convs_{stage}"));
    let mut g = g_net.conv2d_grouped(
        "0",
        p,
        cfg.gdt_channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;
    if cfg.use_batch_norm {
        g = g_net.batch_norm_2d("1", g, BATCH_NORM_EPS, abs_var)?;
    }
    g = g_net.relu(g)?;
    let attn = dec.sub(format!("gdt_convs_attn_{stage}")).conv2d_grouped(
        "0",
        g,
        1,
        [1, 1],
        [1, 1],
        [0, 0],
        1,
        BiasMode::Required,
    )?;
    let gate = dec.sigmoid(attn)?;
    dec.mul_spatial_gate(p, gate)
}

fn decoder_forward<'p>(
    dec: &Net<'p>,
    x_img: Value<'p>,
    [x1, x2, x3, x4]: [Value<'p>; 4],
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    let ch = cfg.lateral_channels().map_err(AuthorError::Strassen)?;
    let ipt_dims = cfg.ipt_block_channels().map_err(AuthorError::Strassen)?;
    let [_, _, img_h, img_w] = shape4(dec, x_img, "BiRefNetDecoder")?;
    let [_, _, h3, w3] = shape4(dec, x3, "BiRefNetDecoder.x3")?;
    let [_, _, h2, w2] = shape4(dec, x2, "BiRefNetDecoder.x2")?;
    let [_, _, h1, w1] = shape4(dec, x1, "BiRefNetDecoder.x1")?;

    // Stage 4 -> 3
    let x4_in = inject_input_forward(dec, x_img, x4, 0, &ipt_dims, cfg)?;
    let p4 = dec.block_named("decoder_block4", |blk| {
        basic_dec_blk_forward(blk, x4_in, ch[1], cfg, abs_var)
    })?;
    let p4 = gdt_gate_forward(dec, p4, 4, cfg, abs_var)?;
    let up4 = dec.interpolate_2d_bilinear(p4, h3, w3, true)?;
    let lat4 = dec.sub("lateral_block4").conv2d_grouped(
        "conv",
        x3,
        ch[1],
        [1, 1],
        [1, 1],
        [0, 0],
        1,
        BiasMode::Required,
    )?;
    let p3_sum = dec.add(up4, lat4)?;

    // Stage 3 -> 2
    let p3_in = inject_input_forward(dec, x_img, p3_sum, 1, &ipt_dims, cfg)?;
    let p3 = dec.block_named("decoder_block3", |blk| {
        basic_dec_blk_forward(blk, p3_in, ch[2], cfg, abs_var)
    })?;
    let p3 = gdt_gate_forward(dec, p3, 3, cfg, abs_var)?;
    let up3 = dec.interpolate_2d_bilinear(p3, h2, w2, true)?;
    let lat3 = dec.sub("lateral_block3").conv2d_grouped(
        "conv",
        x2,
        ch[2],
        [1, 1],
        [1, 1],
        [0, 0],
        1,
        BiasMode::Required,
    )?;
    let p2_sum = dec.add(up3, lat3)?;

    // Stage 2 -> 1
    let p2_in = inject_input_forward(dec, x_img, p2_sum, 2, &ipt_dims, cfg)?;
    let p2 = dec.block_named("decoder_block2", |blk| {
        basic_dec_blk_forward(blk, p2_in, ch[3], cfg, abs_var)
    })?;
    let p2 = gdt_gate_forward(dec, p2, 2, cfg, abs_var)?;
    let up2 = dec.interpolate_2d_bilinear(p2, h1, w1, true)?;
    let lat2 = dec.sub("lateral_block2").conv2d_grouped(
        "conv",
        x1,
        ch[3],
        [1, 1],
        [1, 1],
        [0, 0],
        1,
        BiasMode::Required,
    )?;
    let p1_sum = dec.add(up2, lat2)?;

    // Stage 1 -> full resolution logits
    let p1_in = inject_input_forward(dec, x_img, p1_sum, 3, &ipt_dims, cfg)?;
    let p1 = dec.block_named("decoder_block1", |blk| {
        basic_dec_blk_forward(blk, p1_in, ch[3] / 2, cfg, abs_var)
    })?;
    let p1_up = dec.interpolate_2d_bilinear(p1, img_h, img_w, true)?;
    let p1_final = inject_input_forward(dec, x_img, p1_up, 4, &ipt_dims, cfg)?;
    dec.sub("conv_out1").conv2d_grouped(
        "0",
        p1_final,
        1,
        [1, 1],
        [1, 1],
        [0, 0],
        1,
        BiasMode::Required,
    )
}

/// Complete BiRefNet forward pass returning raw mask logits `[B, 1, H, W]` (`DType::Bf16`).
pub fn birefnet_logits_forward<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    let [_b, c, h, w] = shape4(net, x, "birefnet_logits_forward")?;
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

    let x_bf16 = if net.dtype(x)? == DType::Bf16 {
        x
    } else {
        net.cast(x, DType::Bf16)?
    };
    let bb = net.sub("bb");
    let [mut x1, mut x2, mut x3, mut x4] = swin_forward(&bb, x_bf16, cfg)?;

    match cfg.mul_scl_ipt {
        MulScaleInput::None => {}
        MulScaleInput::Cat | MulScaleInput::Add => {
            let x_half = net.interpolate_2d_bilinear(x_bf16, h / 2, w / 2, true)?;
            let [x1_, x2_, x3_, x4_] = swin_forward(&bb, x_half, cfg)?;
            let [_, _, h1, w1] = shape4(net, x1, "mul_scl.x1")?;
            let [_, _, h2, w2] = shape4(net, x2, "mul_scl.x2")?;
            let [_, _, h3, w3] = shape4(net, x3, "mul_scl.x3")?;
            let [_, _, h4, w4] = shape4(net, x4, "mul_scl.x4")?;
            let u1 = net.interpolate_2d_bilinear(x1_, h1, w1, true)?;
            let u2 = net.interpolate_2d_bilinear(x2_, h2, w2, true)?;
            let u3 = net.interpolate_2d_bilinear(x3_, h3, w3, true)?;
            let u4 = net.interpolate_2d_bilinear(x4_, h4, w4, true)?;
            if cfg.mul_scl_ipt == MulScaleInput::Cat {
                x1 = net.concat(&[x1, u1], 1)?;
                x2 = net.concat(&[x2, u2], 1)?;
                x3 = net.concat(&[x3, u3], 1)?;
                x4 = net.concat(&[x4, u4], 1)?;
            } else {
                x1 = net.add(x1, u1)?;
                x2 = net.add(x2, u2)?;
                x3 = net.add(x3, u3)?;
                x4 = net.add(x4, u4)?;
            }
        }
    }

    if cfg.cxt_num > 0 {
        let [_, _, h4, w4] = shape4(net, x4, "cxt.x4")?;
        let skip_sources = [x1, x2, x3];
        let start = 3 - cfg.cxt_num;
        let mut parts = Vec::with_capacity(cfg.cxt_num + 1);
        for &src in &skip_sources[start..] {
            parts.push(net.interpolate_2d_bilinear(src, h4, w4, true)?);
        }
        parts.push(x4);
        x4 = net.concat(&parts, 1)?;
    }

    let ch = cfg.lateral_channels().map_err(AuthorError::Strassen)?;
    let squeeze_out = ch[0];
    match cfg.squeeze_block {
        SqueezeBlock::None => {}
        SqueezeBlock::BasicDecBlk(count) => {
            for idx in 0..count {
                let sq_in = x4;
                x4 = net.block(idx, "squeeze_module", |blk| {
                    basic_dec_blk_forward(blk, sq_in, squeeze_out, cfg, abs_var)
                })?;
            }
        }
        SqueezeBlock::AsppDeformable(count) => {
            for idx in 0..count {
                let sq_in = x4;
                x4 = net.block(idx, "squeeze_module", |blk| {
                    aspp_deformable_forward(
                        blk,
                        sq_in,
                        squeeze_out,
                        cfg.aspp_mid_channels,
                        &cfg.aspp_parallel_block_sizes,
                        cfg.use_batch_norm,
                        abs_var,
                    )
                })?;
            }
        }
    }

    decoder_forward(&net.sub("decoder"), x_bf16, [x1, x2, x3, x4], cfg, abs_var)
}

/// Complete BiRefNet forward pass returning `sigmoid(logits)` alpha probabilities `[B, 1, H, W]`
/// in `[0, 1]` (`DType::F32`).
pub fn birefnet_alpha_forward<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    cfg: &BiRefNetConfig,
    abs_var: bool,
) -> AuthorResult<Value<'p>> {
    let logits = birefnet_logits_forward(net, x, cfg, abs_var)?;
    let logits_f32 = net.cast(logits, DType::F32)?;
    net.sigmoid(logits_f32)
}

// ============================================================================
// Checkpoint / Synthetic Weight Binding & `BiRefNet` Runner
// ============================================================================

struct CheckpointBiRefNetWeightSource {
    checkpoint: Arc<Checkpoint>,
    component: String,
    key_prefix: String,
    src_dtypes: BTreeMap<String, CozyDtype>,
    target_dtypes: BTreeMap<String, DType>,
}

impl WeightByteSource for CheckpointBiRefNetWeightSource {
    fn load_weight_bytes(&self, _slot: &str, key: &str) -> std::result::Result<Vec<u8>, ExecError> {
        let full_key = if self.key_prefix.is_empty() {
            key.to_owned()
        } else {
            format!("{}{key}", self.key_prefix)
        };
        let raw = self
            .checkpoint
            .read(&self.component, &full_key)
            .map_err(|e| ExecError::Backend {
                context: format!("checkpoint read {full_key}"),
                detail: e.to_string(),
            })?;
        let src_dt = self.src_dtypes.get(key).cloned().unwrap_or(CozyDtype::F32);
        let dst_dt = self.target_dtypes.get(key).copied().unwrap_or(DType::Bf16);
        match (src_dt, dst_dt) {
            (CozyDtype::F32, DType::F32) | (CozyDtype::BF16, DType::Bf16) => Ok(raw),
            (CozyDtype::F32, DType::Bf16) => {
                let vals = decode_f32_slice(&raw, DType::F32).map_err(|e| ExecError::Backend {
                    context: format!("decode F32 {full_key}"),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, DType::Bf16).map_err(|e| ExecError::Backend {
                    context: format!("encode BF16 {full_key}"),
                    detail: e.to_string(),
                })
            }
            (CozyDtype::BF16, DType::F32) => {
                let vals = decode_f32_slice(&raw, DType::Bf16).map_err(|e| ExecError::Backend {
                    context: format!("decode BF16 {full_key}"),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, DType::F32).map_err(|e| ExecError::Backend {
                    context: format!("encode F32 {full_key}"),
                    detail: e.to_string(),
                })
            }
            (CozyDtype::F16, dt @ (DType::Bf16 | DType::F32)) => {
                let vals = decode_f32_slice(&raw, DType::Fp16).map_err(|e| ExecError::Backend {
                    context: format!("decode F16 {full_key}"),
                    detail: e.to_string(),
                })?;
                encode_f32_slice(&vals, dt).map_err(|e| ExecError::Backend {
                    context: format!("encode {dt} {full_key}"),
                    detail: e.to_string(),
                })
            }
            (other, dt) => Err(ExecError::Backend {
                context: format!("checkpoint dtype {full_key}"),
                detail: format!("unsupported BiRefNet weight conversion {other:?} -> {dt}"),
            }),
        }
    }
}

fn hardware_budget_for_engine(engine: &Engine, vram_cap_bytes: Option<u64>) -> HardwareBudget {
    let usable_vram_bytes = match engine.mem_info() {
        Some((used, total)) if total > used => total - used,
        Some((_, total)) if total > 0 => total,
        _ => 16 * 1024 * 1024 * 1024,
    };
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: 1,
        block_compute_ms_hint: 5.0,
    }
}

fn map_author_err(err: AuthorError) -> Error {
    match err {
        AuthorError::Cancelled => Error::Cancelled,
        AuthorError::Strassen(e) => e,
        other => Error::Runtime(other.to_string()),
    }
}

/// Complete eval-mode BiRefNet architecture on `strassen::author` + `LocalComputeHost<CudaExecBackend>`.
pub struct BiRefNet {
    pub config: BiRefNetConfig,
    resolver: MemoryWeightResolver,
    host: LocalComputeHost<CudaExecBackend>,
    cached_vram_cap: Option<u64>,
    abs_var: bool,
}

impl BiRefNet {
    /// Load a live TensorFS `cozytensors/1` BiRefNet checkpoint onto `engine` (CPU or CUDA)
    /// with zero backend `#[cfg]` gates or manual VMM/graph plumbing.
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        key_prefix: &str,
        config: BiRefNetConfig,
    ) -> Result<Self> {
        let specs = config.weight_specs()?;
        let comp = checkpoint.header().component(component).ok_or_else(|| {
            Error::Weights(format!(
                "birefnet checkpoint missing component {component:?}"
            ))
        })?;

        let mut src_dtypes = BTreeMap::new();
        for t in &comp.tensors {
            let bare = if !key_prefix.is_empty() {
                t.key.strip_prefix(key_prefix).unwrap_or(t.key.as_str())
            } else {
                t.key.as_str()
            };
            src_dtypes.insert(bare.to_owned(), t.dtype.clone());
        }

        let mut resolver = MemoryWeightResolver::new();
        let mut target_dtypes = BTreeMap::new();
        for (key, shape, dtype) in specs {
            let enc = match dtype {
                DType::Bf16 => WeightEncoding::Bf16,
                DType::F32 => WeightEncoding::F32,
                other => {
                    return Err(Error::Config(format!(
                        "BiRefNet unexpected weight dtype {other} for {key}"
                    )));
                }
            };
            resolver
                .insert_shaped(WeightSlot::DEFAULT, &key, shape, enc)
                .map_err(map_author_err)?;
            target_dtypes.insert(key, dtype);
        }

        let source = Arc::new(CheckpointBiRefNetWeightSource {
            checkpoint,
            component: component.to_owned(),
            key_prefix: key_prefix.to_owned(),
            src_dtypes,
            target_dtypes,
        });
        let mut backend = LiveExecBackend::new(Arc::clone(&engine));
        backend.bind_weight_source(source);
        Self::from_resolver_and_backend(config, resolver, backend, false)
    }

    /// Construct a [`BiRefNet`] from an explicit [`MemoryWeightResolver`] and [`LiveExecBackend`].
    pub fn from_resolver_and_backend(
        config: BiRefNetConfig,
        resolver: MemoryWeightResolver,
        backend: CudaExecBackend,
        abs_var: bool,
    ) -> Result<Self> {
        config.validate()?;
        let budget = hardware_budget_for_engine(backend.engine(), None);
        let spec = RequestSpec::new(1, OperationId::new("birefnet", "remove_background"), budget);
        let host = LocalComputeHost::new(spec, backend);
        Ok(Self {
            config,
            resolver,
            host,
            cached_vram_cap: None,
            abs_var,
        })
    }

    /// Construct a deterministic synthetic [`BiRefNet`] on `engine` for fast offline tests.
    pub fn synthetic(engine: Arc<Engine>, config: BiRefNetConfig, seed: u64) -> Result<Self> {
        let specs = config.weight_specs()?;
        let mut resolver = MemoryWeightResolver::new();
        let mut backend = LiveExecBackend::new(engine);
        for (idx, (key, shape, dtype)) in specs.into_iter().enumerate() {
            let numel: usize = shape.iter().product();
            let vals: Vec<f32> = if key.ends_with(".running_var") {
                vec![1.0_f32; numel]
            } else {
                let s = seed.wrapping_mul(6364136223846793005).wrapping_add(idx as u64);
                (0..numel)
                    .map(|i| {
                        let h = s.wrapping_add((i as u64).wrapping_mul(1442695040888963407));
                        let bucket = ((h >> 16) % 97) as f32 - 48.0;
                        bucket * 0.005
                    })
                    .collect()
            };
            match dtype {
                DType::Bf16 => {
                    resolver
                        .insert_bf16(WeightSlot::DEFAULT, &key, shape)
                        .map_err(map_author_err)?;
                    backend.insert_weight_bf16(WeightSlot::DEFAULT, &key, &vals);
                }
                DType::F32 => {
                    resolver
                        .insert_f32(WeightSlot::DEFAULT, &key, shape)
                        .map_err(map_author_err)?;
                    backend.insert_weight_f32(WeightSlot::DEFAULT, &key, &vals);
                }
                other => {
                    return Err(Error::Config(format!(
                        "BiRefNet synthetic unsupported weight dtype {other}"
                    )));
                }
            }
        }
        Self::from_resolver_and_backend(config, resolver, backend, true)
    }

    /// Register all eval weights onto a legacy [`WeightLoader`] (manifest/test compatibility)
    /// and construct a synthetic `strassen::author` [`BiRefNet`].
    pub fn from_loader(wl: &WeightLoader, config: BiRefNetConfig) -> Result<Self> {
        let specs = config.weight_specs()?;
        wl.pinned_group("birefnet", |g| {
            for (key, shape, dtype) in &specs {
                let _ = g.tensor_dtype(key, shape.as_slice(), *dtype)?;
            }
            Ok(())
        })?;
        let seed = wl.synthetic_seed().unwrap_or(42);
        let engine = Engine::cpu(wl.target_arch());
        Self::synthetic(engine, config, seed)
    }

    #[inline]
    pub fn resolver(&self) -> &MemoryWeightResolver {
        &self.resolver
    }

    #[inline]
    pub fn host(&self) -> &LocalComputeHost<CudaExecBackend> {
        &self.host
    }

    #[inline]
    pub fn backend(&self) -> &CudaExecBackend {
        self.host.backend()
    }

    #[inline]
    pub fn backend_mut(&mut self) -> &mut CudaExecBackend {
        self.host.backend_mut()
    }

    /// Release ephemeral arena/staging buffers via `ExecBackend::drain_and_release_ephemeral`.
    pub fn drain_ephemeral(&mut self) {
        self.host.backend_mut().drain_and_release_ephemeral();
    }

    fn run_nchw_graph<F>(
        &mut self,
        nchw: &[f32],
        h: usize,
        w: usize,
        out_dtype: DType,
        vram_cap: Option<u64>,
        forward: F,
    ) -> Result<(Vec<f32>, ComputeOutcome)>
    where
        F: for<'p> FnOnce(&Net<'p>, Value<'p>) -> AuthorResult<Value<'p>>,
    {
        let c = self.config.in_channels;
        if h == 0 || w == 0 || nchw.len() != c * h * w {
            return Err(Error::Config(format!(
                "BiRefNet invalid input shape [1, {c}, {h}, {w}] for len {}",
                nchw.len()
            )));
        }
        let in_desc = TensorDesc::new(vec![1, c, h, w], DType::Bf16, Layout::Nchw);
        let in_bytes = encode_f32_slice(nchw, DType::Bf16).map_err(map_author_err)?;

        let outcome = if vram_cap == self.cached_vram_cap {
            let mut req = Request::new(&mut self.host);
            req.compute(
                &[("image", in_desc)],
                &[in_bytes],
                &self.resolver,
                |net, ins| forward(net, ins[0]),
            )
            .map_err(map_author_err)?
        } else {
            let graph = Net::record(&[("image", in_desc)], &self.resolver, |net, ins| {
                forward(net, ins[0])
            })
            .map_err(map_author_err)?;
            let budget = hardware_budget_for_engine(self.host.backend().engine(), vram_cap);
            let ladder = compile_plan_ladder(&graph, self.host.backend().target(), &budget)
                .map_err(|e| Error::Runtime(e.to_string()))?;
            let mut map = BTreeMap::new();
            map.insert(graph.inputs[0], in_bytes);
            let (exec, step_down) =
                OomStepDownRunner::run(&graph, &ladder, self.host.backend_mut(), &map)
                    .map_err(|e| Error::Runtime(e.to_string()))?;
            ComputeOutcome {
                exec,
                step_down,
                graph_fingerprint: graph.fingerprint,
                cache_hit: false,
            }
        };

        let out_bytes = outcome
            .exec
            .outputs
            .values()
            .next()
            .ok_or_else(|| Error::Runtime("BiRefNet graph returned no output".into()))?;
        let vals = decode_f32_slice(out_bytes, out_dtype).map_err(map_author_err)?;
        Ok((vals, outcome))
    }

    /// Run full BiRefNet forward pass returning raw mask logits `[H * W]` (`DType::Bf16` decoded).
    pub fn forward_logits_nchw(
        &mut self,
        nchw: &[f32],
        h: usize,
        w: usize,
        vram_cap: Option<u64>,
    ) -> Result<(Vec<f32>, ComputeOutcome)> {
        let cfg = self.config.clone();
        let abs_var = self.abs_var;
        self.run_nchw_graph(nchw, h, w, DType::Bf16, vram_cap, move |net, x| {
            birefnet_logits_forward(net, x, &cfg, abs_var)
        })
    }

    /// Run full BiRefNet forward pass returning `sigmoid(logits)` alpha probabilities `[H * W]`
    /// in `[0, 1]` (`DType::F32`) plus execution/cache/step-down telemetry.
    pub fn forward_alpha_nchw(
        &mut self,
        nchw: &[f32],
        h: usize,
        w: usize,
        vram_cap: Option<u64>,
    ) -> Result<(Vec<f32>, ComputeOutcome)> {
        let cfg = self.config.clone();
        let abs_var = self.abs_var;
        self.run_nchw_graph(nchw, h, w, DType::F32, vram_cap, move |net, x| {
            birefnet_alpha_forward(net, x, &cfg, abs_var)
        })
    }

    /// Predict only the resized [`AlphaMatte`] for `image` without eagerly materializing both
    /// `rgba_cutout` and `white_composite`.
    pub fn predict_alpha(
        &mut self,
        image: &RgbImage,
        vram_cap: Option<u64>,
    ) -> Result<AlphaMatte> {
        predict_alpha(self, image, vram_cap)
    }

    /// Run the full `remove_background` pipeline on an [`RgbImage`].
    pub fn remove_background(
        &mut self,
        image: &RgbImage,
        vram_cap: Option<u64>,
    ) -> Result<BackgroundRemovalOutput> {
        remove_background(self, image, vram_cap)
    }
}

// ============================================================================
// Image Buffers, Preprocessing & Alpha-Matte Compositing Pipeline
// (delegated to `strassen_media::{image, mask, resize}`)
// ============================================================================

#[inline]
fn media_err(err: strassen_media::MediaError) -> Error {
    Error::Config(err.to_string())
}

/// Packed RGB8 image buffer (`[H, W, 3]`), delegated to [`strassen_media::RgbImage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage(pub strassen_media::RgbImage);

impl RgbImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        strassen_media::RgbImage::new(width, height, data)
            .map(Self)
            .map_err(media_err)
    }

    /// Validate that `width > 0`, `height > 0`, and `data.len() == width * height * 3`.
    pub fn validate(&self) -> Result<()> {
        self.0.validate().map_err(media_err)
    }
}

impl std::ops::Deref for RgbImage {
    type Target = strassen_media::RgbImage;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for RgbImage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Packed RGBA8 image buffer (`[H, W, 4]`), delegated to [`strassen_media::RgbaImage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage(pub strassen_media::RgbaImage);

impl RgbaImage {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self> {
        strassen_media::RgbaImage::new(width, height, data)
            .map(Self)
            .map_err(media_err)
    }

    /// Validate that `width > 0`, `height > 0`, and `data.len() == width * height * 4`.
    pub fn validate(&self) -> Result<()> {
        self.0.validate().map_err(media_err)
    }
}

impl std::ops::Deref for RgbaImage {
    type Target = strassen_media::RgbaImage;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for RgbaImage {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Predicted soft alpha matte in both `[0.0, 1.0]` `f32` and `[0, 255]` `u8` representations,
/// delegated to [`strassen_media::AlphaMatte`].
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaMatte(pub strassen_media::AlphaMatte);

impl AlphaMatte {
    /// Construct a validated [`AlphaMatte`] from `[H * W]` `f32` probabilities (clamped to `[0, 1]`).
    pub fn from_f32(width: usize, height: usize, alpha_f32: Vec<f32>) -> Result<Self> {
        strassen_media::AlphaMatte::from_f32(width, height, alpha_f32)
            .map(Self)
            .map_err(media_err)
    }

    /// Validate that `width > 0`, `height > 0`, and both alpha planes have length `width * height`.
    pub fn validate(&self) -> Result<()> {
        self.0.validate().map_err(media_err)
    }
}

impl std::ops::Deref for AlphaMatte {
    type Target = strassen_media::AlphaMatte;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for AlphaMatte {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Complete output of [`remove_background`] / [`remove_background_with_fn`].
#[derive(Debug, Clone, PartialEq)]
pub struct BackgroundRemovalOutput {
    pub alpha: AlphaMatte,
    pub rgba_cutout: RgbaImage,
    pub white_composite: RgbImage,
}

/// Bilinear resize of a single-channel `[in_h, in_w]` `f32` plane (`align_corners = false`,
/// matching Pillow `Image.Resampling.BILINEAR`).
pub fn resize_bilinear_plane(
    plane: &[f32],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
) -> Result<Vec<f32>> {
    strassen_media::resize::bilinear_interpolate_planes_f32(
        plane, 1, in_h, in_w, out_h, out_w, false,
    )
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
/// into NCHW `[1, 3, input_size, input_size]` `f32` (`packages/birefnet/birefnet/model.py`).
pub fn preprocess_rgb_imagenet(
    image: &RgbImage,
    input_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<Vec<f32>> {
    if input_size == 0 {
        return Err(Error::Config(
            "preprocess_rgb_imagenet input_size must be >= 1".into(),
        ));
    }
    let resized = resize_bilinear_rgb8(image, input_size, input_size)?;
    strassen_media::image::rgb8_to_nchw_imagenet(&resized.data, input_size, input_size, mean, std)
        .map_err(media_err)
}

/// Build an RGBA8 cutout combining `image`'s RGB pixels with `alpha.alpha_u8`.
pub fn composite_rgba_cutout(image: &RgbImage, alpha: &AlphaMatte) -> Result<RgbaImage> {
    strassen_media::mask::composite_rgba_cutout(&image.0, &alpha.0)
        .map(RgbaImage)
        .map_err(media_err)
}

/// Alpha-composite `image` over a solid `bg_rgb` color using `alpha.alpha_u8`.
pub fn composite_on_rgb(image: &RgbImage, alpha: &AlphaMatte, bg_rgb: [u8; 3]) -> Result<RgbImage> {
    strassen_media::mask::composite_on_rgb(&image.0, &alpha.0, bg_rgb)
        .map(RgbImage)
        .map_err(media_err)
}

/// Alpha-composite `image` onto a solid white (`[255, 255, 255]`) background.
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
    let resized_alpha = resize_bilinear_plane(&raw_alpha, s, s, image.width, image.height)?;
    AlphaMatte::from_f32(image.width, image.height, resized_alpha)
}

/// Predict only the resized [`AlphaMatte`] running [`BiRefNet`] through `strassen::author`.
pub fn predict_alpha(
    model: &mut BiRefNet,
    image: &RgbImage,
    vram_cap: Option<u64>,
) -> Result<AlphaMatte> {
    let cfg = model.config.clone();
    predict_alpha_with_fn(image, &cfg, |nchw, s| {
        let (alpha, _outcome) = model.forward_alpha_nchw(nchw, s, s, vram_cap)?;
        Ok(alpha)
    })
}

/// End-to-end background removal pipeline parameterized by an alpha-prediction callback.
pub fn remove_background_with_fn(
    image: &RgbImage,
    cfg: &BiRefNetConfig,
    run_alpha: impl FnOnce(&[f32], usize) -> Result<Vec<f32>>,
) -> Result<BackgroundRemovalOutput> {
    let alpha = predict_alpha_with_fn(image, cfg, run_alpha)?;
    let rgba_cutout = composite_rgba_cutout(image, &alpha)?;
    let white_composite = composite_on_white(image, &alpha)?;
    Ok(BackgroundRemovalOutput {
        alpha,
        rgba_cutout,
        white_composite,
    })
}

/// High-level `remove_background` pipeline running [`BiRefNet`] through `strassen::author`.
pub fn remove_background(
    model: &mut BiRefNet,
    image: &RgbImage,
    vram_cap: Option<u64>,
) -> Result<BackgroundRemovalOutput> {
    let cfg = model.config.clone();
    remove_background_with_fn(image, &cfg, |nchw, s| {
        let (alpha, _outcome) = model.forward_alpha_nchw(nchw, s, s, vram_cap)?;
        Ok(alpha)
    })
}
