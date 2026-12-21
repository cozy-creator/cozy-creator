//! `AutoencoderKLConv3D` (32-channel, 16× spatial, 4× temporal DCAE 3D VAE) for `Hunyuan-Image-3`
//! on `strassen::author::Net`.
//!
//! Strictly `#![forbid(unsafe_code)]`, 100% CUDA-bound ops (zero `Permute` — space-to-depth and
//! depth-to-space use exact rank-6 `reshape` + `slice` + `concat`; `mid.attn_1` single-head
//! `head_dim = 1024` SDPA runs tiled in exact FP32 between `pre` and `post` graphs).

use strassen::author::{
    AuthorError, AuthorResult, BiasMode, Net, Value, WeightResolver, decode_f32_slice,
    encode_f32_slice,
};
use strassen::exec::{OpGraph, TensorDesc};
use strassen::{DType, Error, Result};
use strassen_components::hires::{compute_tile_ranges, raised_cosine_tile_weight_1d};

use crate::config::Vae3dConfig;
use crate::unet_proj::repeat_axis;

/// Default spatial tile side length in latent pixels for 3D VAE tiled encode/decode
/// (`64` latents = `1024×1024 px` at `ffactor_spatial = 16`).
pub const HUNYUAN_VAE_TILE_LATENT: usize = 64;

/// Default spatial tile overlap in latent pixels for 3D VAE tiled encode/decode
/// (`16` latents = `256 px` at `ffactor_spatial = 16`).
pub const HUNYUAN_VAE_TILE_OVERLAP_LATENT: usize = 16;

/// Apply 2D `GroupNorm` over 5D `[B, C, T, H, W]` by reshaping to `[B, C, T * H, W]`.
fn group_norm_5d<'p>(
    net: &Net<'p>,
    name: &str,
    x: Value<'p>,
    groups: usize,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let s = net.shape(x)?;
    let (b, c, t, h, w) = (s[0], s[1], s[2], s[3], s[4]);
    let x4 = net.reshape(x, vec![b, c, t * h, w])?;
    let y4 = net.group_norm(name, x4, groups, eps)?;
    net.reshape(y4, vec![b, c, t, h, w])
}

/// 3D ResNet block (`norm1 -> silu -> conv1 -> norm2 -> silu -> conv2 + shortcut`).
fn resnet_block_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    in_channels: usize,
    out_channels: usize,
    groups: usize,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let h1 = group_norm_5d(net, "norm1", x, groups, eps)?;
    let h1 = net.silu(h1)?;
    let h1 = net.conv3d_grouped(
        "conv1",
        h1,
        out_channels,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )?;
    let h2 = group_norm_5d(net, "norm2", h1, groups, eps)?;
    let h2 = net.silu(h2)?;
    let h2 = net.conv3d_grouped(
        "conv2",
        h2,
        out_channels,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )?;
    let skip = if in_channels != out_channels {
        net.conv3d_grouped(
            "nin_shortcut",
            x,
            out_channels,
            [1, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
            1,
            BiasMode::Required,
        )?
    } else {
        x
    };
    net.add(h2, skip)
}

/// Space-to-depth rearrange matching
/// `einops.rearrange(x, "b c (f r1) (h r2) (w r3) -> b (r1 r2 r3 c) f h w")`
/// using ONLY CUDA-bound `reshape` + `slice` + `concat` (zero `Permute`!).
fn space_to_depth_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    r1: usize,
    r2: usize,
    r3: usize,
) -> AuthorResult<Value<'p>> {
    let s = net.shape(x)?;
    let (b, c, t, h, w) = (s[0], s[1], s[2], s[3], s[4]);
    if !t.is_multiple_of(r1) || !h.is_multiple_of(r2) || !w.is_multiple_of(r3) {
        return Err(AuthorError::InvalidShape {
            op: "space_to_depth_3d".to_owned(),
            detail: format!("shape [{b},{c},{t},{h},{w}] not divisible by ({r1},{r2},{r3})"),
        });
    }
    let (f_out, h_out, w_out) = (t / r1, h / r2, w / r3);
    let mut cur = x;
    let mut cur_c = c;

    if r3 > 1 {
        let x6 = net.reshape(cur, vec![b, cur_c, t, h, w_out, r3])?;
        let mut parts = Vec::with_capacity(r3);
        for i in 0..r3 {
            let sl = net.slice(x6, 5, i, 1)?;
            parts.push(net.reshape(sl, vec![b, cur_c, t, h, w_out])?);
        }
        cur = net.concat(&parts, 1)?;
        cur_c *= r3;
    }
    if r2 > 1 {
        let x6 = net.reshape(cur, vec![b, cur_c, t, h_out, r2, w_out])?;
        let mut parts = Vec::with_capacity(r2);
        for i in 0..r2 {
            let sl = net.slice(x6, 4, i, 1)?;
            parts.push(net.reshape(sl, vec![b, cur_c, t, h_out, w_out])?);
        }
        cur = net.concat(&parts, 1)?;
        cur_c *= r2;
    }
    if r1 > 1 {
        let x6 = net.reshape(cur, vec![b, cur_c, f_out, r1, h_out, w_out])?;
        let mut parts = Vec::with_capacity(r1);
        for i in 0..r1 {
            let sl = net.slice(x6, 3, i, 1)?;
            parts.push(net.reshape(sl, vec![b, cur_c, f_out, h_out, w_out])?);
        }
        cur = net.concat(&parts, 1)?;
    }
    Ok(cur)
}

/// Depth-to-space rearrange matching
/// `einops.rearrange(x, "b (r1 r2 r3 c) f h w -> b c (f r1) (h r2) (w r3)")`
/// using ONLY CUDA-bound `reshape` + `slice` + `concat` (zero `Permute`!).
fn depth_to_space_3d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    r1: usize,
    r2: usize,
    r3: usize,
) -> AuthorResult<Value<'p>> {
    let s = net.shape(x)?;
    let (b, c_in, f_in, h_in, w_in) = (s[0], s[1], s[2], s[3], s[4]);
    let factor = r1 * r2 * r3;
    if !c_in.is_multiple_of(factor) {
        return Err(AuthorError::InvalidShape {
            op: "depth_to_space_3d".to_owned(),
            detail: format!("channels {c_in} not divisible by {factor}"),
        });
    }
    let mut cur = x;
    let mut cur_c = c_in;
    let mut cur_f = f_in;
    let mut cur_h = h_in;

    if r1 > 1 {
        let next_c = cur_c / r1;
        let x6 = net.reshape(cur, vec![b, r1, next_c, cur_f, cur_h, w_in])?;
        let mut parts = Vec::with_capacity(r1);
        for i in 0..r1 {
            let sl = net.slice(x6, 1, i, 1)?;
            parts.push(net.reshape(sl, vec![b, next_c, cur_f, 1, cur_h, w_in])?);
        }
        let cat = net.concat(&parts, 3)?;
        cur_f *= r1;
        cur = net.reshape(cat, vec![b, next_c, cur_f, cur_h, w_in])?;
        cur_c = next_c;
    }
    if r2 > 1 {
        let next_c = cur_c / r2;
        let x6 = net.reshape(cur, vec![b, r2, next_c, cur_f, cur_h, w_in])?;
        let mut parts = Vec::with_capacity(r2);
        for i in 0..r2 {
            let sl = net.slice(x6, 1, i, 1)?;
            parts.push(net.reshape(sl, vec![b, next_c, cur_f, cur_h, 1, w_in])?);
        }
        let cat = net.concat(&parts, 4)?;
        cur_h *= r2;
        cur = net.reshape(cat, vec![b, next_c, cur_f, cur_h, w_in])?;
        cur_c = next_c;
    }
    if r3 > 1 {
        let next_c = cur_c / r3;
        let x6 = net.reshape(cur, vec![b, r3, next_c, cur_f, cur_h, w_in])?;
        let mut parts = Vec::with_capacity(r3);
        for i in 0..r3 {
            let sl = net.slice(x6, 1, i, 1)?;
            parts.push(net.reshape(sl, vec![b, next_c, cur_f, cur_h, w_in, 1])?);
        }
        let cat = net.concat(&parts, 5)?;
        cur = net.reshape(cat, vec![b, next_c, cur_f, cur_h, w_in * r3])?;
    }
    Ok(cur)
}

/// Mean-pool channel groups: `[B, out_c * group_size, T, H, W] -> [B, out_c, T, H, W]`.
fn channel_group_mean_5d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    out_c: usize,
    group_size: usize,
) -> AuthorResult<Value<'p>> {
    if group_size == 1 {
        return Ok(x);
    }
    let s = net.shape(x)?;
    let (b, c, t, h, w) = (s[0], s[1], s[2], s[3], s[4]);
    if c != out_c * group_size {
        return Err(AuthorError::InvalidShape {
            op: "channel_group_mean_5d".to_owned(),
            detail: format!("channels {c} != {out_c} * {group_size}"),
        });
    }
    let reshaped = net.reshape(x, vec![b, out_c, group_size, t, h, w])?;
    let mut acc = net.reshape(net.slice(reshaped, 2, 0, 1)?, vec![b, out_c, t, h, w])?;
    for g in 1..group_size {
        let sl = net.reshape(net.slice(reshaped, 2, g, 1)?, vec![b, out_c, t, h, w])?;
        acc = net.add(acc, sl)?;
    }
    net.scale(acc, 1.0 / (group_size as f32))
}

/// Repeat every channel `repeats` times along `dim = 1` (`x.repeat_interleave(repeats, dim=1)`).
fn repeat_interleave_channels_5d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    repeats: usize,
) -> AuthorResult<Value<'p>> {
    if repeats == 1 {
        return Ok(x);
    }
    let s = net.shape(x)?;
    let (b, c, t, h, w) = (s[0], s[1], s[2], s[3], s[4]);
    let expanded = net.reshape(x, vec![b, c, 1, t, h, w])?;
    let rep = repeat_axis(net, expanded, 2, repeats)?;
    net.reshape(rep, vec![b, c * repeats, t, h, w])
}

/// DCAE 3D downsampler (`conv` + space-to-depth + channel-group mean shortcut).
fn downsample_dcae_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    in_channels: usize,
    out_channels: usize,
    add_temporal_downsample: bool,
) -> AuthorResult<Value<'p>> {
    let r1 = if add_temporal_downsample { 2 } else { 1 };
    let factor = r1 * 4;
    if !out_channels.is_multiple_of(factor) {
        return Err(AuthorError::InvalidShape {
            op: "downsample_dcae".to_owned(),
            detail: format!("out_channels {out_channels} not divisible by factor {factor}"),
        });
    }
    let group_size = (factor * in_channels) / out_channels;
    let conv_out = net.conv3d_grouped(
        "conv",
        x,
        out_channels / factor,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )?;
    let y = space_to_depth_3d_net(net, conv_out, r1, 2, 2)?;
    let shortcut = space_to_depth_3d_net(net, x, r1, 2, 2)?;
    let shortcut = channel_group_mean_5d_net(net, shortcut, out_channels, group_size)?;
    net.add(y, shortcut)
}

/// DCAE 3D upsampler (`conv` + depth-to-space + `repeat_interleave` shortcut).
fn upsample_dcae_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    in_channels: usize,
    out_channels: usize,
    add_temporal_upsample: bool,
) -> AuthorResult<Value<'p>> {
    let r1 = if add_temporal_upsample { 2 } else { 1 };
    let factor = r1 * 4;
    let repeats = (factor * out_channels) / in_channels;
    let conv_out = net.conv3d_grouped(
        "conv",
        x,
        out_channels * factor,
        [3, 3, 3],
        [1, 1, 1],
        [1, 1, 1],
        1,
        BiasMode::Required,
    )?;
    let y = depth_to_space_3d_net(net, conv_out, r1, 2, 2)?;
    let shortcut = repeat_interleave_channels_5d_net(net, x, repeats)?;
    let shortcut = depth_to_space_3d_net(net, shortcut, r1, 2, 2)?;
    net.add(y, shortcut)
}

/// Record `mid.attn_1.{norm, q, k, v}` projections returning `(q, k, v)` (`[B, C, T, H, W]`).
fn mid_attn_qkv_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    channels: usize,
    groups: usize,
    eps: f32,
) -> AuthorResult<(Value<'p>, Value<'p>, Value<'p>)> {
    let xn = group_norm_5d(net, "norm", x, groups, eps)?;
    let q = net.conv3d_grouped("q", xn, channels, [1, 1, 1], [1, 1, 1], [0, 0, 0], 1, BiasMode::Required)?;
    let k = net.conv3d_grouped("k", xn, channels, [1, 1, 1], [1, 1, 1], [0, 0, 0], 1, BiasMode::Required)?;
    let v = net.conv3d_grouped("v", xn, channels, [1, 1, 1], [1, 1, 1], [0, 0, 0], 1, BiasMode::Required)?;
    Ok((q, k, v))
}

/// Exact FP32 tiled single-head SDPA on `[B, C, S]` tensors (`mid.attn_1`, `head_dim = C = 1024`).
/// Matches `AutoencoderKLConv3D`'s `AttnBlock3d` (`scale = 1 / sqrt(C)`) with zero unbound ops.
pub fn single_head_sdpa_bcs_bytes(
    q_bytes: &[u8],
    k_bytes: &[u8],
    v_bytes: &[u8],
    b: usize,
    c: usize,
    seq: usize,
    dtype: DType,
) -> Result<Vec<u8>> {
    let q_f32 = decode_f32_slice(q_bytes, dtype).map_err(|e| Error::Config(e.to_string()))?;
    let k_f32 = decode_f32_slice(k_bytes, dtype).map_err(|e| Error::Config(e.to_string()))?;
    let v_f32 = decode_f32_slice(v_bytes, dtype).map_err(|e| Error::Config(e.to_string()))?;
    let expected = b * c * seq;
    if q_f32.len() != expected || k_f32.len() != expected || v_f32.len() != expected {
        return Err(Error::Config(format!(
            "single_head_sdpa_bcs_bytes len mismatch: expected {expected}"
        )));
    }
    let scale = 1.0_f32 / (c.max(1) as f32).sqrt();
    let mut out_bcs = vec![0.0_f32; expected];

    // Transpose each batch item `[C, S]` -> `[S, C]` contiguous rows for SIMD-friendly inner dot.
    let mut q_sc = vec![0.0_f32; seq * c];
    let mut k_sc = vec![0.0_f32; seq * c];
    let mut v_sc = vec![0.0_f32; seq * c];
    let mut scores = vec![0.0_f32; seq];
    let mut acc_row = vec![0.0_f32; c];

    for bi in 0..b {
        let base = bi * c * seq;
        for ci in 0..c {
            let plane = base + ci * seq;
            for si in 0..seq {
                let sc_idx = si * c + ci;
                q_sc[sc_idx] = q_f32[plane + si];
                k_sc[sc_idx] = k_f32[plane + si];
                v_sc[sc_idx] = v_f32[plane + si];
            }
        }

        for qi in 0..seq {
            let q_row = &q_sc[qi * c..(qi + 1) * c];
            let mut max_s = f32::NEG_INFINITY;
            for (ki, score_slot) in scores.iter_mut().enumerate().take(seq) {
                let k_row = &k_sc[ki * c..(ki + 1) * c];
                let mut dot = 0.0_f32;
                for d in 0..c {
                    dot += q_row[d] * k_row[d];
                }
                let s = dot * scale;
                *score_slot = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0_f32;
            for score_slot in &mut scores {
                let e = (*score_slot - max_s).exp();
                *score_slot = e;
                sum_exp += e;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0_f32 / sum_exp } else { 0.0 };
            acc_row.fill(0.0);
            for (ki, &p_raw) in scores.iter().enumerate().take(seq) {
                let p = p_raw * inv_sum;
                let v_row = &v_sc[ki * c..(ki + 1) * c];
                for d in 0..c {
                    acc_row[d] += p * v_row[d];
                }
            }
            for ci in 0..c {
                out_bcs[base + ci * seq + qi] = acc_row[ci];
            }
        }
    }

    encode_f32_slice(&out_bcs, dtype).map_err(|e| Error::Config(e.to_string()))
}

/// Record 3D VAE Encoder Pre-Mid graph: `conv_in -> down levels -> mid.block_1 -> mid.attn_1.{norm,q,k,v}`.
/// Input: `image [B, in_channels, H, W]`.
/// Outputs: `[h_mid, q, k, v]` (each `[B, last_ch, T_mid, H_mid, W_mid]`).
pub fn record_hunyuan_vae_encoder_pre_graph(
    cfg: &Vae3dConfig,
    batch: usize,
    h: usize,
    w: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "image",
        TensorDesc::contiguous(vec![batch, cfg.in_channels, h, w], dtype),
    )];
    Net::record_multi(&descs, resolver, |net, ins| {
        let enc = net.sub("vae").sub("encoder");
        let x5 = enc.reshape(ins[0], vec![batch, cfg.in_channels, 1, h, w])?;
        let x_rep = if cfg.ffactor_temporal > 1 {
            repeat_axis(&enc, x5, 2, cfg.ffactor_temporal)?
        } else {
            x5
        };

        let mut cur = enc.conv3d_grouped(
            "conv_in",
            x_rep,
            cfg.block_out_channels[0],
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            1,
            BiasMode::Required,
        )?;

        let log2_spatial = (cfg.ffactor_spatial as f64).log2().round() as usize;
        let log2_s_over_t =
            ((cfg.ffactor_spatial / cfg.ffactor_temporal) as f64).log2().round() as usize;

        let mut block_in = cfg.block_out_channels[0];
        let down = enc.sub("down");
        for (i_level, &ch) in cfg.block_out_channels.iter().enumerate() {
            let lv = down.sub(i_level.to_string());
            let blk_sub = lv.sub("block");
            for b_idx in 0..cfg.layers_per_block {
                cur = resnet_block_3d_net(
                    &blk_sub.sub(b_idx.to_string()),
                    cur,
                    block_in,
                    ch,
                    cfg.norm_num_groups,
                    cfg.norm_eps,
                )?;
                block_in = ch;
            }
            let add_spatial = i_level < log2_spatial;
            let add_temporal = add_spatial && i_level >= log2_s_over_t;
            if add_spatial || add_temporal {
                let next_out = if cfg.downsample_match_channel {
                    cfg.block_out_channels[i_level + 1]
                } else {
                    block_in
                };
                cur = downsample_dcae_net(
                    &lv.sub("downsample"),
                    cur,
                    block_in,
                    next_out,
                    add_temporal,
                )?;
                block_in = next_out;
            }
        }

        let mid = enc.sub("mid");
        let h_mid = resnet_block_3d_net(
            &mid.sub("block_1"),
            cur,
            block_in,
            block_in,
            cfg.norm_num_groups,
            cfg.norm_eps,
        )?;
        let (q, k, v) = mid_attn_qkv_net(
            &mid.sub("attn_1"),
            h_mid,
            block_in,
            cfg.norm_num_groups,
            cfg.norm_eps,
        )?;
        Ok(vec![h_mid, q, k, v])
    })
}

/// Record 3D VAE Encoder Post-Mid graph: `mid.attn_1.proj_out + residual -> mid.block_2 -> norm_out/silu/conv_out + shortcut`.
/// Inputs: `[h_mid, attn_out]` (each `[B, last_ch, T_mid, H_mid, W_mid]`).
/// Output: `[B, 2 * latent_channels, T_mid, H_mid, W_mid]`.
pub fn record_hunyuan_vae_encoder_post_graph(
    cfg: &Vae3dConfig,
    batch: usize,
    t_mid: usize,
    h_mid: usize,
    w_mid: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let last_ch = *cfg.block_out_channels.last().unwrap_or(&16);
    let mid_desc = TensorDesc::contiguous(vec![batch, last_ch, t_mid, h_mid, w_mid], dtype);
    let descs = [("h_mid", mid_desc.clone()), ("attn_out", mid_desc)];
    Net::record(&descs, resolver, |net, ins| {
        let enc = net.sub("vae").sub("encoder");
        let mid = enc.sub("mid");
        let proj = mid.sub("attn_1").conv3d_grouped(
            "proj_out",
            ins[1],
            last_ch,
            [1, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
            1,
            BiasMode::Required,
        )?;
        let cur = mid.add(ins[0], proj)?;
        let cur = resnet_block_3d_net(
            &mid.sub("block_2"),
            cur,
            last_ch,
            last_ch,
            cfg.norm_num_groups,
            cfg.norm_eps,
        )?;

        let out_2c = 2 * cfg.latent_channels;
        let group_size = last_ch / out_2c;
        let shortcut = channel_group_mean_5d_net(&enc, cur, out_2c, group_size)?;
        let out = group_norm_5d(&enc, "norm_out", cur, cfg.norm_num_groups, cfg.norm_eps)?;
        let out = enc.silu(out)?;
        let out = enc.conv3d_grouped(
            "conv_out",
            out,
            out_2c,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            1,
            BiasMode::Required,
        )?;
        enc.add(out, shortcut)
    })
}

/// Record 3D VAE Decoder Pre-Mid graph: `conv_in + repeat_interleave shortcut -> mid.block_1 -> mid.attn_1.{norm,q,k,v}`.
/// Input: `latents [B, latent_channels, H_lat, W_lat]` (already unscaled/unshifted).
/// Outputs: `[h_mid, q, k, v]` (each `[B, first_ch, 1, H_lat, W_lat]`).
pub fn record_hunyuan_vae_decoder_pre_graph(
    cfg: &Vae3dConfig,
    batch: usize,
    h_lat: usize,
    w_lat: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "latents",
        TensorDesc::contiguous(vec![batch, cfg.latent_channels, h_lat, w_lat], dtype),
    )];
    Net::record_multi(&descs, resolver, |net, ins| {
        let dec = net.sub("vae").sub("decoder");
        let first_ch = *cfg.block_out_channels.last().unwrap_or(&16);
        let repeats = first_ch / cfg.latent_channels;

        let z5 = dec.reshape(ins[0], vec![batch, cfg.latent_channels, 1, h_lat, w_lat])?;
        let cur = dec.conv3d_grouped(
            "conv_in",
            z5,
            first_ch,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            1,
            BiasMode::Required,
        )?;
        let shortcut = repeat_interleave_channels_5d_net(&dec, z5, repeats)?;
        let cur = dec.add(cur, shortcut)?;

        let mid = dec.sub("mid");
        let h_mid = resnet_block_3d_net(
            &mid.sub("block_1"),
            cur,
            first_ch,
            first_ch,
            cfg.norm_num_groups,
            cfg.norm_eps,
        )?;
        let (q, k, v) = mid_attn_qkv_net(
            &mid.sub("attn_1"),
            h_mid,
            first_ch,
            cfg.norm_num_groups,
            cfg.norm_eps,
        )?;
        Ok(vec![h_mid, q, k, v])
    })
}

/// Record 3D VAE Decoder Post-Mid graph: `mid.attn_1.proj_out + residual -> mid.block_2 -> up levels -> norm_out/silu/conv_out -> last frame`.
/// Inputs: `[h_mid, attn_out]` (each `[B, first_ch, 1, H_lat, W_lat]`).
/// Output: `[B, out_channels, H_lat * ffactor_spatial, W_lat * ffactor_spatial]`.
pub fn record_hunyuan_vae_decoder_post_graph(
    cfg: &Vae3dConfig,
    batch: usize,
    h_lat: usize,
    w_lat: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let rev_channels: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
    let first_ch = rev_channels[0];
    let mid_desc = TensorDesc::contiguous(vec![batch, first_ch, 1, h_lat, w_lat], dtype);
    let descs = [("h_mid", mid_desc.clone()), ("attn_out", mid_desc)];
    Net::record(&descs, resolver, |net, ins| {
        let dec = net.sub("vae").sub("decoder");
        let mid = dec.sub("mid");
        let proj = mid.sub("attn_1").conv3d_grouped(
            "proj_out",
            ins[1],
            first_ch,
            [1, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
            1,
            BiasMode::Required,
        )?;
        let cur = mid.add(ins[0], proj)?;
        let mut cur = resnet_block_3d_net(
            &mid.sub("block_2"),
            cur,
            first_ch,
            first_ch,
            cfg.norm_num_groups,
            cfg.norm_eps,
        )?;

        let log2_spatial = (cfg.ffactor_spatial as f64).log2().round() as usize;
        let log2_temporal = (cfg.ffactor_temporal as f64).log2().round() as usize;
        let mut block_in = first_ch;
        let up = dec.sub("up");
        for (i_level, &ch) in rev_channels.iter().enumerate() {
            let lv = up.sub(i_level.to_string());
            let blk_sub = lv.sub("block");
            for b_idx in 0..=cfg.layers_per_block {
                cur = resnet_block_3d_net(
                    &blk_sub.sub(b_idx.to_string()),
                    cur,
                    block_in,
                    ch,
                    cfg.norm_num_groups,
                    cfg.norm_eps,
                )?;
                block_in = ch;
            }
            let add_spatial = i_level < log2_spatial;
            let add_temporal = i_level < log2_temporal;
            if add_spatial || add_temporal {
                let next_out = if cfg.upsample_match_channel {
                    rev_channels[i_level + 1]
                } else {
                    block_in
                };
                cur = upsample_dcae_net(
                    &lv.sub("upsample"),
                    cur,
                    block_in,
                    next_out,
                    add_temporal,
                )?;
                block_in = next_out;
            }
        }

        cur = group_norm_5d(&dec, "norm_out", cur, cfg.norm_num_groups, cfg.norm_eps)?;
        cur = dec.silu(cur)?;
        cur = dec.conv3d_grouped(
            "conv_out",
            cur,
            cfg.out_channels,
            [3, 3, 3],
            [1, 1, 1],
            [1, 1, 1],
            1,
            BiasMode::Required,
        )?;
        let s = dec.shape(cur)?;
        let (ob, oc, ot, oh, ow) = (s[0], s[1], s[2], s[3], s[4]);
        let last_frame = dec.slice(cur, 2, ot - 1, 1)?;
        dec.reshape(last_frame, vec![ob, oc, oh, ow])
    })
}

/// Apply posterior mean / reparameterized sampling + `shift_factor` / `scaling_factor` to
/// encoder post-mid output `[B, 2 * latent_channels, 1, h_lat, w_lat]` -> `[B, latent_channels, h_lat, w_lat]` FP32.
pub(crate) fn finalize_vae_encoder_posterior_f32(
    cfg: &Vae3dConfig,
    raw_2c_bytes: &[u8],
    b: usize,
    h_lat: usize,
    w_lat: usize,
    dtype: DType,
    sample_noise_f32: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let raw_f32 = decode_f32_slice(raw_2c_bytes, dtype).map_err(|e| Error::Config(e.to_string()))?;
    let c = cfg.latent_channels;
    let hw = h_lat * w_lat;
    let mut out = vec![0.0_f32; b * c * hw];

    for bi in 0..b {
        let mean_base = bi * (2 * c) * hw;
        let logvar_base = mean_base + c * hw;
        let dst_base = bi * c * hw;
        for idx in 0..(c * hw) {
            let mut val = raw_f32[mean_base + idx];
            if let Some(noise) = sample_noise_f32 {
                let lv = raw_f32[logvar_base + idx].clamp(-30.0, 20.0);
                val += (0.5 * lv).exp() * noise[dst_base + idx];
            }
            if let Some(shift) = cfg.shift_factor {
                val -= shift;
            }
            if let Some(scale) = cfg.scaling_factor {
                val *= scale;
            }
            out[dst_base + idx] = val;
        }
    }
    Ok(out)
}

/// Unscale and unshift latent FP32 values before 3D VAE decode (`z / scale + shift`).
pub(crate) fn unscale_vae_latents_f32(cfg: &Vae3dConfig, latents_f32: &[f32]) -> Vec<f32> {
    let inv_scale = cfg
        .scaling_factor
        .filter(|&s| (s - 1.0).abs() > 1e-7)
        .map(|s| 1.0_f32 / s);
    let shift = cfg.shift_factor.filter(|&sh| sh != 0.0);
    latents_f32
        .iter()
        .map(|&v| {
            let mut z = v;
            if let Some(inv) = inv_scale {
                z *= inv;
            }
            if let Some(sh) = shift {
                z += sh;
            }
            z
        })
        .collect()
}

/// Spatial overlap-tiled 3D VAE encoder helper with C1 raised-cosine seam blending.
/// Calls `encode_tile(&tile_img_f32, tile_noise_f32.as_deref(), tile_ph, tile_pw)` for each tile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_vae_tiled_f32_with<F>(
    cfg: &Vae3dConfig,
    img_host: &[f32],
    b: usize,
    h: usize,
    w: usize,
    sample_noise: Option<&[f32]>,
    tile_lat: usize,
    overlap_lat: usize,
    mut check_cancel: impl FnMut() -> Result<()>,
    mut encode_tile: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], Option<&[f32]>, usize, usize) -> Result<Vec<f32>>,
{
    if tile_lat == 0 || overlap_lat >= tile_lat {
        return Err(Error::Config(format!(
            "HunyuanVaeEncoder invalid tile config: tile_lat={tile_lat}, overlap_lat={overlap_lat}"
        )));
    }
    let scale = cfg.ffactor_spatial;
    if scale == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
        return Err(Error::Config(format!(
            "HunyuanVaeEncoder image {h}x{w} not divisible by ffactor_spatial={scale}"
        )));
    }
    let c = cfg.in_channels;
    let lat_c = cfg.latent_channels;
    let h_lat = h / scale;
    let w_lat = w / scale;
    if h_lat <= tile_lat && w_lat <= tile_lat {
        return encode_tile(img_host, sample_noise, h, w);
    }

    let y_ranges = compute_tile_ranges(h_lat, tile_lat, overlap_lat);
    let x_ranges = compute_tile_ranges(w_lat, tile_lat, overlap_lat);
    let mut acc = vec![0.0_f64; b * lat_c * h_lat * w_lat];
    let mut wsum = vec![0.0_f64; h_lat * w_lat];

    for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
        let th = y1 - y0;
        let py0 = y0 * scale;
        let tile_ph = th * scale;
        let top_ov = if yi > 0 { y_ranges[yi - 1].1.saturating_sub(y0) } else { 0 };
        let bot_ov = if yi + 1 < y_ranges.len() { y1.saturating_sub(y_ranges[yi + 1].0) } else { 0 };
        let wy_vec = raised_cosine_tile_weight_1d(th, top_ov, bot_ov);

        for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
            check_cancel()?;
            let tw = x1 - x0;
            let px0 = x0 * scale;
            let tile_pw = tw * scale;
            let left_ov = if xi > 0 { x_ranges[xi - 1].1.saturating_sub(x0) } else { 0 };
            let right_ov = if xi + 1 < x_ranges.len() { x1.saturating_sub(x_ranges[xi + 1].0) } else { 0 };
            let wx_vec = raised_cosine_tile_weight_1d(tw, left_ov, right_ov);

            let mut tile_img = vec![0.0_f32; b * c * tile_ph * tile_pw];
            for bi in 0..b {
                for ci in 0..c {
                    let src_plane = (bi * c + ci) * h;
                    let dst_plane = (bi * c + ci) * tile_ph;
                    for py in 0..tile_ph {
                        let src_row = (src_plane + (py0 + py)) * w + px0;
                        let dst_row = (dst_plane + py) * tile_pw;
                        tile_img[dst_row..dst_row + tile_pw]
                            .copy_from_slice(&img_host[src_row..src_row + tile_pw]);
                    }
                }
            }
            let tile_noise = sample_noise.map(|nh| {
                let mut buf = vec![0.0_f32; b * lat_c * th * tw];
                for bi in 0..b {
                    for ci in 0..lat_c {
                        let src_plane = (bi * lat_c + ci) * h_lat;
                        let dst_plane = (bi * lat_c + ci) * th;
                        for ty in 0..th {
                            let src_row = (src_plane + (y0 + ty)) * w_lat + x0;
                            let dst_row = (dst_plane + ty) * tw;
                            buf[dst_row..dst_row + tw]
                                .copy_from_slice(&nh[src_row..src_row + tw]);
                        }
                    }
                }
                buf
            });

            let tile_lat_f32 = encode_tile(&tile_img, tile_noise.as_deref(), tile_ph, tile_pw)?;
            for (ty, &wy_val) in wy_vec.iter().enumerate().take(th) {
                let gy = y0 + ty;
                let wy = f64::from(wy_val);
                for (tx, &wx_val) in wx_vec.iter().enumerate().take(tw) {
                    let gx = x0 + tx;
                    let wt = wy * f64::from(wx_val);
                    wsum[gy * w_lat + gx] += wt;
                    for bi in 0..b {
                        for ci in 0..lat_c {
                            let src_idx = ((bi * lat_c + ci) * th + ty) * tw + tx;
                            let dst_idx = ((bi * lat_c + ci) * h_lat + gy) * w_lat + gx;
                            acc[dst_idx] += f64::from(tile_lat_f32[src_idx]) * wt;
                        }
                    }
                }
            }
        }
    }

    let mut out_f32 = vec![0.0_f32; b * lat_c * h_lat * w_lat];
    for bi in 0..b {
        for ci in 0..lat_c {
            for gy in 0..h_lat {
                for gx in 0..w_lat {
                    let idx = ((bi * lat_c + ci) * h_lat + gy) * w_lat + gx;
                    out_f32[idx] = (acc[idx] / wsum[gy * w_lat + gx]) as f32;
                }
            }
        }
    }
    Ok(out_f32)
}

/// Spatial overlap-tiled 3D VAE decoder helper with C1 raised-cosine seam blending.
/// Calls `decode_tile(&tile_z_f32, th, tw)` for each tile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_vae_tiled_f32_with<F>(
    cfg: &Vae3dConfig,
    z_host: &[f32],
    b: usize,
    h_lat: usize,
    w_lat: usize,
    tile_lat: usize,
    overlap_lat: usize,
    mut check_cancel: impl FnMut() -> Result<()>,
    mut decode_tile: F,
) -> Result<Vec<f32>>
where
    F: FnMut(&[f32], usize, usize) -> Result<Vec<f32>>,
{
    if tile_lat == 0 || overlap_lat >= tile_lat {
        return Err(Error::Config(format!(
            "HunyuanVaeDecoder invalid tile config: tile_lat={tile_lat}, overlap_lat={overlap_lat}"
        )));
    }
    if h_lat <= tile_lat && w_lat <= tile_lat {
        return decode_tile(z_host, h_lat, w_lat);
    }

    let z_c = cfg.latent_channels;
    let out_c = cfg.out_channels;
    let scale = cfg.ffactor_spatial;
    let out_h = h_lat * scale;
    let out_w = w_lat * scale;

    let y_ranges = compute_tile_ranges(h_lat, tile_lat, overlap_lat);
    let x_ranges = compute_tile_ranges(w_lat, tile_lat, overlap_lat);
    let mut acc = vec![0.0_f64; b * out_c * out_h * out_w];
    let mut wsum = vec![0.0_f64; out_h * out_w];

    for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
        let th = y1 - y0;
        let py0 = y0 * scale;
        let tile_ph = th * scale;
        let top_ov_px = if yi > 0 { y_ranges[yi - 1].1.saturating_sub(y0) * scale } else { 0 };
        let bot_ov_px = if yi + 1 < y_ranges.len() { y1.saturating_sub(y_ranges[yi + 1].0) * scale } else { 0 };
        let wy_vec = raised_cosine_tile_weight_1d(tile_ph, top_ov_px, bot_ov_px);

        for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
            check_cancel()?;
            let tw = x1 - x0;
            let px0 = x0 * scale;
            let tile_pw = tw * scale;
            let left_ov_px = if xi > 0 { x_ranges[xi - 1].1.saturating_sub(x0) * scale } else { 0 };
            let right_ov_px = if xi + 1 < x_ranges.len() { x1.saturating_sub(x_ranges[xi + 1].0) * scale } else { 0 };
            let wx_vec = raised_cosine_tile_weight_1d(tile_pw, left_ov_px, right_ov_px);

            let mut tile_z = vec![0.0_f32; b * z_c * th * tw];
            for bi in 0..b {
                for ci in 0..z_c {
                    let src_plane = (bi * z_c + ci) * h_lat;
                    let dst_plane = (bi * z_c + ci) * th;
                    for ty in 0..th {
                        let src_row = (src_plane + (y0 + ty)) * w_lat + x0;
                        let dst_row = (dst_plane + ty) * tw;
                        tile_z[dst_row..dst_row + tw]
                            .copy_from_slice(&z_host[src_row..src_row + tw]);
                    }
                }
            }

            let tile_rgb_f32 = decode_tile(&tile_z, th, tw)?;
            for (py, &wy_val) in wy_vec.iter().enumerate().take(tile_ph) {
                let gy = py0 + py;
                let wy = f64::from(wy_val);
                for (px, &wx_val) in wx_vec.iter().enumerate().take(tile_pw) {
                    let gx = px0 + px;
                    let wt = wy * f64::from(wx_val);
                    wsum[gy * out_w + gx] += wt;
                    for bi in 0..b {
                        for ci in 0..out_c {
                            let src_idx = ((bi * out_c + ci) * tile_ph + py) * tile_pw + px;
                            let dst_idx = ((bi * out_c + ci) * out_h + gy) * out_w + gx;
                            acc[dst_idx] += f64::from(tile_rgb_f32[src_idx]) * wt;
                        }
                    }
                }
            }
        }
    }

    let mut out_f32 = vec![0.0_f32; b * out_c * out_h * out_w];
    for bi in 0..b {
        for ci in 0..out_c {
            for gy in 0..out_h {
                for gx in 0..out_w {
                    let idx = ((bi * out_c + ci) * out_h + gy) * out_w + gx;
                    out_f32[idx] = (acc[idx] / wsum[gy * out_w + gx]) as f32;
                }
            }
        }
    }
    Ok(out_f32)
}
