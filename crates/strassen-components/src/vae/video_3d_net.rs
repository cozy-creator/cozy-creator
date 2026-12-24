//! Pure, stateless [`Net`] encoder & decoder for the causal/symmetric 3D Video VAE family
//! (`cr-436` Phase 2), matching [`crate::vae::hunyuan3d`]:
//! - [`HunyuanVae3dVariant::CausalVideo`] (`AutoencoderKLHunyuanVideo`, 248 keys — `kandinsky-6` /
//!   HunyuanVideo / causal 3D family: replicate-padded causal 3D convs, frame-causal mid attention,
//!   causal 3D nearest-neighbor upsampling, `quant_conv` / `post_quant_conv`).
//! - [`HunyuanVae3dVariant::DcaeConv3d`] (`AutoencoderKLConv3D`, 280 keys — `hunyuan-image-3`:
//!   symmetric Conv3d + space-to-depth/depth-to-space DCAE shortcuts, `vae.` prefix).

#![forbid(unsafe_code)]

use strassen::Layout;
use strassen::author::{AuthorError, AuthorResult, Net, Value};
use strassen::exec::{AttentionMask, AttentionParams};

use crate::vae::hunyuan3d::{HunyuanVae3dConfig, HunyuanVae3dVariant};

/// Canonical configuration for stateless [`Net`] 3D Video VAE encode / decode graphs.
pub type Hunyuan3dVaeConfig = HunyuanVae3dConfig;

/// Encode 5D NCDHW `[B, in_channels, T, H, W]` frames into raw posterior moments `[mean, logvar]`.
pub fn hunyuan3d_vae_encode_moments<'g>(net: &Net<'g>, video: Value<'g>, cfg: &Hunyuan3dVaeConfig) -> AuthorResult<Value<'g>> {
    cfg.validate().map_err(AuthorError::Strassen)?;
    let [_, in_c, t, h, w] = shape_5d(net, video, "hunyuan3d_vae_encode")?;
    if in_c != cfg.in_channels || t == 0 || h == 0 || w == 0 || !h.is_multiple_of(cfg.ffactor_spatial) || !w.is_multiple_of(cfg.ffactor_spatial) {
        return Err(AuthorError::InvalidShape {
            op: "hunyuan3d_vae_encode".to_owned(),
            detail: format!("expected [B, {}, T>0, H, W] multiples of {}, got C={in_c}, {t}x{h}x{w}", cfg.in_channels, cfg.ffactor_spatial),
        });
    }
    let is_dcae = cfg.variant == HunyuanVae3dVariant::DcaeConv3d;
    let x_in = if is_dcae && t == 1 && cfg.ffactor_temporal > 1 {
        net.concat(&vec![video; cfg.ffactor_temporal], 2)?
    } else if is_dcae && !t.is_multiple_of(cfg.ffactor_temporal) {
        return Err(AuthorError::InvalidShape { op: "hunyuan3d_vae_encode".to_owned(), detail: format!("DcaeConv3d T={t} not divisible by {}", cfg.ffactor_temporal) });
    } else { video };

    let root = net.sub(cfg.key_prefix.trim_end_matches('.'));
    let enc = root.sub("encoder");
    let mut block_in = cfg.block_out_channels[0];
    let mut cur = conv3d_layer(&enc, "conv_in", x_in, block_in, [3, 3, 3], [1, 1, 1], cfg.variant)?;
    let log2_s = cfg.ffactor_spatial.trailing_zeros() as usize;
    let log2_st = (cfg.ffactor_spatial / cfg.ffactor_temporal).trailing_zeros() as usize;
    let (stage_col, res_pfx) = if is_dcae { ("down", "block") } else { ("down_blocks", "resnets") };

    for (i, &ch) in cfg.block_out_channels.iter().enumerate() {
        let mut next_in = ch;
        let dcae_ds = if is_dcae && i < log2_s {
            let add_t = i >= log2_st;
            let next_c = if cfg.downsample_match_channel { cfg.block_out_channels[i + 1] } else { ch };
            let factor = if add_t { 8 } else { 4 };
            if !next_c.is_multiple_of(factor) || !(factor * ch).is_multiple_of(next_c) {
                return Err(AuthorError::InvalidShape { op: "hunyuan3d_vae_encode".to_owned(), detail: format!("DcaeConv3d downsample {ch}->{next_c} / {factor}") });
            }
            next_in = next_c;
            Some((if add_t { 2 } else { 1 }, next_c, factor, (factor * ch) / next_c))
        } else { None };

        cur = enc.block(i, stage_col, |lv| {
            let (mut h_s, mut r_in) = (cur, block_in);
            for b in 0..cfg.layers_per_block {
                h_s = resnet_3d(&lv.sub(format!("{res_pfx}.{b}")), h_s, r_in, ch, cfg)?;
                r_in = ch;
            }
            if let Some((r1, next_c, factor, grp)) = dcae_ds {
                let c_out = lv.sub("downsample").conv3d("conv", h_s, next_c / factor, [3, 3, 3], [1, 1, 1], [1, 1, 1])?;
                let skip = channel_group_mean_5d(lv, space_to_depth_3d(lv, h_s, r1, 2, 2)?, next_c, grp)?;
                h_s = lv.add(space_to_depth_3d(lv, c_out, r1, 2, 2)?, skip)?;
            } else if !is_dcae && let Some((st, sh, sw)) = cfg.causal_level_factor(i) {
                h_s = conv3d_layer(&lv.sub("downsamplers.0"), "conv", h_s, ch, [3, 3, 3], [st, sh, sw], cfg.variant)?;
            }
            Ok(h_s)
        })?;
        block_in = next_in;
    }

    cur = mid_block_3d(&enc, cur, block_in, cfg)?;
    let (norm_key, two_z) = (if is_dcae { "norm_out" } else { "conv_norm_out" }, 2 * cfg.latent_channels);
    let normed = enc.silu(enc.group_norm(norm_key, cur, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let mut moments = conv3d_layer(&enc, "conv_out", normed, two_z, [3, 3, 3], [1, 1, 1], cfg.variant)?;
    if is_dcae {
        if !block_in.is_multiple_of(two_z) {
            return Err(AuthorError::InvalidShape { op: "hunyuan3d_vae_encode".to_owned(), detail: format!("DcaeConv3d {block_in} not divisible by {two_z}") });
        }
        moments = enc.add(moments, channel_group_mean_5d(&enc, cur, two_z, block_in / two_z)?)?;
    } else {
        moments = root.conv3d("quant_conv", moments, two_z, [1, 1, 1], [1, 1, 1], [0, 0, 0])?;
    }
    Ok(moments)
}

/// Encode 5D NCDHW `[B, in_channels, T, H, W]` frames into scaled posterior mode latents.
pub fn hunyuan3d_vae_encode<'g>(net: &Net<'g>, video: Value<'g>, cfg: &Hunyuan3dVaeConfig) -> AuthorResult<Value<'g>> {
    let moments = hunyuan3d_vae_encode_moments(net, video, cfg)?;
    let mut lat = net.slice(moments, 1, 0, cfg.latent_channels)?;
    if cfg.shift_factor.abs() > 1e-9 { lat = add_scalar(net, lat, -(cfg.shift_factor as f32))?; }
    if (cfg.scaling_factor - 1.0).abs() > 1e-7 { lat = net.scale(lat, cfg.scaling_factor as f32)?; }
    Ok(lat)
}

/// Decode 5D NCDHW `[B, latent_channels, T_lat, H_lat, W_lat]` latents into `[B, out_channels, T_out, H, W]`.
pub fn hunyuan3d_vae_decode<'g>(net: &Net<'g>, latent: Value<'g>, cfg: &Hunyuan3dVaeConfig) -> AuthorResult<Value<'g>> {
    cfg.validate().map_err(AuthorError::Strassen)?;
    let [_, z_c, t_lat, h_lat, w_lat] = shape_5d(net, latent, "hunyuan3d_vae_decode")?;
    if z_c != cfg.latent_channels || t_lat == 0 || h_lat == 0 || w_lat == 0 {
        return Err(AuthorError::InvalidShape {
            op: "hunyuan3d_vae_decode".to_owned(),
            detail: format!("expected [B, {}, T>0, H>0, W>0], got C={z_c}, {t_lat}x{h_lat}x{w_lat}", cfg.latent_channels),
        });
    }
    let is_dcae = cfg.variant == HunyuanVae3dVariant::DcaeConv3d;
    let mut z = latent;
    if (cfg.scaling_factor - 1.0).abs() > 1e-7 { z = net.scale(z, (1.0 / cfg.scaling_factor) as f32)?; }
    if cfg.shift_factor.abs() > 1e-9 { z = add_scalar(net, z, cfg.shift_factor as f32)?; }

    let root = net.sub(cfg.key_prefix.trim_end_matches('.'));
    if !is_dcae {
        z = root.conv3d("post_quant_conv", z, cfg.latent_channels, [1, 1, 1], [1, 1, 1], [0, 0, 0])?;
    }
    let rev: Vec<usize> = cfg.block_out_channels.iter().copied().rev().collect();
    let dec = root.sub("decoder");
    let mut block_in = rev[0];
    let mut cur = conv3d_layer(&dec, "conv_in", z, block_in, [3, 3, 3], [1, 1, 1], cfg.variant)?;
    if is_dcae {
        if !block_in.is_multiple_of(cfg.latent_channels) {
            return Err(AuthorError::InvalidShape { op: "hunyuan3d_vae_decode".to_owned(), detail: format!("DcaeConv3d {block_in} not divisible by {}", cfg.latent_channels) });
        }
        cur = dec.add(cur, repeat_interleave_channels_5d(&dec, z, block_in / cfg.latent_channels)?)?;
    }
    cur = mid_block_3d(&dec, cur, block_in, cfg)?;

    let log2_s = cfg.ffactor_spatial.trailing_zeros() as usize;
    let log2_t = cfg.ffactor_temporal.trailing_zeros() as usize;
    let (stage_col, res_pfx) = if is_dcae { ("up", "block") } else { ("up_blocks", "resnets") };

    for (i, &ch) in rev.iter().enumerate() {
        let mut next_in = ch;
        let dcae_us = if is_dcae && (i < log2_s || i < log2_t) {
            let add_t = i < log2_t;
            let next_c = if cfg.upsample_match_channel { rev[i + 1] } else { ch };
            let factor = if add_t { 8 } else { 4 };
            if !(factor * next_c).is_multiple_of(ch) {
                return Err(AuthorError::InvalidShape { op: "hunyuan3d_vae_decode".to_owned(), detail: format!("DcaeConv3d upsample {ch}->{next_c} / {factor}") });
            }
            next_in = next_c;
            Some((if add_t { 2 } else { 1 }, next_c, factor, (factor * next_c) / ch))
        } else { None };

        cur = dec.block(i, stage_col, |lv| {
            let (mut h_s, mut r_in) = (cur, block_in);
            for b in 0..=cfg.layers_per_block {
                h_s = resnet_3d(&lv.sub(format!("{res_pfx}.{b}")), h_s, r_in, ch, cfg)?;
                r_in = ch;
            }
            if let Some((r1, next_c, factor, rep)) = dcae_us {
                let c_out = lv.sub("upsample").conv3d("conv", h_s, next_c * factor, [3, 3, 3], [1, 1, 1], [1, 1, 1])?;
                let skip = depth_to_space_3d(lv, repeat_interleave_channels_5d(lv, h_s, rep)?, r1, 2, 2)?;
                h_s = lv.add(depth_to_space_3d(lv, c_out, r1, 2, 2)?, skip)?;
            } else if !is_dcae && let Some(factor) = cfg.causal_level_factor(i) {
                let up = causal_upsample_5d(lv, h_s, factor)?;
                h_s = conv3d_layer(&lv.sub("upsamplers.0"), "conv", up, ch, [3, 3, 3], [1, 1, 1], cfg.variant)?;
            }
            Ok(h_s)
        })?;
        block_in = next_in;
    }

    let norm_key = if is_dcae { "norm_out" } else { "conv_norm_out" };
    let normed = dec.silu(dec.group_norm(norm_key, cur, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let mut out = conv3d_layer(&dec, "conv_out", normed, cfg.out_channels, [3, 3, 3], [1, 1, 1], cfg.variant)?;
    if cfg.clamp_output { out = clamp_unit(net, out)?; }
    Ok(out)
}

fn shape_5d<'g>(net: &Net<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 5]> {
    let desc = net.desc(x)?;
    if desc.layout != Layout::Contiguous {
        return Err(AuthorError::InvalidShape { op: op.to_owned(), detail: format!("expected Contiguous 5D, got {:?}", desc.layout) });
    }
    desc.shape.as_slice().try_into().map_err(|_| AuthorError::InvalidShape { op: op.to_owned(), detail: format!("expected 5D NCDHW, got {:?}", desc.shape) })
}

fn add_scalar<'g>(net: &Net<'g>, x: Value<'g>, delta: f32) -> AuthorResult<Value<'g>> {
    let ones = net.two_sigmoid(net.scale(x, 0.0)?)?;
    net.add(x, net.scale(ones, delta)?)
}

fn clamp_unit<'g>(net: &Net<'g>, x: Value<'g>) -> AuthorResult<Value<'g>> {
    net.clamp(x, -1.0, 1.0)
}

fn replicate_pad_5d<'g>(net: &Net<'g>, x: Value<'g>, pt_l: usize, ph: usize, pw: usize) -> AuthorResult<Value<'g>> {
    let mut cur = x;
    if pt_l > 0 {
        let mut parts = vec![net.slice(cur, 2, 0, 1)?; pt_l];
        parts.push(cur);
        cur = net.concat(&parts, 2)?;
    }
    for (axis, pad) in [(3usize, ph), (4usize, pw)] {
        if pad > 0 {
            let dim = net.shape(cur)?[axis];
            let (lo, hi) = (net.slice(cur, axis, 0, 1)?, net.slice(cur, axis, dim - 1, 1)?);
            let mut parts = Vec::with_capacity(2 * pad + 1);
            parts.extend(std::iter::repeat_n(lo, pad));
            parts.push(cur);
            parts.extend(std::iter::repeat_n(hi, pad));
            cur = net.concat(&parts, axis)?;
        }
    }
    Ok(cur)
}

fn conv3d_layer<'g>(net: &Net<'g>, name: &str, x: Value<'g>, oc: usize, k: [usize; 3], st: [usize; 3], v: HunyuanVae3dVariant) -> AuthorResult<Value<'g>> {
    match v {
        HunyuanVae3dVariant::DcaeConv3d => net.conv3d(name, x, oc, k, st, [k[0] / 2, k[1] / 2, k[2] / 2]),
        HunyuanVae3dVariant::CausalVideo => {
            let padded = replicate_pad_5d(net, x, k[0].saturating_sub(1), k[1] / 2, k[2] / 2)?;
            net.sub(name).conv3d("conv", padded, oc, k, st, [0, 0, 0])
        }
    }
}

fn resnet_3d<'g>(net: &Net<'g>, x: Value<'g>, ic: usize, oc: usize, cfg: &Hunyuan3dVaeConfig) -> AuthorResult<Value<'g>> {
    let h = conv3d_layer(net, "conv1", net.silu(net.group_norm("norm1", x, cfg.norm_num_groups, cfg.norm_eps)?)?, oc, [3, 3, 3], [1, 1, 1], cfg.variant)?;
    let h = conv3d_layer(net, "conv2", net.silu(net.group_norm("norm2", h, cfg.norm_num_groups, cfg.norm_eps)?)?, oc, [3, 3, 3], [1, 1, 1], cfg.variant)?;
    let skip = if ic != oc {
        let sc = if cfg.variant == HunyuanVae3dVariant::DcaeConv3d { "nin_shortcut" } else { "conv_shortcut" };
        conv3d_layer(net, sc, x, oc, [1, 1, 1], [1, 1, 1], cfg.variant)?
    } else { x };
    net.add(h, skip)
}

fn mid_block_3d<'g>(net: &Net<'g>, x: Value<'g>, c: usize, cfg: &Hunyuan3dVaeConfig) -> AuthorResult<Value<'g>> {
    let (mid_name, r0, r1, att) = match cfg.variant {
        HunyuanVae3dVariant::DcaeConv3d => ("mid", "block_1", "block_2", "attn_1"),
        HunyuanVae3dVariant::CausalVideo => ("mid_block", "resnets.0", "resnets.1", "attentions.0"),
    };
    net.block_named(mid_name, |mid| {
        let mut h = resnet_3d(&mid.sub(r0), x, c, c, cfg)?;
        if cfg.mid_block_add_attention { h = mid_attn_3d(&mid.sub(att), h, c, cfg)?; }
        resnet_3d(&mid.sub(r1), h, c, c, cfg)
    })
}

fn mid_attn_3d<'g>(net: &Net<'g>, x: Value<'g>, c: usize, cfg: &Hunyuan3dVaeConfig) -> AuthorResult<Value<'g>> {
    let [b, _, t, h, w] = shape_5d(net, x, "mid_attention_3d")?;
    let (spatial, seq) = (h * w, t * h * w);
    let params = AttentionParams { heads: 1, kv_heads: 1, head_dim: c, mask: AttentionMask::Dense, scale: None };
    let proj = match cfg.variant {
        HunyuanVae3dVariant::DcaeConv3d => {
            let xn = net.group_norm("norm", x, cfg.norm_num_groups, cfg.norm_eps)?;
            let to_bshd = |t5: Value<'g>| -> AuthorResult<Value<'g>> {
                net.reshape(net.permute(net.reshape(t5, [b, c, seq])?, &[0, 2, 1])?, [b, seq, 1, c])
            };
            let q = to_bshd(net.conv3d("q", xn, c, [1, 1, 1], [1, 1, 1], [0, 0, 0])?)?;
            let k = to_bshd(net.conv3d("k", xn, c, [1, 1, 1], [1, 1, 1], [0, 0, 0])?)?;
            let v = to_bshd(net.conv3d("v", xn, c, [1, 1, 1], [1, 1, 1], [0, 0, 0])?)?;
            let ao = net.attention(q, k, v, params)?;
            let ao5 = net.reshape(net.permute(net.reshape(ao, [b, seq, c])?, &[0, 2, 1])?, [b, c, t, h, w])?;
            net.conv3d("proj_out", ao5, c, [1, 1, 1], [1, 1, 1], [0, 0, 0])?
        }
        HunyuanVae3dVariant::CausalVideo => {
            let xn = net.group_norm("group_norm", x, cfg.norm_num_groups, cfg.norm_eps)?;
            let toks = net.reshape(net.permute(xn, &[0, 2, 3, 4, 1])?, [b, seq, c])?;
            let q = net.reshape(net.linear_opt_bias("to_q", toks, c)?, [b, seq, 1, c])?;
            let k = net.reshape(net.linear_opt_bias("to_k", toks, c)?, [b, seq, 1, c])?;
            let v = net.reshape(net.linear_opt_bias("to_v", toks, c)?, [b, seq, 1, c])?;
            let ao = if t > 1 {
                let mut frames = Vec::with_capacity(t);
                for ft in 0..t {
                    let qf = net.slice(q, 1, ft * spatial, spatial)?;
                    let kf = net.slice(k, 1, 0, (ft + 1) * spatial)?;
                    let vf = net.slice(v, 1, 0, (ft + 1) * spatial)?;
                    frames.push(net.attention(qf, kf, vf, params.clone())?);
                }
                net.concat(&frames, 1)?
            } else { net.attention(q, k, v, params)? };
            let out_tok = net.sub("to_out").linear_opt_bias("0", net.reshape(ao, [b, seq, c])?, c)?;
            net.permute(net.reshape(out_tok, [b, t, h, w, c])?, &[0, 4, 1, 2, 3])?
        }
    };
    net.add(x, proj)
}

fn causal_upsample_5d<'g>(net: &Net<'g>, x: Value<'g>, (st, sh, sw): (usize, usize, usize)) -> AuthorResult<Value<'g>> {
    let [b, c, t, mut h, mut w] = shape_5d(net, x, "causal_upsample_5d")?;
    let mut cur = x;
    if sw > 1 {
        let ew = net.reshape(cur, [b, c, t, h, w, 1])?;
        cur = net.reshape(net.concat(&vec![ew; sw], 5)?, [b, c, t, h, w * sw])?;
        w *= sw;
    }
    if sh > 1 {
        let eh = net.reshape(cur, [b, c, t, h, 1, w])?;
        cur = net.reshape(net.concat(&vec![eh; sh], 4)?, [b, c, t, h * sh, w])?;
        h *= sh;
    }
    if st > 1 && t > 1 {
        let frame0 = net.slice(cur, 2, 0, 1)?;
        let tail = net.reshape(net.slice(cur, 2, 1, t - 1)?, [b, c, t - 1, 1, h * w])?;
        let tail_up = net.reshape(net.concat(&vec![tail; st], 3)?, [b, c, (t - 1) * st, h, w])?;
        cur = net.concat(&[frame0, tail_up], 2)?;
    }
    Ok(cur)
}

fn channel_group_mean_5d<'g>(net: &Net<'g>, x: Value<'g>, oc: usize, grp: usize) -> AuthorResult<Value<'g>> {
    if grp == 1 { return Ok(x); }
    let [b, _, t, h, w] = shape_5d(net, x, "channel_group_mean_5d")?;
    let grouped = net.reshape(x, [b, oc, grp, t, h, w])?;
    let mut acc = net.slice(grouped, 2, 0, 1)?;
    for g in 1..grp { acc = net.add(acc, net.slice(grouped, 2, g, 1)?)?; }
    net.reshape(net.scale(acc, 1.0 / (grp as f32))?, [b, oc, t, h, w])
}

fn repeat_interleave_channels_5d<'g>(net: &Net<'g>, x: Value<'g>, repeats: usize) -> AuthorResult<Value<'g>> {
    if repeats == 1 { return Ok(x); }
    let [b, c, t, h, w] = shape_5d(net, x, "repeat_interleave_channels_5d")?;
    let exp = net.reshape(x, [b, c, 1, t, h, w])?;
    net.reshape(net.concat(&vec![exp; repeats], 2)?, [b, c * repeats, t, h, w])
}

fn space_to_depth_3d<'g>(net: &Net<'g>, x: Value<'g>, r1: usize, r2: usize, r3: usize) -> AuthorResult<Value<'g>> {
    let [b, mut c, t, h, w] = shape_5d(net, x, "space_to_depth_3d")?;
    let (fo, ho, wo, mut cur) = (t / r1, h / r2, w / r3, x);
    if r3 > 1 { cur = net.reshape(net.permute(net.reshape(cur, [b, c, t, h, wo, r3])?, &[0, 5, 1, 2, 3, 4])?, [b, c * r3, t, h, wo])?; c *= r3; }
    if r2 > 1 { cur = net.reshape(net.permute(net.reshape(cur, [b, c, t, ho, r2, wo])?, &[0, 4, 1, 2, 3, 5])?, [b, c * r2, t, ho, wo])?; c *= r2; }
    if r1 > 1 { cur = net.reshape(net.permute(net.reshape(cur, [b, c, fo, r1, ho, wo])?, &[0, 3, 1, 2, 4, 5])?, [b, r1 * c, fo, ho, wo])?; }
    Ok(cur)
}

fn depth_to_space_3d<'g>(net: &Net<'g>, x: Value<'g>, r1: usize, r2: usize, r3: usize) -> AuthorResult<Value<'g>> {
    let [b, mut c, mut f, mut h, w] = shape_5d(net, x, "depth_to_space_3d")?;
    let mut cur = x;
    if r1 > 1 { c /= r1; cur = net.reshape(net.permute(net.reshape(cur, [b, r1, c, f, h, w])?, &[0, 2, 3, 1, 4, 5])?, [b, c, f * r1, h, w])?; f *= r1; }
    if r2 > 1 { c /= r2; cur = net.reshape(net.permute(net.reshape(cur, [b, r2, c, f, h, w])?, &[0, 2, 3, 4, 1, 5])?, [b, c, f, h * r2, w])?; h *= r2; }
    if r3 > 1 { c /= r3; cur = net.reshape(net.permute(net.reshape(cur, [b, r3, c, f, h, w])?, &[0, 2, 3, 4, 5, 1])?, [b, c, f, h, w * r3])?; }
    Ok(cur)
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::DType;
    use crate::vae::tests::sized_weights;
    use strassen::author::{MemoryWeightResolver, ProbeWeightResolver, WeightResolver};
    use strassen::exec::{ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared};

    #[test]
    fn hunyuan3d_vae_encode_and_decode_bind_cleanly_on_sm120() {
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let check = |g: &strassen::OpGraph, expect: &[usize]| {
            assert_eq!(g.value_desc(g.outputs[0]).unwrap().shape, expect);
            let ladder = compile_plan_ladder_prepared(g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).expect("plans on sm_120");
            for plan in &ladder.plans { bind_cuda_plan(g, plan).expect("binds on sm_120"); }
        };
        for (cfg, vid_shape, lat_shape) in [
            (Hunyuan3dVaeConfig::tiny_causal_video(), [1, 3, 5, 8, 8], [1, 4, 2, 1, 1]),
            (Hunyuan3dVaeConfig::tiny_dcae_conv3d(), [1, 3, 2, 8, 8], [1, 4, 1, 2, 2]),
        ] {
            let vid = TensorDesc::contiguous(vid_shape.to_vec(), DType::Bf16);
            let enc = |r: &dyn WeightResolver| Net::record(&[("video", vid.clone())], r, |n, xs| hunyuan3d_vae_encode(n, xs[0], &cfg)).unwrap();
            let enc = enc(&sized_weights(&enc(&ProbeWeightResolver)));
            check(&enc, &lat_shape);
            let lat = TensorDesc::contiguous(lat_shape.to_vec(), DType::Bf16);
            let dec = |r: &dyn WeightResolver| Net::record(&[("latent", lat.clone())], r, |n, xs| hunyuan3d_vae_decode(n, xs[0], &cfg)).unwrap();
            let dec = dec(&sized_weights(&dec(&ProbeWeightResolver)));
            check(&dec, &vid_shape);
        }
    }

    #[test]
    fn video_3d_clamp_unit_preserves_bf16_one_over_512_bit_exact() {
        use std::collections::BTreeMap;
        use strassen::author::{decode_f32_slice, encode_f32_slice};
        use strassen::exec::{LiveExecBackend, compile_plan_ladder, execute_plan};
        use strassen::{Engine, SmArch};

        let r = MemoryWeightResolver::new();
        let g = Net::record(
            &[("x", TensorDesc::contiguous(vec![4], DType::Bf16))],
            &r,
            |n, xs| clamp_unit(n, xs[0]),
        )
        .unwrap();
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let plan = compile_plan_ladder(&g, ExecTarget::CpuRef, &budget)
            .unwrap()
            .primary()
            .unwrap()
            .clone();
        let mut backend = LiveExecBackend::new(Engine::cpu(SmArch::Sm120));
        let tiny = 1.0_f32 / 512.0;
        let in_bytes = encode_f32_slice(&[tiny, -tiny, -2.0, 2.5], DType::Bf16).unwrap();
        let out = execute_plan(&g, &plan, &mut backend, &BTreeMap::from([(g.inputs[0], in_bytes)]))
            .unwrap();
        let got = decode_f32_slice(&out.outputs[&g.outputs[0]], DType::Bf16).unwrap();
        assert_eq!(got, vec![tiny, -tiny, -1.0, 1.0]);
    }
}
