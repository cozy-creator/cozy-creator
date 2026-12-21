//! Image latent adapters (`UNetDown` / `patch_embed`, `UNetUp` / `final_layer`) and sinusoidal
//! `TimestepEmbedder` (**exact GELU**, not SiLU) for `Hunyuan-Image-3` on `strassen::author::Net`.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `Permute`, strict equal-shape elementwise ops
//! (`#5324`), and exact F32 Adaptive-GroupNorm (`out_norm(h) * (1 + scale) + shift`, `#5356`).

use strassen::author::{AuthorError, AuthorResult, BiasMode, Net, Value, WeightResolver};
use strassen::exec::{OpGraph, TensorDesc};
use strassen::DType;

use crate::config::HunyuanImage3Config;

/// Sinusoidal timestep embedding frequency dimension (`modeling_hunyuan_image_3.py`).
pub const TIMESTEP_FREQ_DIM: usize = 256;

/// Default sinusoidal max period (`10000.0`).
pub const TIMESTEP_MAX_PERIOD: f64 = 10_000.0;

/// Single FP32 `1.0` scalar byte slice (`[1] F32`) used for exact F32 `1 + scale` AdaGN.
pub fn one_f32_bytes() -> Vec<u8> {
    1.0_f32.to_le_bytes().to_vec()
}

/// Repeat `x` along `axis` `count` times via `O(log2(count))` binary doubling (`Net::concat`)
/// so every binary elementwise op receives strictly equal shapes (`#5324`).
pub(crate) fn repeat_axis<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    axis: usize,
    count: usize,
) -> AuthorResult<Value<'p>> {
    if count == 0 {
        return Err(AuthorError::InvalidShape {
            op: "repeat_axis".to_owned(),
            detail: "repeat_axis requires count >= 1".to_owned(),
        });
    }
    if count == 1 {
        return Ok(x);
    }
    let mut parts = Vec::new();
    let mut cur = x;
    let mut rem = count;
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], axis)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, axis)
    }
}

/// Sinusoidal timestep embedding matching `modeling_hunyuan_image_3.py::timestep_embedding`
/// (`[cos(t * freqs), sin(t * freqs)]`, `dim = 256`, `max_period = 10000`).
pub fn sinusoidal_timestep_embedding(timesteps: &[f32], dim: usize, max_period: f64) -> Vec<f32> {
    let half = dim / 2;
    let neg_log_max = -max_period.ln();
    let freqs: Vec<f64> = (0..half)
        .map(|i| (neg_log_max * (i as f64) / (half as f64)).exp())
        .collect();
    let mut out = vec![0.0f32; timesteps.len() * dim];
    for (b, &t) in timesteps.iter().enumerate() {
        let row = &mut out[b * dim..(b + 1) * dim];
        let tf = f64::from(t);
        for i in 0..half {
            let angle = tf * freqs[i];
            row[i] = angle.cos() as f32;
            row[half + i] = angle.sin() as f32;
        }
    }
    out
}

/// Transpose dense `[B, C, H, W]` raw element bytes -> `[B, H * W, C]` without emitting an
/// unbound `Permute` op on CUDA.
pub(crate) fn transpose_bchw_to_blc_bytes(
    src: &[u8],
    b: usize,
    c: usize,
    h: usize,
    w: usize,
    elem_bytes: usize,
) -> Vec<u8> {
    let hw = h * w;
    let mut out = vec![0u8; b * hw * c * elem_bytes];
    for bi in 0..b {
        for ci in 0..c {
            let src_plane = (bi * c + ci) * hw;
            for p in 0..hw {
                let s_off = (src_plane + p) * elem_bytes;
                let d_off = ((bi * hw + p) * c + ci) * elem_bytes;
                out[d_off..d_off + elem_bytes].copy_from_slice(&src[s_off..s_off + elem_bytes]);
            }
        }
    }
    out
}

/// Transpose dense `[B, H * W, C]` raw element bytes -> `[B, C, H, W]` without emitting an
/// unbound `Permute` op on CUDA.
pub(crate) fn transpose_blc_to_bchw_bytes(
    src: &[u8],
    b: usize,
    h: usize,
    w: usize,
    c: usize,
    elem_bytes: usize,
) -> Vec<u8> {
    let hw = h * w;
    let mut out = vec![0u8; b * c * hw * elem_bytes];
    for bi in 0..b {
        for p in 0..hw {
            let src_row = (bi * hw + p) * c;
            for ci in 0..c {
                let s_off = (src_row + ci) * elem_bytes;
                let d_off = ((bi * c + ci) * hw + p) * elem_bytes;
                out[d_off..d_off + elem_bytes].copy_from_slice(&src[s_off..s_off + elem_bytes]);
            }
        }
    }
    out
}

/// Record `TimestepEmbedder` (`mlp.0 -> exact GELU(erf) -> mlp.2`) under `net.sub(name)`.
pub fn timestep_embedder_net<'p>(
    net: &Net<'p>,
    name: &str,
    freq_x: Value<'p>,
    hidden_size: usize,
) -> AuthorResult<Value<'p>> {
    let mlp = net.sub(name).sub("mlp");
    let h = mlp.linear_bias("0", freq_x, hidden_size)?;
    let h = mlp.gelu_erf(h)?;
    mlp.linear_bias("2", h, hidden_size)
}

/// Record one 2D Adaptive-GroupNorm residual block (`UnetResBlock2d`) with exact F32 AdaGN
/// (`out_norm(h) * (1 + scale) + shift`) and zero `Permute` ops.
pub fn unet_res_block_2d_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    emb: Value<'p>,
    one_f32: Value<'p>,
    in_channels: usize,
    out_channels: usize,
) -> AuthorResult<Value<'p>> {
    let x_shape = net.shape(x)?;
    let x_dtype = net.dtype(x)?;
    let (b, h_sp, w_sp) = (x_shape[0], x_shape[2], x_shape[3]);
    let in_groups = 32.min(in_channels);
    let out_groups = 32.min(out_channels);

    let in_layers = net.sub("in_layers");
    let h = in_layers.group_norm("0", x, in_groups, 1e-5)?;
    let h = in_layers.silu(h)?;
    let h = in_layers.conv2d_grouped(
        "2",
        h,
        out_channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;

    let emb_layers = net.sub("emb_layers");
    let emb_act = emb_layers.silu(emb)?;
    let emb_out = emb_layers.linear_bias("1", emb_act, 2 * out_channels)?;
    let scale = emb_layers.slice(emb_out, 1, 0, out_channels)?;
    let shift = emb_layers.slice(emb_out, 1, out_channels, out_channels)?;

    let out_layers = net.sub("out_layers");
    let h_norm = out_layers.group_norm("0", h, out_groups, 1e-5)?;

    // Exact F32 AdaGN directly in NCHW `[B, C_out, H, W]` with strict equal shapes (`#5324`/`#5356`).
    let h_norm_f32 = out_layers.cast(h_norm, DType::F32)?;
    let scale_f32 = out_layers.cast(scale, DType::F32)?;
    let shift_f32 = out_layers.cast(shift, DType::F32)?;
    let ones_bc = out_layers.reshape(
        repeat_axis(&out_layers, one_f32, 0, b * out_channels)?,
        vec![b, out_channels],
    )?;
    let one_plus_scale = out_layers.add(ones_bc, scale_f32)?;
    let hw = h_sp * w_sp;
    let one_plus_scale_4d = out_layers.reshape(
        repeat_axis(
            &out_layers,
            out_layers.reshape(one_plus_scale, vec![b, out_channels, 1])?,
            2,
            hw,
        )?,
        vec![b, out_channels, h_sp, w_sp],
    )?;
    let shift_4d = out_layers.reshape(
        repeat_axis(
            &out_layers,
            out_layers.reshape(shift_f32, vec![b, out_channels, 1])?,
            2,
            hw,
        )?,
        vec![b, out_channels, h_sp, w_sp],
    )?;
    let h_mod_f32 = out_layers.add(out_layers.mul(h_norm_f32, one_plus_scale_4d)?, shift_4d)?;
    let h_mod = out_layers.cast(h_mod_f32, x_dtype)?;

    let h_act = out_layers.silu(h_mod)?;
    let h_out = out_layers.conv2d_grouped(
        "3",
        h_act,
        out_channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;

    let skip = if in_channels != out_channels {
        net.conv2d_grouped(
            "skip_connection",
            x,
            out_channels,
            [1, 1],
            [1, 1],
            [0, 0],
            1,
            BiasMode::Required,
        )?
    } else {
        x
    };
    net.add(h_out, skip)
}

/// Record `UNetDown` (`patch_embed`, `patch_size = 1`): `Conv2d(32 -> 1024)` + `ResBlock(1024 -> 4096)`.
/// Returns `[B, out_channels, H, W]`.
pub fn unet_down_net<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    t_emb: Value<'p>,
    one_f32: Value<'p>,
    hidden_channels: usize,
    out_channels: usize,
) -> AuthorResult<Value<'p>> {
    let m = net.sub("model");
    let h0 = m.conv2d_grouped(
        "0",
        x,
        hidden_channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;
    unet_res_block_2d_net(&m.sub("1"), h0, t_emb, one_f32, hidden_channels, out_channels)
}

/// Record `UNetUp` (`final_layer`, `patch_size = 1`, `out_norm = true`):
/// `ResBlock(4096 -> 1024)` + `GroupNorm(32, 1024) -> SiLU -> Conv2d(1024 -> 32)`.
/// Takes and returns NCHW tensors.
pub fn unet_up_net<'p>(
    net: &Net<'p>,
    x_nchw: Value<'p>,
    t_emb: Value<'p>,
    one_f32: Value<'p>,
    in_channels: usize,
    hidden_channels: usize,
    out_channels: usize,
) -> AuthorResult<Value<'p>> {
    let m = net.sub("model");
    let h = unet_res_block_2d_net(&m.sub("0"), x_nchw, t_emb, one_f32, in_channels, hidden_channels)?;
    let tail = m.sub("1");
    let h = tail.group_norm("0", h, 32.min(hidden_channels), 1e-5)?;
    let h = tail.silu(h)?;
    tail.conv2d_grouped(
        "2",
        h,
        out_channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )
}

/// Record a standalone `TimestepEmbedder` graph (`timestep_emb`, `guidance_emb`, `timestep_r_emb`).
/// Input: `freq [B, 256]`. Output: `[B, hidden_size]`.
pub fn record_timestep_embedder_graph(
    name: &str,
    batch: usize,
    hidden_size: usize,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [(
        "freq",
        TensorDesc::contiguous(vec![batch, TIMESTEP_FREQ_DIM], dtype),
    )];
    Net::record(&descs, resolver, |net, ins| {
        timestep_embedder_net(net, name, ins[0], hidden_size)
    })
}

/// Record fused `time_embed + patch_embed` (`UNetDown`).
/// Inputs: `[latents [B, C_lat, H, W], t_freq [B, 256], one_f32 [1]]`.
/// Output: `[B, D, H, W]`.
pub fn record_patch_embed_graph(
    batch: usize,
    h: usize,
    w: usize,
    cfg: &HunyuanImage3Config,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        (
            "latents",
            TensorDesc::contiguous(vec![batch, cfg.vae.latent_channels, h, w], dtype),
        ),
        (
            "t_freq",
            TensorDesc::contiguous(vec![batch, TIMESTEP_FREQ_DIM], dtype),
        ),
        ("one_f32", TensorDesc::contiguous(vec![1], DType::F32)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        let t_emb = timestep_embedder_net(net, "time_embed", ins[1], cfg.hidden_size)?;
        unet_down_net(
            &net.sub("patch_embed"),
            ins[0],
            t_emb,
            ins[2],
            cfg.patch_embed_hidden_dim,
            cfg.hidden_size,
        )
    })
}

/// Record fused `time_embed_2 + final_layer` (`UNetUp`).
/// Inputs: `[img_nchw [B, D, H, W], t_freq [B, 256], one_f32 [1]]`.
/// Output: `[B, C_lat, H, W]`.
pub fn record_final_layer_graph(
    batch: usize,
    h: usize,
    w: usize,
    cfg: &HunyuanImage3Config,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        (
            "img_nchw",
            TensorDesc::contiguous(vec![batch, cfg.hidden_size, h, w], dtype),
        ),
        (
            "t_freq",
            TensorDesc::contiguous(vec![batch, TIMESTEP_FREQ_DIM], dtype),
        ),
        ("one_f32", TensorDesc::contiguous(vec![1], DType::F32)),
    ];
    Net::record(&descs, resolver, |net, ins| {
        let t_emb = timestep_embedder_net(net, "time_embed_2", ins[1], cfg.hidden_size)?;
        unet_up_net(
            &net.sub("final_layer"),
            ins[0],
            t_emb,
            ins[2],
            cfg.hidden_size,
            cfg.patch_embed_hidden_dim,
            cfg.vae.latent_channels,
        )
    })
}

/// Record all `hunyuan_image_heads` weights in one graph for single-source manifest derivation
/// (`50` keys Distil / `42` keys Base).
pub fn record_image_heads_manifest_graph(
    cfg: &HunyuanImage3Config,
    dtype: DType,
    resolver: &dyn WeightResolver,
) -> AuthorResult<OpGraph> {
    let descs = [
        (
            "latents",
            TensorDesc::contiguous(vec![1, cfg.vae.latent_channels, 2, 2], dtype),
        ),
        (
            "t_freq",
            TensorDesc::contiguous(vec![1, TIMESTEP_FREQ_DIM], dtype),
        ),
        ("one_f32", TensorDesc::contiguous(vec![1], DType::F32)),
    ];
    Net::record_multi(&descs, resolver, |net, ins| {
        let d = cfg.hidden_size;
        let t1 = timestep_embedder_net(net, "time_embed", ins[1], d)?;
        let t2 = timestep_embedder_net(net, "time_embed_2", ins[1], d)?;
        let tt = timestep_embedder_net(net, "timestep_emb", ins[1], d)?;
        let pe = unet_down_net(
            &net.sub("patch_embed"),
            ins[0],
            t1,
            ins[2],
            cfg.patch_embed_hidden_dim,
            d,
        )?;
        let fl = unet_up_net(
            &net.sub("final_layer"),
            pe,
            t2,
            ins[2],
            d,
            cfg.patch_embed_hidden_dim,
            cfg.vae.latent_channels,
        )?;
        let mut outs = vec![fl, tt];
        if cfg.cfg_distilled {
            outs.push(timestep_embedder_net(net, "guidance_emb", ins[1], d)?);
        }
        if cfg.use_meanflow {
            outs.push(timestep_embedder_net(net, "timestep_r_emb", ins[1], d)?);
        }
        Ok(outs)
    })
}
