//! Pure, stateless [`Net`] causal 2D Audio VAE (`cr-436` Phase 3), matching
//! `AutoencoderKLLTX2Audio` (102 strict-FP32 tensors, `ltx-2.5`) and GroupNorm/non-causal 2D
//! audio VAE variants with zero weight structs, zero `WeightLoader`, and zero `StepCtx`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::Layout;
use strassen::author::{AuthorError, AuthorResult, Net, Value};
use strassen::exec::{AttentionMask, AttentionParams};

/// Causality axis for 2D audio convolutions, downsamples, and upsamples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AudioCausalityAxis { None, #[default] Height, Width, WidthCompatibility }

/// Feature normalization layer inside the 2D Audio VAE (`Pixel` = strict-FP32 RMSNorm, `Group` = BF16/F16 GroupNorm).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioVaeNormKind { Pixel, Group { num_groups: usize } }

/// Structural hyperparameters for stateless [`Net`] 2D Audio VAE encode / decode graphs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioVaeNetConfig {
    pub base_channels: usize, pub in_channels: usize, pub output_channels: usize,
    pub ch_mult: Vec<usize>, pub num_res_blocks: usize, pub latent_channels: usize, pub mel_bins: usize,
    pub norm: AudioVaeNormKind, pub causality_axis: AudioCausalityAxis, pub mid_block_add_attention: bool,
    pub double_z: bool, pub norm_eps: f32, pub causal_conv_subkey: bool,
    pub use_checkpoint_latent_stats: bool, pub apply_latent_stats: bool,
    pub latents_mean: Vec<f32>, pub latents_std: Vec<f32>,
}

impl Default for AudioVaeNetConfig { fn default() -> Self { Self::ltx25() } }

impl AudioVaeNetConfig {
    /// Canonical LTX-2.5 102-tensor strict-FP32 `AutoencoderKLLTX2Audio` configuration.
    pub fn ltx25() -> Self {
        Self {
            base_channels: 128, in_channels: 2, output_channels: 2, ch_mult: vec![1, 2, 4],
            num_res_blocks: 2, latent_channels: 8, mel_bins: 64, norm: AudioVaeNormKind::Pixel,
            causality_axis: AudioCausalityAxis::Height, mid_block_add_attention: false,
            double_z: true, norm_eps: 1e-6, causal_conv_subkey: true,
            use_checkpoint_latent_stats: true, apply_latent_stats: true,
            latents_mean: Vec::new(), latents_std: Vec::new(),
        }
    }
    #[inline] pub fn downsample_factor(&self) -> usize { 1usize << self.ch_mult.len().saturating_sub(1) }
    #[inline] pub fn latent_mel_bins(&self) -> usize { self.mel_bins / self.downsample_factor().max(1) }
    pub fn validate(&self) -> AuthorResult<()> {
        let factor = self.downsample_factor();
        let bad_norm = matches!(self.norm, AudioVaeNormKind::Group { num_groups } if num_groups == 0 || self.causality_axis != AudioCausalityAxis::None || self.ch_mult.iter().any(|&m| !(self.base_channels * m).is_multiple_of(num_groups)));
        let bad_stats = self.latents_mean.len() != self.latents_std.len() || (!self.latents_mean.is_empty() && self.latents_mean.len() != self.latent_channels)
            || self.latents_std.iter().any(|&s| !s.is_finite() || s <= 0.0) || self.latents_mean.iter().any(|&m| !m.is_finite());
        if self.base_channels == 0 || self.in_channels == 0 || self.output_channels == 0 || self.latent_channels == 0 || self.mel_bins == 0
            || self.ch_mult.is_empty() || self.ch_mult.contains(&0) || self.ch_mult.len() > 16 || !self.mel_bins.is_multiple_of(factor)
            || !self.norm_eps.is_finite() || self.norm_eps <= 0.0 || bad_norm || bad_stats
        { return Err(AuthorError::InvalidOp { op: "audio_vae".to_owned(), detail: format!("invalid AudioVaeNetConfig: {self:?}") }); }
        Ok(())
    }
}

/// Patchify 4D audio latents `[B, C, T, M] -> [B, T, C * M]`.
pub fn audio_latents_patchify<'g>(net: &Net<'g>, latents: Value<'g>) -> AuthorResult<Value<'g>> {
    let [b, c, t, m] = shape_nchw(net, latents, "audio_latents_patchify")?;
    net.reshape(net.permute(latents, &[0, 2, 1, 3])?, [b, t, c * m])
}
/// Unpatchify packed 3D audio latents `[B, T, C * M] -> [B, C, T, M]`.
pub fn audio_latents_unpatchify<'g>(net: &Net<'g>, packed: Value<'g>, channels: usize, mel_bins: usize) -> AuthorResult<Value<'g>> {
    let s = net.shape(packed)?;
    let [b, t, cm]: [usize; 3] = s.as_slice().try_into().map_err(|_| AuthorError::InvalidShape { op: "audio_latents_unpatchify".to_owned(), detail: format!("expected 3D, got {s:?}") })?;
    if channels == 0 || mel_bins == 0 || cm != channels * mel_bins { return Err(AuthorError::InvalidShape { op: "audio_latents_unpatchify".to_owned(), detail: format!("dim {cm} != {channels}*{mel_bins}") }); }
    net.permute(net.reshape(packed, [b, t, channels, mel_bins])?, &[0, 2, 1, 3])
}
/// Encode 4D log-mel spectrogram `[B, in_channels, T_mel, mel_bins]` into raw posterior moments.
pub fn audio_vae_encode_moments<'g>(net: &Net<'g>, mel: Value<'g>, cfg: &AudioVaeNetConfig) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let [b, c, t, m] = shape_nchw(net, mel, "audio_vae_encode")?;
    if b == 0 || c != cfg.in_channels || t == 0 || m < cfg.downsample_factor() { return Err(AuthorError::InvalidShape { op: "audio_vae_encode".to_owned(), detail: format!("bad mel [{b}, {c}, {t}, {m}]") }); }
    let (enc, num_res) = (net.sub("encoder"), cfg.ch_mult.len());
    let (mut cur, mut block_in) = (causal_conv2d(&enc, "conv_in", mel, cfg.base_channels, 3, cfg)?, cfg.base_channels);
    for (level, &mult) in cfg.ch_mult.iter().enumerate() {
        let (block_out, has_down) = (cfg.base_channels * mult, level + 1 < num_res);
        cur = enc.block(level, "down", |stage| {
            let (mut h, mut r_in) = (cur, block_in);
            for bi in 0..cfg.num_res_blocks { h = resnet(&stage.sub(format!("block.{bi}")), h, r_in, block_out, cfg)?; r_in = block_out; }
            if has_down { h = downsample(stage, h, block_out, cfg.causality_axis)?; }
            Ok(h)
        })?;
        block_in = block_out;
    }
    cur = apply_norm(&enc, "norm_out", mid_block(&enc, cur, block_in, cfg)?, cfg, true)?;
    causal_conv2d(&enc, "conv_out", cur, if cfg.double_z { 2 * cfg.latent_channels } else { cfg.latent_channels }, 3, cfg)
}
/// Encode 4D log-mel spectrogram into posterior mode latents `[B, latent_channels, T_lat, M_lat]`.
pub fn audio_vae_encode<'g>(net: &Net<'g>, mel: Value<'g>, cfg: &AudioVaeNetConfig) -> AuthorResult<Value<'g>> {
    let moments = audio_vae_encode_moments(net, mel, cfg)?;
    let mean = if cfg.double_z { net.slice(moments, 1, 0, cfg.latent_channels)? } else { moments };
    if cfg.apply_latent_stats && !cfg.latents_mean.is_empty() { affine_channels(net, mean, &cfg.latents_mean, &cfg.latents_std, true) } else { Ok(mean) }
}
/// Decode 4D audio latents `[B, latent_channels, T_lat, M_lat]` into `[B, output_channels, T_out, mel_bins]`.
pub fn audio_vae_decode<'g>(net: &Net<'g>, latent: Value<'g>, cfg: &AudioVaeNetConfig) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let [b, c, frames, mel_lat] = shape_nchw(net, latent, "audio_vae_decode")?;
    if b == 0 || c != cfg.latent_channels || frames == 0 || mel_lat == 0 { return Err(AuthorError::InvalidShape { op: "audio_vae_decode".to_owned(), detail: format!("bad latent [{b}, {c}, {frames}, {mel_lat}]") }); }
    let z = if !cfg.apply_latent_stats { latent }
        else if !cfg.latents_mean.is_empty() { affine_channels(net, latent, &cfg.latents_mean, &cfg.latents_std, false)? }
        else if cfg.use_checkpoint_latent_stats { denorm_checkpoint_stats(net, latent)? } else { latent };
    let (num_res, dec) = (cfg.ch_mult.len(), net.sub("decoder"));
    let mut block_in = cfg.base_channels * cfg.ch_mult[num_res - 1];
    let mut cur = mid_block(&dec, causal_conv2d(&dec, "conv_in", z, block_in, 3, cfg)?, block_in, cfg)?;
    for level in (0..num_res).rev() {
        let block_out = cfg.base_channels * cfg.ch_mult[level];
        cur = dec.block(level, "up", |stage| {
            let (mut h, mut r_in) = (cur, block_in);
            for bi in 0..=cfg.num_res_blocks { h = resnet(&stage.sub(format!("block.{bi}")), h, r_in, block_out, cfg)?; r_in = block_out; }
            if level != 0 { h = upsample(stage, h, block_out, cfg)?; }
            Ok(h)
        })?;
        block_in = block_out;
    }
    let raw = causal_conv2d(&dec, "conv_out", apply_norm(&dec, "norm_out", cur, cfg, true)?, cfg.output_channels, 3, cfg)?;
    let factor = cfg.downsample_factor();
    let target_t = match cfg.causality_axis { AudioCausalityAxis::Height => (frames * factor).saturating_sub(factor - 1).max(1), _ => frames * factor };
    let [_, _, cur_t, cur_f] = shape_nchw(net, raw, "audio_vae_decode_out")?;
    let mut out = if cur_t > target_t { net.slice(raw, 2, 0, target_t)? } else { raw };
    if cur_f > cfg.mel_bins { out = net.slice(out, 3, 0, cfg.mel_bins)?; }
    let (pad_t, pad_f) = (target_t.saturating_sub(cur_t), cfg.mel_bins.saturating_sub(cur_f));
    if pad_t > 0 || pad_f > 0 { net.pad_2d(out, pad_t, pad_f) } else { Ok(out) }
}

fn shape_nchw<'g>(net: &Net<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 4]> {
    let d = net.desc(x)?;
    if !matches!(d.layout, Layout::Contiguous | Layout::Nchw) { return Err(AuthorError::InvalidShape { op: op.to_owned(), detail: format!("expected NCHW/Contiguous, got {:?}", d.layout) }); }
    d.shape.as_slice().try_into().map_err(|_| AuthorError::InvalidShape { op: op.to_owned(), detail: format!("expected 4D, got {:?}", d.shape) })
}
fn zero_pad_nchw<'g>(net: &Net<'g>, x: Value<'g>, pl: usize, pr: usize, pt: usize, pb: usize) -> AuthorResult<Value<'g>> {
    let mut cur = x;
    for (axis, pad) in [(2usize, pt), (3usize, pl)] {
        if pad > 0 { let mut parts = vec![net.scale(net.slice(cur, axis, 0, 1)?, 0.0)?; pad]; parts.push(cur); cur = net.concat(&parts, axis)?; }
    }
    if pb > 0 || pr > 0 { net.pad_2d(cur, pb, pr) } else { Ok(cur) }
}
fn causal_conv2d<'g>(net: &Net<'g>, name: &str, x: Value<'g>, oc: usize, k: usize, cfg: &AudioVaeNetConfig) -> AuthorResult<Value<'g>> {
    let p = k.saturating_sub(1);
    let (pl, pr, pt, pb) = match cfg.causality_axis {
        AudioCausalityAxis::None => (p / 2, p - p / 2, p / 2, p - p / 2),
        AudioCausalityAxis::Height => (p / 2, p - p / 2, p, 0),
        AudioCausalityAxis::Width | AudioCausalityAxis::WidthCompatibility => (p, 0, p / 2, p - p / 2),
    };
    let ((pad_h, ex_t, ex_b), (pad_w, ex_l, ex_r)) = (if pt == pb { (pt, 0, 0) } else { (0, pt, pb) }, if pl == pr { (pl, 0, 0) } else { (0, pl, pr) });
    let inp = if (ex_l | ex_r | ex_t | ex_b) != 0 { zero_pad_nchw(net, x, ex_l, ex_r, ex_t, ex_b)? } else { x };
    if cfg.causal_conv_subkey { net.sub(name).conv2d("conv", inp, oc, [k, k], [1, 1], [pad_h, pad_w]) } else { net.conv2d(name, inp, oc, [k, k], [1, 1], [pad_h, pad_w]) }
}
fn apply_norm<'g>(net: &Net<'g>, name: &str, x: Value<'g>, cfg: &AudioVaeNetConfig, silu: bool) -> AuthorResult<Value<'g>> {
    let n = match cfg.norm {
        AudioVaeNormKind::Pixel => net.permute(net.rms_norm(name, net.permute(x, &[0, 2, 3, 1])?, cfg.norm_eps)?, &[0, 3, 1, 2])?,
        AudioVaeNormKind::Group { num_groups } => net.group_norm(name, x, num_groups, cfg.norm_eps)?,
    };
    if silu { net.silu(n) } else { Ok(n) }
}
fn resnet<'g>(net: &Net<'g>, x: Value<'g>, ic: usize, oc: usize, cfg: &AudioVaeNetConfig) -> AuthorResult<Value<'g>> {
    let h = causal_conv2d(net, "conv2", apply_norm(net, "norm2", causal_conv2d(net, "conv1", apply_norm(net, "norm1", x, cfg, true)?, oc, 3, cfg)?, cfg, true)?, oc, 3, cfg)?;
    net.add(h, if ic != oc { causal_conv2d(net, "nin_shortcut", x, oc, 1, cfg)? } else { x })
}
fn mid_block<'g>(net: &Net<'g>, x: Value<'g>, c: usize, cfg: &AudioVaeNetConfig) -> AuthorResult<Value<'g>> {
    net.block_named("mid", |mid| {
        let mut h = resnet(&mid.sub("block_1"), x, c, c, cfg)?;
        if cfg.mid_block_add_attention {
            let ([b, _, hh, ww], att) = (shape_nchw(mid, h, "audio_mid_attn")?, mid.sub("attn_1"));
            let (seq, xn) = (hh * ww, apply_norm(&att, "norm", h, cfg, false)?);
            let to_bshd = |t: Value<'g>| -> AuthorResult<Value<'g>> { att.reshape(att.permute(att.reshape(t, [b, c, seq])?, &[0, 2, 1])?, [b, seq, 1, c]) };
            let (q, k, v) = (to_bshd(att.conv2d("q", xn, c, [1, 1], [1, 1], [0, 0])?)?, to_bshd(att.conv2d("k", xn, c, [1, 1], [1, 1], [0, 0])?)?, to_bshd(att.conv2d("v", xn, c, [1, 1], [1, 1], [0, 0])?)?);
            let ao = att.attention(q, k, v, AttentionParams { heads: 1, kv_heads: 1, head_dim: c, mask: AttentionMask::Dense, scale: None })?;
            let ao4 = att.reshape(att.permute(att.reshape(ao, [b, seq, c])?, &[0, 2, 1])?, [b, c, hh, ww])?;
            h = mid.add(h, att.conv2d("proj_out", ao4, c, [1, 1], [1, 1], [0, 0])?)?;
        }
        resnet(&mid.sub("block_2"), h, c, c, cfg)
    })
}
fn downsample<'g>(net: &Net<'g>, x: Value<'g>, ch: usize, axis: AudioCausalityAxis) -> AuthorResult<Value<'g>> {
    let (pl, pr, pt, pb) = match axis { AudioCausalityAxis::None => (0, 1, 0, 1), AudioCausalityAxis::Height => (0, 1, 2, 0), AudioCausalityAxis::Width => (2, 0, 0, 1), AudioCausalityAxis::WidthCompatibility => (1, 0, 0, 1) };
    net.sub("downsample").conv2d("conv", zero_pad_nchw(net, x, pl, pr, pt, pb)?, ch, [3, 3], [2, 2], [0, 0])
}
fn upsample<'g>(net: &Net<'g>, x: Value<'g>, ch: usize, cfg: &AudioVaeNetConfig) -> AuthorResult<Value<'g>> {
    let [b, c, h, w] = shape_nchw(net, x, "audio_upsample")?;
    let xw = net.reshape(x, [b, c, h, w, 1])?;
    let xh = net.reshape(net.concat(&[xw, xw], 4)?, [b, c, h, 1, w * 2])?;
    let y = causal_conv2d(&net.sub("upsample"), "conv", net.reshape(net.concat(&[xh, xh], 3)?, [b, c, h * 2, w * 2])?, ch, 3, cfg)?;
    match cfg.causality_axis { AudioCausalityAxis::Height => net.slice(y, 2, 1, h * 2 - 1), AudioCausalityAxis::Width => net.slice(y, 3, 1, w * 2 - 1), _ => Ok(y) }
}
fn repeat_singleton<'g>(net: &Net<'g>, x: Value<'g>, axis: usize, count: usize) -> AuthorResult<Value<'g>> {
    if count <= 1 { return Ok(x); }
    let (mut pow, mut rem, mut parts) = (x, count, Vec::new());
    while rem > 0 { if (rem & 1) == 1 { parts.push(pow); } rem >>= 1; if rem > 0 { pow = net.concat(&[pow, pow], axis)?; } }
    if parts.len() == 1 { Ok(parts[0]) } else { net.concat(&parts, axis) }
}
fn denorm_checkpoint_stats<'g>(net: &Net<'g>, z: Value<'g>) -> AuthorResult<Value<'g>> {
    if !net.has_weight("latents_mean") || !net.has_weight("latents_std") { return Ok(z); }
    let ([b, c, t, m], dt) = (shape_nchw(net, z, "denorm_checkpoint_stats")?, net.dtype(z)?);
    let (mw, sw) = (net.weight_tensor("latents_mean", &[c * m], dt)?, net.weight_tensor("latents_std", &[c * m], dt)?);
    let exp = |v: Value<'g>| -> AuthorResult<Value<'g>> { repeat_singleton(net, repeat_singleton(net, net.reshape(v, [1, c, 1, m])?, 2, t)?, 0, b) };
    net.add(net.mul(z, exp(sw)?)?, exp(mw)?)
}
fn affine_channels<'g>(net: &Net<'g>, x: Value<'g>, mean: &[f32], std: &[f32], norm: bool) -> AuthorResult<Value<'g>> {
    let ([_, c, _, _], ch0) = (shape_nchw(net, x, "audio_affine_channels")?, net.slice(x, 1, 0, 1)?);
    let (ones, mut parts) = (net.two_sigmoid(net.scale(ch0, 0.0)?)?, Vec::with_capacity(c));
    for i in 0..c {
        let (mut ch, m, s) = (if i == 0 { ch0 } else { net.slice(x, 1, i, 1)? }, mean[i], std[i]);
        if norm { if m.abs() > 1e-9 { ch = net.add(ch, net.scale(ones, -m)?)?; } if (s - 1.0).abs() > 1e-9 { ch = net.scale(ch, 1.0 / s)?; } }
        else { if (s - 1.0).abs() > 1e-9 { ch = net.scale(ch, s)?; } if m.abs() > 1e-9 { ch = net.add(ch, net.scale(ones, m)?)?; } }
        parts.push(ch);
    }
    net.concat(&parts, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::{DType, author::MemoryWeightResolver, exec::{ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared}};

    fn ins(r: &mut MemoryWeightResolver, k: String, s: Vec<usize>, f32w: bool) { if f32w { r.insert_f32("model", k, s).unwrap(); } else { r.insert_bf16("model", k, s).unwrap(); } }
    fn conv(r: &mut MemoryWeightResolver, p: &str, oc: usize, ic: usize, k: usize, sub: bool, f32w: bool) {
        let b = if sub { format!("{p}.conv") } else { p.to_owned() };
        ins(r, format!("{b}.weight"), vec![oc, ic, k, k], f32w); ins(r, format!("{b}.bias"), vec![oc], f32w);
    }
    fn norm(r: &mut MemoryWeightResolver, p: &str, c: usize, cfg: &AudioVaeNetConfig, f32w: bool) {
        if matches!(cfg.norm, AudioVaeNormKind::Group { .. }) { ins(r, format!("{p}.weight"), vec![c], f32w); ins(r, format!("{p}.bias"), vec![c], f32w); }
    }
    fn res(r: &mut MemoryWeightResolver, p: &str, ic: usize, oc: usize, cfg: &AudioVaeNetConfig, f32w: bool) {
        norm(r, &format!("{p}.norm1"), ic, cfg, f32w); conv(r, &format!("{p}.conv1"), oc, ic, 3, cfg.causal_conv_subkey, f32w);
        norm(r, &format!("{p}.norm2"), oc, cfg, f32w); conv(r, &format!("{p}.conv2"), oc, oc, 3, cfg.causal_conv_subkey, f32w);
        if ic != oc { conv(r, &format!("{p}.nin_shortcut"), oc, ic, 1, cfg.causal_conv_subkey, f32w); }
    }
    fn mid(r: &mut MemoryWeightResolver, p: &str, c: usize, cfg: &AudioVaeNetConfig, f32w: bool) {
        res(r, &format!("{p}.block_1"), c, c, cfg, f32w);
        if cfg.mid_block_add_attention { norm(r, &format!("{p}.attn_1.norm"), c, cfg, f32w); for l in ["q", "k", "v", "proj_out"] { conv(r, &format!("{p}.attn_1.{l}"), c, c, 1, false, f32w); } }
        res(r, &format!("{p}.block_2"), c, c, cfg, f32w);
    }
    fn populate(cfg: &AudioVaeNetConfig, f32w: bool) -> MemoryWeightResolver {
        let (mut r, n, sub) = (MemoryWeightResolver::new(), cfg.ch_mult.len(), cfg.causal_conv_subkey);
        if cfg.use_checkpoint_latent_stats { let cm = cfg.latent_channels * cfg.latent_mel_bins(); ins(&mut r, "latents_mean".into(), vec![cm], f32w); ins(&mut r, "latents_std".into(), vec![cm], f32w); }
        conv(&mut r, "encoder.conv_in", cfg.base_channels, cfg.in_channels, 3, sub, f32w);
        let mut c = cfg.base_channels;
        for (l, &m) in cfg.ch_mult.iter().enumerate() {
            let oc = cfg.base_channels * m;
            for b in 0..cfg.num_res_blocks { res(&mut r, &format!("encoder.down.{l}.block.{b}"), c, oc, cfg, f32w); c = oc; }
            if l + 1 < n { conv(&mut r, &format!("encoder.down.{l}.downsample.conv"), oc, oc, 3, false, f32w); }
        }
        mid(&mut r, "encoder.mid", c, cfg, f32w); norm(&mut r, "encoder.norm_out", c, cfg, f32w);
        conv(&mut r, "encoder.conv_out", if cfg.double_z { 2 * cfg.latent_channels } else { cfg.latent_channels }, c, 3, sub, f32w);
        let mut di = cfg.base_channels * cfg.ch_mult[n - 1];
        conv(&mut r, "decoder.conv_in", di, cfg.latent_channels, 3, sub, f32w); mid(&mut r, "decoder.mid", di, cfg, f32w);
        for l in (0..n).rev() {
            let oc = cfg.base_channels * cfg.ch_mult[l];
            for b in 0..=cfg.num_res_blocks { res(&mut r, &format!("decoder.up.{l}.block.{b}"), di, oc, cfg, f32w); di = oc; }
            if l != 0 { conv(&mut r, &format!("decoder.up.{l}.upsample.conv"), oc, oc, 3, sub, f32w); }
        }
        norm(&mut r, "decoder.norm_out", di, cfg, f32w); conv(&mut r, "decoder.conv_out", cfg.output_channels, di, 3, sub, f32w);
        r
    }

    #[test]
    fn audio_vae_encode_and_decode_bind_cleanly_on_sm120() {
        let budget = HardwareBudget { usable_vram_bytes: 1 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let check = |g: &strassen::OpGraph, expect: &[usize]| {
            assert_eq!(g.value_desc(g.outputs[0]).unwrap().shape, expect);
            for p in &compile_plan_ladder_prepared(g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).expect("plans").plans { bind_cuda_plan(g, p).expect("binds"); }
        };
        let ltx = AudioVaeNetConfig { base_channels: 8, num_res_blocks: 1, latent_channels: 2, mel_bins: 16, ..AudioVaeNetConfig::ltx25() };
        let gn = AudioVaeNetConfig { norm: AudioVaeNormKind::Group { num_groups: 4 }, causality_axis: AudioCausalityAxis::None, mid_block_add_attention: true, use_checkpoint_latent_stats: false, latents_mean: vec![0.1, -0.2], latents_std: vec![1.5, 2.0], ..ltx.clone() };
        for (cfg, dt, mel_s, lat_s) in [(&ltx, DType::F32, [1, 2, 17, 16], [1, 2, 5, 4]), (&gn, DType::Bf16, [1, 2, 16, 16], [1, 2, 4, 4])] {
            let r = populate(cfg, dt == DType::F32);
            check(&Net::record(&[("mel", TensorDesc::new(mel_s.to_vec(), dt, Layout::Nchw))], &r, |n, xs| audio_vae_encode(n, xs[0], cfg)).unwrap(), &lat_s);
            check(&Net::record(&[("lat", TensorDesc::new(lat_s.to_vec(), dt, Layout::Nchw))], &r, |n, xs| audio_vae_decode(n, xs[0], cfg)).unwrap(), &mel_s);
        }
    }
}
