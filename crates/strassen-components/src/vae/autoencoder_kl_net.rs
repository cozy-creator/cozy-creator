//! Pure, stateless [`Net`] encoder & decoder for Conv2d `AutoencoderKL` / `AutoencoderKLFlux2`
//! checkpoints (`cr-436` Phase 1).
//!
//! Covers FLUX.1, FLUX.2, FLUX.3 Klein, SDXL, FIBO-2, Ideogram 4.6, and asymmetric MOSS-Image
//! (`[96, 192, 384, 384]` decoder) checkpoints with zero weight structs, zero `WeightLoader`,
//! zero `StepCtx`, and zero separate VRAM budget. Every recorded op binds cleanly on CUDA
//! (`Sm120`) and executes through the unified `strassen::exec` arena & 4-regime planner.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use strassen::author::{AuthorError, AuthorResult, Net, Value};
use strassen::exec::{AttentionMask, AttentionParams};

use crate::vae::autoencoder_kl::VaeConfig;

/// Structural hyperparameters for stateless [`Net`] `AutoencoderKL` encode / decode graphs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoencoderKlConfig {
    pub in_channels: usize,
    pub latent_channels: usize,
    pub out_channels: usize,
    pub block_out_channels: Vec<usize>,
    /// Optional asymmetric decoder channel widths (e.g. `[96, 192, 384, 384]` for MOSS-Image).
    /// When `None`, the decoder uses [`Self::block_out_channels`].
    pub decoder_block_out_channels: Option<Vec<usize>>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    pub has_quant_conv: bool,
    pub has_post_quant_conv: bool,
    /// When `true`, encode applies `(mean - shift_factor) * scaling_factor` and decode applies
    /// `latent / scaling_factor + shift_factor` (no-op when `scaling_factor == 1.0 && shift_factor == 0.0`).
    pub apply_scaling: bool,
}

impl AutoencoderKlConfig {
    /// SDXL `AutoencoderKL` (`z = 4`, `scaling_factor = 0.13025`).
    pub fn sdxl() -> Self {
        Self {
            in_channels: 3,
            latent_channels: 4,
            out_channels: 3,
            block_out_channels: vec![128, 256, 512, 512],
            decoder_block_out_channels: None,
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 0.13025,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            apply_scaling: true,
        }
    }

    /// FLUX.1 `AutoencoderKL` (`z = 16`, `scaling_factor = 0.3611`, `shift_factor = 0.1159`,
    /// no `quant_conv` / `post_quant_conv`).
    pub fn flux1() -> Self {
        Self {
            latent_channels: 16,
            scaling_factor: 0.3611,
            shift_factor: 0.1159,
            has_quant_conv: false,
            has_post_quant_conv: false,
            ..Self::sdxl()
        }
    }

    /// FLUX.2 / FLUX.3 Klein / FIBO-2 / Ideogram 4.6 `AutoencoderKLFlux2` (`z = 32`, identity scale).
    pub fn flux2() -> Self {
        Self {
            latent_channels: 32,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            ..Self::sdxl()
        }
    }

    pub fn flux_3_klein() -> Self {
        Self::flux2()
    }

    pub fn fibo_2() -> Self {
        Self::flux2()
    }

    pub fn ideogram_4_6() -> Self {
        Self::flux2()
    }

    /// MOSS-Image asymmetric `AutoencoderKLFlux2` (`[128, 256, 512, 512]` encoder paired with
    /// `[96, 192, 384, 384]` decoder).
    pub fn moss_image() -> Self {
        Self {
            decoder_block_out_channels: Some(vec![96, 192, 384, 384]),
            ..Self::flux2()
        }
    }

    #[inline]
    pub fn effective_decoder_block_out_channels(&self) -> &[usize] {
        self.decoder_block_out_channels
            .as_deref()
            .unwrap_or(&self.block_out_channels)
    }

    #[inline]
    pub fn spatial_scale_factor(&self) -> usize {
        1usize << self.block_out_channels.len().saturating_sub(1)
    }

    #[inline]
    pub fn decoder_spatial_scale_factor(&self) -> usize {
        1usize
            << self
                .effective_decoder_block_out_channels()
                .len()
                .saturating_sub(1)
    }

    pub fn validate(&self) -> AuthorResult<()> {
        let dec_ch = self.effective_decoder_block_out_channels();
        let bad = self.in_channels == 0
            || self.latent_channels == 0
            || self.out_channels == 0
            || self.layers_per_block == 0
            || self.norm_num_groups == 0
            || self.block_out_channels.is_empty()
            || dec_ch.is_empty()
            || !self.scaling_factor.is_finite()
            || self.scaling_factor == 0.0
            || !self.shift_factor.is_finite()
            || self
                .block_out_channels
                .iter()
                .chain(dec_ch.iter())
                .any(|&c| c == 0 || !c.is_multiple_of(self.norm_num_groups));
        if bad {
            return Err(AuthorError::InvalidOp {
                op: "autoencoder_kl".to_owned(),
                detail: format!("invalid AutoencoderKlConfig: {self:?}"),
            });
        }
        Ok(())
    }
}

impl TryFrom<&VaeConfig> for AutoencoderKlConfig {
    type Error = AuthorError;

    fn try_from(v: &VaeConfig) -> AuthorResult<Self> {
        if v.has_batch_norm {
            return Err(AuthorError::Unsupported {
                op: "AutoencoderKlConfig::try_from".to_owned(),
                detail: "AutoencoderKlConfig does not support VaeConfig.has_batch_norm = true; use a batch-norm-aware VAE forward"
                    .to_owned(),
            });
        }
        if v.patch_size != 1 {
            return Err(AuthorError::Unsupported {
                op: "AutoencoderKlConfig::try_from".to_owned(),
                detail: format!(
                    "AutoencoderKlConfig does not support VaeConfig.patch_size = {} (only unpatched patch_size == 1 is supported)",
                    v.patch_size
                ),
            });
        }
        let cfg = Self {
            in_channels: v.in_channels as usize,
            latent_channels: v.latent_channels as usize,
            out_channels: v.out_channels as usize,
            block_out_channels: v.block_out_channels.iter().map(|&c| c as usize).collect(),
            decoder_block_out_channels: v
                .decoder_block_out_channels
                .as_ref()
                .map(|ch| ch.iter().map(|&c| c as usize).collect()),
            layers_per_block: v.layers_per_block,
            norm_num_groups: v.norm_num_groups,
            norm_eps: v.norm_eps,
            scaling_factor: v.scaling_factor,
            shift_factor: v.shift_factor,
            has_quant_conv: v.has_quant_conv,
            has_post_quant_conv: v.has_post_quant_conv,
            apply_scaling: true,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Encode NCHW `[N, in_channels, H, W]` pixels in `[-1, 1]` into raw Gaussian posterior moments
/// `[N, 2 * latent_channels, H / scale, W / scale]` (`[mean, logvar]`).
pub fn autoencoder_kl_encode_moments<'g>(
    net: &Net<'g>,
    rgb: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let [_, in_c, h, w] = shape_nchw(net, rgb, "autoencoder_kl_encode")?;
    let scale = cfg.spatial_scale_factor();
    if in_c != cfg.in_channels
        || h == 0
        || w == 0
        || !h.is_multiple_of(scale)
        || !w.is_multiple_of(scale)
    {
        return Err(AuthorError::InvalidShape {
            op: "autoencoder_kl_encode".to_owned(),
            detail: format!(
                "expected [N, {}, H, W] with H,W positive multiples of {scale}, got C={in_c}, H={h}, W={w}",
                cfg.in_channels
            ),
        });
    }

    let enc = net.sub("encoder");
    let first_c = cfg.block_out_channels[0];
    let last_c = *cfg.block_out_channels.last().unwrap();
    let mut cur = enc.conv2d("conv_in", rgb, first_c, [3, 3], [1, 1], [1, 1])?;

    let mut prev_c = first_c;
    for (stage_idx, &out_c) in cfg.block_out_channels.iter().enumerate() {
        let has_down = stage_idx + 1 < cfg.block_out_channels.len();
        cur = enc.block(stage_idx, "down_blocks", |down| {
            let mut h_s = cur;
            for r in 0..cfg.layers_per_block {
                let r_in = if r == 0 { prev_c } else { out_c };
                h_s = resnet_block(&down.sub(format!("resnets.{r}")), h_s, r_in, out_c, cfg)?;
            }
            if has_down {
                let padded = down.pad_2d(h_s, 1, 1)?;
                h_s = down.sub("downsamplers.0").conv2d(
                    "conv",
                    padded,
                    out_c,
                    [3, 3],
                    [2, 2],
                    [0, 0],
                )?;
            }
            Ok(h_s)
        })?;
        prev_c = out_c;
    }

    cur = mid_block(&enc, cur, last_c, cfg)?;
    cur = enc.silu(enc.group_norm("conv_norm_out", cur, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let two_z = cfg.latent_channels * 2;
    cur = enc.conv2d("conv_out", cur, two_z, [3, 3], [1, 1], [1, 1])?;
    if cfg.has_quant_conv {
        cur = net.conv2d("quant_conv", cur, two_z, [1, 1], [1, 1], [0, 0])?;
    }
    Ok(cur)
}

/// Encode NCHW `[N, in_channels, H, W]` pixels in `[-1, 1]` into the posterior mode latent
/// `[N, latent_channels, H / scale, W / scale]`, applying `(mean - shift_factor) * scaling_factor`
/// when `cfg.apply_scaling` is enabled.
pub fn autoencoder_kl_encode<'g>(
    net: &Net<'g>,
    rgb: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let moments = autoencoder_kl_encode_moments(net, rgb, cfg)?;
    let mut mean = net.slice(moments, 1, 0, cfg.latent_channels)?;
    if cfg.apply_scaling {
        if cfg.shift_factor.abs() > 1e-9 {
            mean = add_scalar(net, mean, -(cfg.shift_factor as f32))?;
        }
        if (cfg.scaling_factor - 1.0).abs() > 1e-9 {
            mean = net.scale(mean, cfg.scaling_factor as f32)?;
        }
    }
    Ok(mean)
}

/// Decode NCHW `[N, latent_channels, H_lat, W_lat]` latents into `[N, out_channels, H, W]` RGB,
/// applying `latent / scaling_factor + shift_factor` when `cfg.apply_scaling` is enabled.
pub fn autoencoder_kl_decode<'g>(
    net: &Net<'g>,
    latent: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let [_, z_c, h_lat, w_lat] = shape_nchw(net, latent, "autoencoder_kl_decode")?;
    if z_c != cfg.latent_channels || h_lat == 0 || w_lat == 0 {
        return Err(AuthorError::InvalidShape {
            op: "autoencoder_kl_decode".to_owned(),
            detail: format!(
                "expected [N, {}, H_lat, W_lat] with positive spatial dims, got C={z_c}, H={h_lat}, W={w_lat}",
                cfg.latent_channels
            ),
        });
    }

    let mut z = latent;
    if cfg.apply_scaling {
        if (cfg.scaling_factor - 1.0).abs() > 1e-9 {
            z = net.scale(z, (1.0 / cfg.scaling_factor) as f32)?;
        }
        if cfg.shift_factor.abs() > 1e-9 {
            z = add_scalar(net, z, cfg.shift_factor as f32)?;
        }
    }
    if cfg.has_post_quant_conv {
        z = net.conv2d(
            "post_quant_conv",
            z,
            cfg.latent_channels,
            [1, 1],
            [1, 1],
            [0, 0],
        )?;
    }

    let rev_ch: Vec<usize> = cfg
        .effective_decoder_block_out_channels()
        .iter()
        .copied()
        .rev()
        .collect();
    let top_c = rev_ch[0];
    let resnets_per_up = cfg.layers_per_block + 1;

    let dec = net.sub("decoder");
    let mut cur = dec.conv2d("conv_in", z, top_c, [3, 3], [1, 1], [1, 1])?;
    cur = mid_block(&dec, cur, top_c, cfg)?;

    let mut prev_c = top_c;
    for (stage_idx, &out_c) in rev_ch.iter().enumerate() {
        let has_up = stage_idx + 1 < rev_ch.len();
        cur = dec.block(stage_idx, "up_blocks", |up| {
            let mut h_s = cur;
            for r in 0..resnets_per_up {
                let r_in = if r == 0 { prev_c } else { out_c };
                h_s = resnet_block(&up.sub(format!("resnets.{r}")), h_s, r_in, out_c, cfg)?;
            }
            if has_up {
                let up2x = upsample_nearest_2x(up, h_s)?;
                h_s = up
                    .sub("upsamplers.0")
                    .conv2d("conv", up2x, out_c, [3, 3], [1, 1], [1, 1])?;
            }
            Ok(h_s)
        })?;
        prev_c = out_c;
    }

    cur = dec.silu(dec.group_norm("conv_norm_out", cur, cfg.norm_num_groups, cfg.norm_eps)?)?;
    dec.conv2d("conv_out", cur, cfg.out_channels, [3, 3], [1, 1], [1, 1])
}

fn shape_nchw<'g>(net: &Net<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 4]> {
    let shape = net.shape(x)?;
    shape
        .as_slice()
        .try_into()
        .map_err(|_| AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected 4D NCHW tensor, got {shape:?}"),
        })
}

/// Add a scalar constant `delta` via bindable elementwise ops (`two_sigmoid(x * 0) == 1`).
fn add_scalar<'g>(net: &Net<'g>, x: Value<'g>, delta: f32) -> AuthorResult<Value<'g>> {
    let ones = net.two_sigmoid(net.scale(x, 0.0)?)?;
    net.add(x, net.scale(ones, delta)?)
}

/// Bit-exact 2× nearest-neighbor spatial upsampling on NCHW `[N, C, H, W] -> [N, C, 2*H, 2*W]`
/// expressed purely via bindable `reshape` + `concat`.
fn upsample_nearest_2x<'g>(net: &Net<'g>, x: Value<'g>) -> AuthorResult<Value<'g>> {
    let [n, c, h, w] = shape_nchw(net, x, "upsample_nearest_2x")?;
    let x_w = net.reshape(x, [n, c, h, w, 1])?;
    let x_w2 = net.concat(&[x_w, x_w], 4)?;
    let x_h = net.reshape(x_w2, [n, c, h, 1, w * 2])?;
    let x_h2 = net.concat(&[x_h, x_h], 3)?;
    net.reshape(x_h2, [n, c, h * 2, w * 2])
}

fn mid_block<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    c: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    net.block_named("mid_block", |mid| {
        let h0 = resnet_block(&mid.sub("resnets.0"), x, c, c, cfg)?;
        let ha = mid_attention(&mid.sub("attentions.0"), h0, c, cfg)?;
        resnet_block(&mid.sub("resnets.1"), ha, c, c, cfg)
    })
}

fn resnet_block<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    in_c: usize,
    out_c: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let h = net.silu(net.group_norm("norm1", x, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let h = net.conv2d("conv1", h, out_c, [3, 3], [1, 1], [1, 1])?;
    let h = net.silu(net.group_norm("norm2", h, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let h = net.conv2d("conv2", h, out_c, [3, 3], [1, 1], [1, 1])?;
    let skip = if in_c != out_c {
        net.conv2d("conv_shortcut", x, out_c, [1, 1], [1, 1], [0, 0])?
    } else {
        x
    };
    net.add(h, skip)
}

fn mid_attention<'g>(
    net: &Net<'g>,
    x: Value<'g>,
    c: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let [n, ch, h, w] = shape_nchw(net, x, "mid_attention")?;
    let seq = h * w;
    let normed = net.group_norm("group_norm", x, cfg.norm_num_groups, cfg.norm_eps)?;
    let flat = net.permute(net.reshape(normed, [n, ch, seq])?, &[0, 2, 1])?;
    let q = net.reshape(net.linear_opt_bias("to_q", flat, c)?, [n, seq, 1, c])?;
    let k = net.reshape(net.linear_opt_bias("to_k", flat, c)?, [n, seq, 1, c])?;
    let v = net.reshape(net.linear_opt_bias("to_v", flat, c)?, [n, seq, 1, c])?;
    let params = AttentionParams {
        heads: 1,
        kv_heads: 1,
        head_dim: c,
        mask: AttentionMask::Dense,
        scale: None,
    };
    let attn = net.attention(q, k, v, params)?;
    let proj = net
        .sub("to_out")
        .linear_opt_bias("0", net.reshape(attn, [n, seq, c])?, c)?;
    let proj_nchw = net.reshape(net.permute(proj, &[0, 2, 1])?, [n, c, h, w])?;
    net.add(x, proj_nchw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use strassen::author::MemoryWeightResolver;
    use strassen::exec::{
        ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared,
    };
    use strassen::{DType, Layout};

    fn add_wb(r: &mut MemoryWeightResolver, key: &str, w_shape: Vec<usize>, b_dim: usize) {
        r.insert_bf16("model", format!("{key}.weight"), w_shape)
            .unwrap();
        r.insert_bf16("model", format!("{key}.bias"), vec![b_dim])
            .unwrap();
    }

    fn add_resnet(r: &mut MemoryWeightResolver, pfx: &str, ic: usize, oc: usize) {
        add_wb(r, &format!("{pfx}.norm1"), vec![ic], ic);
        add_wb(r, &format!("{pfx}.conv1"), vec![oc, ic, 3, 3], oc);
        add_wb(r, &format!("{pfx}.norm2"), vec![oc], oc);
        add_wb(r, &format!("{pfx}.conv2"), vec![oc, oc, 3, 3], oc);
        if ic != oc {
            add_wb(r, &format!("{pfx}.conv_shortcut"), vec![oc, ic, 1, 1], oc);
        }
    }

    fn add_mid(r: &mut MemoryWeightResolver, pfx: &str, c: usize) {
        add_resnet(r, &format!("{pfx}.resnets.0"), c, c);
        add_wb(r, &format!("{pfx}.attentions.0.group_norm"), vec![c], c);
        for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
            add_wb(r, &format!("{pfx}.attentions.0.{leaf}"), vec![c, c], c);
        }
        add_resnet(r, &format!("{pfx}.resnets.1"), c, c);
    }

    fn populate_tiny_vae(cfg: &AutoencoderKlConfig) -> MemoryWeightResolver {
        let mut r = MemoryWeightResolver::new();
        let (ec, dc) = (
            &cfg.block_out_channels,
            cfg.effective_decoder_block_out_channels(),
        );
        let two_z = cfg.latent_channels * 2;
        add_wb(&mut r, "encoder.conv_in", vec![ec[0], cfg.in_channels, 3, 3], ec[0]);
        let mut prev = ec[0];
        for (i, &oc) in ec.iter().enumerate() {
            for j in 0..cfg.layers_per_block {
                add_resnet(&mut r, &format!("encoder.down_blocks.{i}.resnets.{j}"), if j == 0 { prev } else { oc }, oc);
            }
            if i + 1 < ec.len() {
                add_wb(&mut r, &format!("encoder.down_blocks.{i}.downsamplers.0.conv"), vec![oc, oc, 3, 3], oc);
            }
            prev = oc;
        }
        let last_e = *ec.last().unwrap();
        add_mid(&mut r, "encoder.mid_block", last_e);
        add_wb(&mut r, "encoder.conv_norm_out", vec![last_e], last_e);
        add_wb(&mut r, "encoder.conv_out", vec![two_z, last_e, 3, 3], two_z);
        if cfg.has_quant_conv {
            add_wb(&mut r, "quant_conv", vec![two_z, two_z, 1, 1], two_z);
        }
        if cfg.has_post_quant_conv {
            let z = cfg.latent_channels;
            add_wb(&mut r, "post_quant_conv", vec![z, z, 1, 1], z);
        }
        let rev_d: Vec<usize> = dc.iter().copied().rev().collect();
        add_wb(&mut r, "decoder.conv_in", vec![rev_d[0], cfg.latent_channels, 3, 3], rev_d[0]);
        add_mid(&mut r, "decoder.mid_block", rev_d[0]);
        prev = rev_d[0];
        for (i, &oc) in rev_d.iter().enumerate() {
            for j in 0..(cfg.layers_per_block + 1) {
                add_resnet(&mut r, &format!("decoder.up_blocks.{i}.resnets.{j}"), if j == 0 { prev } else { oc }, oc);
            }
            if i + 1 < rev_d.len() {
                add_wb(&mut r, &format!("decoder.up_blocks.{i}.upsamplers.0.conv"), vec![oc, oc, 3, 3], oc);
            }
            prev = oc;
        }
        let bot_d = *rev_d.last().unwrap();
        add_wb(&mut r, "decoder.conv_norm_out", vec![bot_d], bot_d);
        add_wb(&mut r, "decoder.conv_out", vec![cfg.out_channels, bot_d, 3, 3], cfg.out_channels);
        r
    }

    #[test]
    fn autoencoder_kl_encode_and_decode_bind_cleanly_on_sm120() {
        let cfg = AutoencoderKlConfig {
            in_channels: 3,
            latent_channels: 4,
            out_channels: 3,
            block_out_channels: vec![8, 16],
            decoder_block_out_channels: Some(vec![8, 12]),
            layers_per_block: 1,
            norm_num_groups: 4,
            norm_eps: 1e-6,
            scaling_factor: 0.3611,
            shift_factor: 0.1159,
            has_quant_conv: true,
            has_post_quant_conv: true,
            apply_scaling: true,
        };
        let resolver = populate_tiny_vae(&cfg);
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let check_sm120 = |graph: &strassen::OpGraph, expect_shape: &[usize]| {
            assert_eq!(
                graph.value_desc(graph.outputs[0]).unwrap().shape,
                expect_shape
            );
            let ladder =
                compile_plan_ladder_prepared(graph, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20))
                    .expect("AutoencoderKL plans on sm_120");
            for plan in &ladder.plans {
                bind_cuda_plan(graph, plan).expect("every AutoencoderKL op binds on sm_120");
            }
        };

        let rgb = TensorDesc::new(vec![1, 3, 8, 8], DType::Bf16, Layout::Nchw);
        let enc_graph = Net::record(&[("rgb", rgb)], &resolver, |net, xs| {
            autoencoder_kl_encode(net, xs[0], &cfg)
        })
        .expect("AutoencoderKL encode records cleanly");
        check_sm120(&enc_graph, &[1, 4, 4, 4]);

        let lat = TensorDesc::new(vec![1, 4, 4, 4], DType::Bf16, Layout::Nchw);
        let dec_graph = Net::record(&[("latent", lat)], &resolver, |net, xs| {
            autoencoder_kl_decode(net, xs[0], &cfg)
        })
        .expect("AutoencoderKL decode records cleanly");
        check_sm120(&dec_graph, &[1, 3, 8, 8]);
    }

    #[test]
    fn try_from_vae_config_refuses_batch_norm_and_non_unit_patch_size() {
        let mut ok_cfg = VaeConfig::sdxl();
        ok_cfg.has_batch_norm = false;
        ok_cfg.patch_size = 1;
        assert!(AutoencoderKlConfig::try_from(&ok_cfg).is_ok());

        let mut bn_cfg = ok_cfg.clone();
        bn_cfg.has_batch_norm = true;
        let err_bn = AutoencoderKlConfig::try_from(&bn_cfg)
            .expect_err("has_batch_norm=true must be refused loudly");
        assert!(matches!(err_bn, AuthorError::Unsupported { .. }));

        let mut patch_cfg = ok_cfg;
        patch_cfg.patch_size = 2;
        let err_patch = AutoencoderKlConfig::try_from(&patch_cfg)
            .expect_err("patch_size != 1 must be refused loudly");
        assert!(matches!(err_patch, AuthorError::Unsupported { .. }));
    }
}
