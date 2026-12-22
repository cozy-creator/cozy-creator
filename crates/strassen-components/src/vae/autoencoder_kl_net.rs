//! Pure, stateless [`Net`] encoder & decoder for Conv2d `AutoencoderKL` / `AutoencoderKLFlux2`
//! checkpoints (`cr-436` Phase 1).
//!
//! Covers FLUX.1, FLUX.2, FLUX.3 Klein, SDXL, FIBO-2, Ideogram 4.6, and asymmetric MOSS-Image
//! (`[96, 192, 384, 384]` decoder) checkpoints with zero weight structs, zero `WeightLoader`,
//! zero `StepCtx`, and zero separate VRAM budget. Every recorded op binds cleanly on CUDA
//! (`Sm120`) and executes through the unified `strassen::exec` arena & 4-regime planner.

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::author::{
    AuthorError, AuthorResult, CheckpointMount, CheckpointWeightStore, HostTensor, Net, Value,
};
use strassen::exec::{AttentionMask, AttentionParams, ExecError, PlanError};
use strassen::prelude::{DType, Layout, Request, Tensor};
use strassen_media::tiling::{
    TileGrid2d, accumulate_tile_nchw_f32, extract_tile_nchw_f32, feather_weights_2d,
    normalize_accumulated_nchw_f32,
};
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use crate::fixture::convert_bytes_to_f32;
use crate::vae::autoencoder_kl::VaeConfig;

fn default_bn_eps() -> f32 {
    1e-4
}

fn default_patch_size() -> usize {
    1
}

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
    /// Whether this VAE normalizes patchified latents via `bn.running_{mean,var}` (`AutoencoderKLFlux2`).
    #[serde(default)]
    pub has_batch_norm: bool,
    /// Epsilon used with `bn.running_var` (`1e-4` for `AutoencoderKLFlux2`).
    #[serde(default = "default_bn_eps")]
    pub batch_norm_eps: f32,
    /// Spatial patchification factor (`2` for `AutoencoderKLFlux2`, `1` for SDXL / FLUX.1).
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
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
            has_batch_norm: false,
            batch_norm_eps: 1e-4,
            patch_size: 1,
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

    /// FLUX.2 / FLUX.3 Klein / FIBO-2 / Ideogram 4.6 `AutoencoderKLFlux2` (`z = 32`, 2×2 patch + BN).
    pub fn flux2() -> Self {
        Self {
            latent_channels: 32,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            has_batch_norm: true,
            batch_norm_eps: 1e-4,
            patch_size: 2,
            ..Self::sdxl()
        }
    }

    /// Infer [`AutoencoderKlConfig`] directly from a `cozytensors/1` `"vae"` [`Component`].
    pub fn from_component(component: &Component) -> AuthorResult<Self> {
        let vae_cfg = VaeConfig::from_component(component).map_err(|e| AuthorError::InvalidOp {
            op: "AutoencoderKlConfig::from_component".into(),
            detail: e.to_string(),
        })?;
        Ok(Self::from(&vae_cfg))
    }

    #[inline]
    pub fn packed_latent_channels(&self) -> usize {
        self.latent_channels
            .saturating_mul(self.patch_size)
            .saturating_mul(self.patch_size)
    }

    /// Pixels per packed latent token (`spatial_scale_factor * patch_size`; `16` for FLUX.2/FLUX.3).
    #[inline]
    pub fn patch_px(&self) -> u32 {
        (self.spatial_scale_factor().saturating_mul(self.patch_size)) as u32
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
            || self.patch_size == 0
            || !self.batch_norm_eps.is_finite()
            || self.batch_norm_eps < 0.0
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

impl From<&VaeConfig> for AutoencoderKlConfig {
    fn from(v: &VaeConfig) -> Self {
        Self {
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
            has_batch_norm: v.has_batch_norm,
            batch_norm_eps: v.batch_norm_eps,
            patch_size: v.patch_size.max(1),
        }
    }
}

/// Mount a `cozytensors/1` `AutoencoderKL` / `AutoencoderKLFlux2` checkpoint component into
/// `store` under `slot` in BF16, plus F32 forward (`bn.*`) and inverse (`bn.inv.*`) BatchNorm
/// parameters when `bn.running_mean` & `bn.running_var` are present.
pub fn mount_autoencoder_kl_slot(
    store: &CheckpointWeightStore,
    slot: &str,
    checkpoint: Arc<Checkpoint>,
    component: &str,
) -> AuthorResult<AutoencoderKlConfig> {
    let comp = checkpoint
        .component(component)
        .map_err(|e| AuthorError::InvalidOp {
            op: "mount_autoencoder_kl_slot".into(),
            detail: format!("checkpoint missing '{component}' component: {e}"),
        })?;
    let cfg = AutoencoderKlConfig::from_component(comp)?;
    store.mount(
        CheckpointMount::new(slot, Arc::clone(&checkpoint), component)
            .with_target_dtype(DType::Bf16),
    )?;
    if cfg.has_batch_norm {
        let packed = cfg.packed_latent_channels();
        let read_bn = |key: &str| -> AuthorResult<Option<Vec<f32>>> {
            let Some(t) = comp.tensors.iter().find(|t| t.key == key) else {
                return Ok(None);
            };
            let raw = checkpoint
                .read(component, key)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "mount_autoencoder_kl_slot".into(),
                    detail: format!("read {component}.{key}: {e}"),
                })?;
            let vals = convert_bytes_to_f32(t.dtype.name(), &raw).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "mount_autoencoder_kl_slot".into(),
                    detail: format!("decode {component}.{key}: {e}"),
                }
            })?;
            if vals.len() != packed {
                return Err(AuthorError::InvalidShape {
                    op: "mount_autoencoder_kl_slot".into(),
                    detail: format!("{component}.{key} len {} != packed {packed}", vals.len()),
                });
            }
            Ok(Some(vals))
        };
        if let (Some(mean), Some(var)) = (
            read_bn("bn.running_mean")?,
            read_bn("bn.running_var")?,
        ) {
            let ones = vec![1.0_f32; packed];
            let zeros = vec![0.0_f32; packed];
            let stds: Vec<f32> = var
                .iter()
                .map(|&v| (v + cfg.batch_norm_eps).sqrt())
                .collect();
            store.insert_f32(slot, "bn.weight", [packed], &ones)?;
            store.insert_f32(slot, "bn.bias", [packed], &zeros)?;
            store.insert_f32(slot, "bn.running_mean", [packed], &mean)?;
            store.insert_f32(slot, "bn.running_var", [packed], &var)?;
            store.insert_f32(slot, "bn.inv.weight", [packed], &stds)?;
            store.insert_f32(slot, "bn.inv.bias", [packed], &mean)?;
            store.insert_f32(slot, "bn.inv.running_mean", [packed], &zeros)?;
            store.insert_f32(slot, "bn.inv.running_var", [packed], &ones)?;
        }
    }
    Ok(cfg)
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
                let up2x = up.upsample_nearest_2x(h_s)?;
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

/// Patchify `[1, z_c, rows*p, cols*p]` NCHW posterior mode latent into `[rows*cols, z_c*p*p]`
/// tokens and apply exact F32 `AutoencoderKLFlux2` `bn` normalization when mounted.
pub fn flux2_latent_nchw_to_tokens<'g>(
    net: &Net<'g>,
    latent: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let [n, z_c, h_lat, w_lat] = shape_nchw(net, latent, "flux2_latent_nchw_to_tokens")?;
    let p = cfg.patch_size;
    if n != 1 || z_c != cfg.latent_channels || !h_lat.is_multiple_of(p) || !w_lat.is_multiple_of(p) {
        return Err(AuthorError::InvalidShape {
            op: "flux2_latent_nchw_to_tokens".into(),
            detail: format!(
                "expected [1, {}, H_lat, W_lat] divisible by patch_size {p}, got [{n}, {z_c}, {h_lat}, {w_lat}]",
                cfg.latent_channels
            ),
        });
    }
    let (rows, cols, packed_c) = (h_lat / p, w_lat / p, cfg.packed_latent_channels());
    let mut grid = if p == 1 {
        latent
    } else {
        let r6 = net.reshape(latent, [1, z_c, rows, p, cols, p])?;
        let p6 = net.permute(r6, &[0, 1, 3, 5, 2, 4])?;
        net.reshape(p6, [1, packed_c, rows, cols])?
    };
    if cfg.has_batch_norm
        && net.has_weight("bn.weight")
        && net.has_weight("bn.bias")
        && net.has_weight("bn.running_mean")
        && net.has_weight("bn.running_var")
    {
        grid = net.batch_norm_2d("bn", grid, cfg.batch_norm_eps, false)?;
    }
    let nhwc = net.permute(grid, &[0, 2, 3, 1])?;
    net.reshape(nhwc, [rows * cols, packed_c])
}

/// Denormalize `[rows*cols, z_c*p*p]` FLUX.2/FLUX.3 tokens via `bn.inv` (when mounted) and
/// unpatchify back to `[1, z_c, rows*p, cols*p]` NCHW in `DType::Bf16`.
pub fn flux2_tokens_to_latent_nchw<'g>(
    net: &Net<'g>,
    tokens: Value<'g>,
    rows: usize,
    cols: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let shape = net.shape(tokens)?;
    let packed_c = cfg.packed_latent_channels();
    if shape.as_slice() != [rows * cols, packed_c] || rows == 0 || cols == 0 {
        return Err(AuthorError::InvalidShape {
            op: "flux2_tokens_to_latent_nchw".into(),
            detail: format!(
                "expected [{}, {packed_c}], got {shape:?} (rows={rows}, cols={cols})",
                rows * cols
            ),
        });
    }
    let mut grid = net.permute(net.reshape(tokens, [1, rows, cols, packed_c])?, &[0, 3, 1, 2])?;
    if cfg.has_batch_norm
        && net.has_weight("bn.inv.weight")
        && net.has_weight("bn.inv.bias")
        && net.has_weight("bn.inv.running_mean")
        && net.has_weight("bn.inv.running_var")
    {
        grid = net.batch_norm_2d("bn.inv", grid, 0.0, false)?;
    }
    if net.dtype(grid)? != DType::Bf16 {
        grid = net.cast(grid, DType::Bf16)?;
    }
    let p = cfg.patch_size;
    if p == 1 {
        Ok(grid)
    } else {
        let r6 = net.reshape(grid, [1, cfg.latent_channels, p, p, rows, cols])?;
        let p6 = net.permute(r6, &[0, 1, 4, 2, 5, 3])?;
        net.reshape(p6, [1, cfg.latent_channels, rows * p, cols * p])
    }
}

/// Complete on-device `AutoencoderKLFlux2` encode (`[1, C, H, W]` -> `[rows*cols, packed_c]` tokens).
pub fn flux2_vae_encode_tokens<'g>(
    net: &Net<'g>,
    rgb: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let mean = autoencoder_kl_encode(net, rgb, cfg)?;
    flux2_latent_nchw_to_tokens(net, mean, cfg)
}

/// Complete on-device `AutoencoderKLFlux2` decode (`[rows*cols, packed_c]` tokens -> `[1, out_c, H, W]`).
pub fn flux2_vae_decode_tokens<'g>(
    net: &Net<'g>,
    tokens: Value<'g>,
    rows: usize,
    cols: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let latent = flux2_tokens_to_latent_nchw(net, tokens, rows, cols, cfg)?;
    autoencoder_kl_decode(net, latent, cfg)
}

fn is_oom_or_infeasible(err: &AuthorError) -> bool {
    matches!(
        err,
        AuthorError::Exec(ExecError::OutOfMemory { .. } | ExecError::LadderExhausted { .. })
            | AuthorError::Plan(PlanError::InfeasibleFloor { .. })
    )
}

/// Untiled-first on-device `AutoencoderKLFlux2` encode inside a [`Request<'r>`], stepping down
/// to feathered overlapping tiles ONLY if an extreme VRAM cap triggers OOM / infeasible floor.
pub async fn encode_flux2_rgb_adaptive<'r>(
    req: &mut Request<'r>,
    rgb_nchw: HostTensor,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Tensor<'r>> {
    cfg.validate()?;
    let rgb_dev = req.import(rgb_nchw.clone()).await?;
    match req
        .compute(&rgb_dev, |ops, x| {
            flux2_vae_encode_tokens(&ops.slot(vae_slot)?, x, cfg)
        })
        .await
    {
        Ok(tokens) => {
            req.release(rgb_dev);
            return Ok(tokens);
        }
        Err(err) if !is_oom_or_infeasible(&err) => {
            req.release(rgb_dev);
            return Err(err);
        }
        Err(_) => {
            req.release(rgb_dev);
        }
    }

    let shape = rgb_nchw.shape();
    if shape.len() != 4 || shape[0] != 1 {
        return Err(AuthorError::InvalidShape {
            op: "encode_flux2_rgb_adaptive".into(),
            detail: format!("expected [1, C, H, W], got {shape:?}"),
        });
    }
    let (in_c, in_h, in_w) = (shape[1], shape[2], shape[3]);
    let scale = cfg.spatial_scale_factor();
    let (h_lat, w_lat) = (in_h / scale, in_w / scale);
    let rgb_f32 = rgb_nchw.to_f32()?;
    let max_lat = h_lat.max(w_lat);

    let mut last_err = None;
    for tile_lat in [128usize, 64, 32] {
        if tile_lat >= max_lat && tile_lat > 32 {
            continue;
        }
        let ov_lat = (tile_lat / 4).min(16);
        let grid = TileGrid2d::new(h_lat, w_lat, tile_lat, tile_lat, ov_lat, ov_lat).map_err(
            |e| AuthorError::InvalidShape {
                op: "encode_flux2_rgb_adaptive".into(),
                detail: e.to_string(),
            },
        )?;
        let mut acc = vec![0.0_f32; cfg.latent_channels * h_lat * w_lat];
        let mut wsum = vec![0.0_f32; h_lat * w_lat];
        let mut oom = false;
        for &lat_rect in grid.tiles() {
            let px_rect = lat_rect.scale(scale);
            let tile_rgb = extract_tile_nchw_f32(&rgb_f32, in_c, in_h, in_w, px_rect);
            let tile_host = HostTensor::from_f32_as(
                &tile_rgb,
                [1, in_c, px_rect.height, px_rect.width],
                DType::Bf16,
            )?
            .with_layout(Layout::Nchw);
            let tile_dev = req.import(tile_host).await?;
            let enc_res = req
                .compute(&tile_dev, |ops, x| {
                    autoencoder_kl_encode(&ops.slot(vae_slot)?, x, cfg)
                })
                .await;
            req.release(tile_dev);
            let tile_lat_dev = match enc_res {
                Ok(t) => t,
                Err(err) if is_oom_or_infeasible(&err) => {
                    last_err = Some(err);
                    oom = true;
                    break;
                }
                Err(err) => return Err(err),
            };
            let tile_lat_f32 = req.readback(&tile_lat_dev).await?.to_f32()?;
            req.release(tile_lat_dev);
            let feather = feather_weights_2d(lat_rect, h_lat, w_lat, grid.overlap_y, grid.overlap_x);
            accumulate_tile_nchw_f32(
                &mut acc,
                &mut wsum,
                &tile_lat_f32,
                cfg.latent_channels,
                h_lat,
                w_lat,
                lat_rect,
                &feather,
            );
        }
        if !oom {
            normalize_accumulated_nchw_f32(&mut acc, &wsum, cfg.latent_channels, h_lat, w_lat);
            let lat_host =
                HostTensor::from_f32_as(&acc, [1, cfg.latent_channels, h_lat, w_lat], DType::Bf16)?
                    .with_layout(Layout::Nchw);
            let lat_dev = req.import(lat_host).await?;
            let tokens = req
                .compute(&lat_dev, |ops, z| {
                    flux2_latent_nchw_to_tokens(&ops.slot(vae_slot)?, z, cfg)
                })
                .await;
            req.release(lat_dev);
            return tokens;
        }
    }
    Err(last_err.unwrap_or_else(|| AuthorError::InvalidOp {
        op: "encode_flux2_rgb_adaptive".into(),
        detail: "exhausted adaptive VAE encode tile sizes".into(),
    }))
}

/// Untiled-first on-device `AutoencoderKLFlux2` decode inside a [`Request<'r>`], stepping down
/// to feathered overlapping tiles ONLY if an extreme VRAM cap triggers OOM / infeasible floor.
pub async fn decode_flux2_tokens_adaptive<'r>(
    req: &mut Request<'r>,
    tokens: &Tensor<'r>,
    rows: usize,
    cols: usize,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<HostTensor> {
    cfg.validate()?;
    match req
        .compute(tokens, |ops, z| {
            flux2_vae_decode_tokens(&ops.slot(vae_slot)?, z, rows, cols, cfg)
        })
        .await
    {
        Ok(rgb_dev) => {
            let host = req.readback(&rgb_dev).await;
            req.release(rgb_dev);
            return host;
        }
        Err(err) if !is_oom_or_infeasible(&err) => return Err(err),
        Err(_) => {}
    }

    let unpatched_dev = req
        .compute(tokens, |ops, z| {
            flux2_tokens_to_latent_nchw(&ops.slot(vae_slot)?, z, rows, cols, cfg)
        })
        .await?;
    let unpatched_f32 = req.readback(&unpatched_dev).await?.to_f32()?;
    req.release(unpatched_dev);

    let (h_lat, w_lat) = (rows * cfg.patch_size, cols * cfg.patch_size);
    let scale = cfg.decoder_spatial_scale_factor();
    let (out_h, out_w) = (h_lat * scale, w_lat * scale);
    let max_lat = h_lat.max(w_lat);

    let mut last_err = None;
    for tile_lat in [128usize, 64, 32] {
        if tile_lat >= max_lat && tile_lat > 32 {
            continue;
        }
        let ov_lat = (tile_lat / 4).min(16);
        let grid = TileGrid2d::new(h_lat, w_lat, tile_lat, tile_lat, ov_lat, ov_lat).map_err(
            |e| AuthorError::InvalidShape {
                op: "decode_flux2_tokens_adaptive".into(),
                detail: e.to_string(),
            },
        )?;
        let mut acc = vec![0.0_f32; cfg.out_channels * out_h * out_w];
        let mut wsum = vec![0.0_f32; out_h * out_w];
        let mut oom = false;
        for &lat_rect in grid.tiles() {
            let tile_z = extract_tile_nchw_f32(
                &unpatched_f32,
                cfg.latent_channels,
                h_lat,
                w_lat,
                lat_rect,
            );
            let tile_host = HostTensor::from_f32_as(
                &tile_z,
                [1, cfg.latent_channels, lat_rect.height, lat_rect.width],
                DType::Bf16,
            )?
            .with_layout(Layout::Nchw);
            let tile_dev = req.import(tile_host).await?;
            let dec_res = req
                .compute(&tile_dev, |ops, z| {
                    autoencoder_kl_decode(&ops.slot(vae_slot)?, z, cfg)
                })
                .await;
            req.release(tile_dev);
            let tile_rgb_dev = match dec_res {
                Ok(t) => t,
                Err(err) if is_oom_or_infeasible(&err) => {
                    last_err = Some(err);
                    oom = true;
                    break;
                }
                Err(err) => return Err(err),
            };
            let tile_rgb_f32 = req.readback(&tile_rgb_dev).await?.to_f32()?;
            req.release(tile_rgb_dev);
            let out_rect = lat_rect.scale(scale);
            let feather = feather_weights_2d(
                out_rect,
                out_h,
                out_w,
                grid.overlap_y * scale,
                grid.overlap_x * scale,
            );
            accumulate_tile_nchw_f32(
                &mut acc,
                &mut wsum,
                &tile_rgb_f32,
                cfg.out_channels,
                out_h,
                out_w,
                out_rect,
                &feather,
            );
        }
        if !oom {
            normalize_accumulated_nchw_f32(&mut acc, &wsum, cfg.out_channels, out_h, out_w);
            return Ok(
                HostTensor::from_f32(&acc, [1, cfg.out_channels, out_h, out_w])?
                    .with_layout(Layout::Nchw),
            );
        }
    }
    Err(last_err.unwrap_or_else(|| AuthorError::InvalidOp {
        op: "decode_flux2_tokens_adaptive".into(),
        detail: "exhausted adaptive VAE decode tile sizes".into(),
    }))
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
            has_batch_norm: false,
            batch_norm_eps: 1e-4,
            patch_size: 1,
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
}
