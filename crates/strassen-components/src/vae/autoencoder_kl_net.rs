//! Pure, stateless [`Ops`] encoder & decoder for Conv2d `AutoencoderKL` /
//! `AutoencoderKLFlux2` checkpoints (`cr-436` Phase 1).
//!
//! Covers FLUX.1, FLUX.2, FLUX.3 Klein, SDXL, FIBO-2, Ideogram 4.6, and asymmetric MOSS-Image
//! (`[96, 192, 384, 384]` decoder) checkpoints.

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use strassen::author::{
    AuthorError, AuthorResult, CheckpointMount, CheckpointWeightStore, HostTensor, Value,
};
use strassen::author::tile::log_tile_step_down;
use strassen::exec::{
    AccumulationMask, ExecError, PlanError, PrecisionReq, WeightEncoding,
};
use strassen::prelude::{
    Approx, Attn, DType, Ops, Region, Request, Tensor, Tile, TilePlan, Window,
};
use strassen_media::tiling::tile_spans_1d;
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

use crate::fixture::convert_bytes_to_f32;
use crate::{Error, Result};

fn default_in_channels() -> u64 {
    3
}

fn default_true() -> bool {
    true
}

/// Supported `AutoencoderKL` VAE variants sharing the Conv2d encoder & decoder implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VaeVariant {
    Sdxl,
    Flux2,
}

impl VaeVariant {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sdxl" | "autoencoder-kl" | "autoencoderkl" => Ok(Self::Sdxl),
            "flux2" | "flux-2" | "autoencoder-kl-flux2" | "autoencoderklflux2" => Ok(Self::Flux2),
            other => Err(Error::Config(format!(
                "unknown --vae-variant {other:?}; expected sdxl|flux2"
            ))),
        }
    }
}

/// Exact structural hyperparameters of an `AutoencoderKL` / `AutoencoderKLFlux2` VAE
/// (encoder + decoder, including asymmetric decoder channels such as MOSS-Image).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaeConfig {
    pub variant: VaeVariant,
    #[serde(default = "default_in_channels")]
    pub in_channels: u64,
    pub latent_channels: u64,
    pub out_channels: u64,
    pub block_out_channels: Vec<u64>,
    /// Optional asymmetric decoder channel widths (e.g. `[96, 192, 384, 384]` for MOSS-Image's
    /// `AutoencoderKLFlux2`). When `None`, the decoder uses [`Self::block_out_channels`].
    #[serde(default)]
    pub decoder_block_out_channels: Option<Vec<u64>>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    #[serde(default = "default_true")]
    pub has_quant_conv: bool,
    pub has_post_quant_conv: bool,
    pub has_batch_norm: bool,
    pub batch_norm_eps: f32,
    pub patch_size: usize,
}

impl VaeConfig {
    pub fn sdxl() -> Self {
        Self {
            variant: VaeVariant::Sdxl,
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
            has_batch_norm: false,
            batch_norm_eps: 1e-4,
            patch_size: 1,
        }
    }

    pub fn flux2() -> Self {
        Self {
            variant: VaeVariant::Flux2,
            in_channels: 3,
            latent_channels: 32,
            out_channels: 3,
            block_out_channels: vec![128, 256, 512, 512],
            decoder_block_out_channels: None,
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            has_batch_norm: true,
            batch_norm_eps: 1e-4,
            patch_size: 2,
        }
    }

    /// MOSS-Image's asymmetric `AutoencoderKLFlux2`: encoder `[128, 256, 512, 512]` paired with
    /// lightweight decoder `[96, 192, 384, 384]`.
    pub fn moss_flux2() -> Self {
        Self {
            decoder_block_out_channels: Some(vec![96, 192, 384, 384]),
            ..Self::flux2()
        }
    }

    pub fn flux_2() -> Self {
        Self::flux2()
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

    pub fn moss_image() -> Self {
        Self::moss_flux2()
    }

    #[inline]
    pub fn effective_decoder_block_out_channels(&self) -> &[u64] {
        self.decoder_block_out_channels
            .as_deref()
            .unwrap_or(&self.block_out_channels)
    }

    #[inline]
    pub fn spatial_scale_factor(&self) -> u32 {
        1u32 << self.block_out_channels.len().saturating_sub(1)
    }

    #[inline]
    pub fn decoder_spatial_scale_factor(&self) -> u32 {
        1u32 << self
            .effective_decoder_block_out_channels()
            .len()
            .saturating_sub(1)
    }

    #[inline]
    pub fn packed_latent_channels(&self) -> u64 {
        self.latent_channels * ((self.patch_size * self.patch_size) as u64)
    }

    /// Parse [`VaeConfig`] directly from a `cozytensors/2` `"vae"` component's typed `config`
    /// map (zero tensor-shape or key-prefix heuristics, `tfs-324` Phase 3).
    pub fn from_config(component: &Component) -> Result<Self> {
        let json: serde_json::Value = component.config_as().map_err(|e| {
            Error::Config(format!(
                "invalid AutoencoderKL config JSON in component {:?}: {e}",
                component.name
            ))
        })?;
        let class_name = json
            .get("_class_name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(component.class.name.as_str());
        let is_flux2 = class_name == "AutoencoderKLFlux2"
            || json.get("has_batch_norm").and_then(serde_json::Value::as_bool) == Some(true)
            || json.get("latent_channels").and_then(serde_json::Value::as_u64) == Some(32);
        let mut cfg = if is_flux2 { Self::flux2() } else { Self::sdxl() };

        if let Some(v) = json.get("in_channels").and_then(serde_json::Value::as_u64) {
            cfg.in_channels = v;
        }
        if let Some(v) = json.get("latent_channels").and_then(serde_json::Value::as_u64) {
            cfg.latent_channels = v;
        }
        if let Some(v) = json.get("out_channels").and_then(serde_json::Value::as_u64) {
            cfg.out_channels = v;
        }
        if let Some(arr) = json
            .get("block_out_channels")
            .and_then(serde_json::Value::as_array)
        {
            let parsed: Vec<u64> = arr.iter().filter_map(serde_json::Value::as_u64).collect();
            if !parsed.is_empty() {
                cfg.block_out_channels = parsed;
                if cfg.decoder_block_out_channels.as_deref()
                    == Some(cfg.block_out_channels.as_slice())
                {
                    cfg.decoder_block_out_channels = None;
                }
            }
        }
        if let Some(arr) = json
            .get("decoder_block_out_channels")
            .and_then(serde_json::Value::as_array)
        {
            let parsed: Vec<u64> = arr.iter().filter_map(serde_json::Value::as_u64).collect();
            if !parsed.is_empty() {
                cfg.decoder_block_out_channels = if parsed == cfg.block_out_channels {
                    None
                } else {
                    Some(parsed)
                };
            }
        }
        if let Some(v) = json
            .get("layers_per_block")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.layers_per_block = v as usize;
        }
        if let Some(v) = json
            .get("norm_num_groups")
            .and_then(serde_json::Value::as_u64)
        {
            cfg.norm_num_groups = v as usize;
        }
        if let Some(v) = json.get("norm_eps").and_then(serde_json::Value::as_f64) {
            cfg.norm_eps = v as f32;
        }
        if let Some(v) = json
            .get("scaling_factor")
            .and_then(serde_json::Value::as_f64)
        {
            cfg.scaling_factor = v;
        }
        if let Some(v) = json.get("shift_factor").and_then(serde_json::Value::as_f64) {
            cfg.shift_factor = v;
        }
        if let Some(v) = json
            .get("has_quant_conv")
            .or_else(|| json.get("use_quant_conv"))
            .and_then(serde_json::Value::as_bool)
        {
            cfg.has_quant_conv = v;
        }
        if let Some(v) = json
            .get("has_post_quant_conv")
            .or_else(|| json.get("use_post_quant_conv"))
            .and_then(serde_json::Value::as_bool)
        {
            cfg.has_post_quant_conv = v;
        }
        if let Some(v) = json
            .get("has_batch_norm")
            .and_then(serde_json::Value::as_bool)
        {
            cfg.has_batch_norm = v;
        }
        if let Some(v) = json
            .get("batch_norm_eps")
            .and_then(serde_json::Value::as_f64)
        {
            cfg.batch_norm_eps = v as f32;
        }
        if let Some(v) = json.get("patch_size") {
            if let Some(n) = v.as_u64() {
                cfg.patch_size = n as usize;
            } else if let Some(n) = v
                .as_array()
                .and_then(|a| a.first())
                .and_then(serde_json::Value::as_u64)
            {
                cfg.patch_size = n as usize;
            }
        }

        if cfg.block_out_channels.is_empty()
            || cfg.block_out_channels.contains(&0)
            || cfg.effective_decoder_block_out_channels().is_empty()
            || cfg.effective_decoder_block_out_channels().contains(&0)
            || cfg.latent_channels == 0
            || cfg.in_channels == 0
            || cfg.out_channels == 0
            || cfg.patch_size == 0
        {
            return Err(Error::Config(
                "invalid AutoencoderKL dimensions in VAE component config".into(),
            ));
        }
        Ok(cfg)
    }
}

fn default_bn_eps() -> f32 {
    1e-4
}

fn default_patch_size() -> usize {
    1
}

/// Structural hyperparameters for stateless [`Ops`] `AutoencoderKL` encode / decode graphs.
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

    /// Parse [`AutoencoderKlConfig`] directly from a `cozytensors/2` `"vae"` [`Component`]'s
    /// typed config map (zero tensor-shape heuristics, `tfs-324` Phase 3).
    pub fn from_config(component: &Component) -> AuthorResult<Self> {
        let vae_cfg = VaeConfig::from_config(component).map_err(|e| AuthorError::InvalidOp {
            op: "AutoencoderKlConfig::from_config".into(),
            detail: e.to_string(),
        })?;
        Self::try_from(&vae_cfg)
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

impl TryFrom<&VaeConfig> for AutoencoderKlConfig {
    type Error = AuthorError;

    fn try_from(v: &VaeConfig) -> AuthorResult<Self> {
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
            has_batch_norm: v.has_batch_norm,
            batch_norm_eps: v.batch_norm_eps,
            patch_size: v.patch_size.max(1),
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Mount a `cozytensors/2` `AutoencoderKL` / `AutoencoderKLFlux2` checkpoint component into
/// `store` under `slot`:
/// - Preserves BF16 / F16 weights verbatim with zero CPU conversion.
/// - Converts any un-cast F32 conv/norm weights to BF16 so CUDA `group_norm_bf16` + cuDNN conv2d
///   bind cleanly without failing on F32-stored checkpoints.
/// - Mounts exact F32 forward (`bn.*`) and inverse (`bn.inv.*`) BatchNorm parameters when
///   `bn.running_mean` & `bn.running_var` are present (`AutoencoderKLFlux2`).
pub fn mount_autoencoder_kl_slot(
    store: &CheckpointWeightStore,
    slot: &str,
    checkpoint: Arc<Checkpoint>,
    component: &str,
) -> AuthorResult<AutoencoderKlConfig> {
    if !checkpoint.header().is_v2() {
        return Err(AuthorError::InvalidOp {
            op: "mount_autoencoder_kl_slot".into(),
            detail: tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
        });
    }
    let comp = checkpoint
        .component(component)
        .ok()
        .or_else(|| checkpoint.header().component("vae"))
        .or_else(|| checkpoint.header().component("model"))
        .or_else(|| {
            checkpoint.components().iter().find(|c| {
                checkpoint.header().component_arch(&c.name)
                    == Some(tensorfs::format::COZY_ARCH_AUTOENCODER_KL)
            })
        })
        .ok_or_else(|| AuthorError::InvalidOp {
            op: "mount_autoencoder_kl_slot".into(),
            detail: format!("checkpoint missing '{component}' VAE component"),
        })?;
    let comp_name = comp.name.clone();
    let cfg = AutoencoderKlConfig::from_config(comp)?;
    // Preserve native checkpoint weight dtypes verbatim (e.g. full IEEE FP32 for
    // `AutoencoderKLFlux2`, matching BFL & Diffusers `force_upcast: true` — `cr-668`).
    store.mount(CheckpointMount::new(slot, Arc::clone(&checkpoint), &comp_name))?;

    if cfg.has_batch_norm {
        let packed = cfg.packed_latent_channels();
        let read_bn = |key: &str| -> AuthorResult<Option<Vec<f32>>> {
            let Some(t) = comp.tensors.iter().find(|t| t.key == key) else {
                return Ok(None);
            };
            let raw = checkpoint
                .read(&comp_name, key)
                .map_err(|e| AuthorError::InvalidOp {
                    op: "mount_autoencoder_kl_slot".into(),
                    detail: format!("read {comp_name}.{key}: {e}"),
                })?;
            let vals = convert_bytes_to_f32(t.dtype.name(), &raw).map_err(|e| {
                AuthorError::InvalidOp {
                    op: "mount_autoencoder_kl_slot".into(),
                    detail: format!("decode {comp_name}.{key}: {e}"),
                }
            })?;
            if vals.len() != packed {
                return Err(AuthorError::InvalidShape {
                    op: "mount_autoencoder_kl_slot".into(),
                    detail: format!("{comp_name}.{key} len {} != packed {packed}", vals.len()),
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

// ============================================================================
// Paper-Port `Ops<'g>` Encoder, Decoder & On-Device `AutoencoderKLFlux2`
// ============================================================================

fn vae_weight_dtype(ops: &Ops<'_>, probe_key: &str, fallback: DType) -> DType {
    match ops.weight_encoding(probe_key).ok() {
        Some(WeightEncoding::F32) => DType::F32,
        Some(WeightEncoding::Bf16) => DType::Bf16,
        Some(WeightEncoding::F16) => DType::Fp16,
        _ => fallback,
    }
}

/// `Ops<'g>`-native `AutoencoderKL` encode (`[N, in_c, H, W]` -> `[N, z_c, H/scale, W/scale]`).
pub fn autoencoder_kl_encode_ops<'g>(
    ops: &Ops<'g>,
    rgb: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let [_, in_c, h, w] = shape_nchw_ops(ops, rgb, "autoencoder_kl_encode_ops")?;
    let scale = cfg.spatial_scale_factor();
    if in_c != cfg.in_channels
        || h == 0
        || w == 0
        || !h.is_multiple_of(scale)
        || !w.is_multiple_of(scale)
    {
        return Err(AuthorError::InvalidShape {
            op: "autoencoder_kl_encode_ops".to_owned(),
            detail: format!(
                "expected [N, {}, H, W] with H,W positive multiples of {scale}, got C={in_c}, H={h}, W={w}",
                cfg.in_channels
            ),
        });
    }

    let w_dt = vae_weight_dtype(ops, "encoder.conv_in.weight", ops.dtype(rgb)?);
    let rgb = if ops.dtype(rgb)? == w_dt {
        rgb
    } else {
        ops.cast(rgb, w_dt)?
    };
    let enc = ops.sub("encoder");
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
                h_s = resnet_block_ops(&down.sub(format!("resnets.{r}")), h_s, r_in, out_c, cfg)?;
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

    cur = mid_block_ops(&enc, cur, last_c, cfg)?;
    cur = enc.silu(enc.group_norm("conv_norm_out", cur, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let two_z = cfg.latent_channels * 2;
    cur = enc.conv2d("conv_out", cur, two_z, [3, 3], [1, 1], [1, 1])?;
    if cfg.has_quant_conv {
        cur = ops.conv2d("quant_conv", cur, two_z, [1, 1], [1, 1], [0, 0])?;
    }
    let mut mean = ops.slice(cur, 1, 0, cfg.latent_channels)?;
    if cfg.apply_scaling {
        if cfg.shift_factor.abs() > 1e-9 {
            mean = add_scalar_ops(ops, mean, -(cfg.shift_factor as f32))?;
        }
        if (cfg.scaling_factor - 1.0).abs() > 1e-9 {
            mean = ops.scale(mean, cfg.scaling_factor as f32)?;
        }
    }
    Ok(mean)
}

/// `Ops<'g>`-native `AutoencoderKL` decode (`[N, z_c, H_lat, W_lat]` -> `[N, out_c, H, W]`).
pub fn autoencoder_kl_decode_ops<'g>(
    ops: &Ops<'g>,
    latent: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let [_, z_c, h_lat, w_lat] = shape_nchw_ops(ops, latent, "autoencoder_kl_decode_ops")?;
    if z_c != cfg.latent_channels || h_lat == 0 || w_lat == 0 {
        return Err(AuthorError::InvalidShape {
            op: "autoencoder_kl_decode_ops".to_owned(),
            detail: format!(
                "expected [N, {}, H_lat, W_lat] with positive spatial dims, got C={z_c}, H={h_lat}, W={w_lat}",
                cfg.latent_channels
            ),
        });
    }

    let w_dt = vae_weight_dtype(ops, "decoder.conv_in.weight", ops.dtype(latent)?);
    let mut z = if ops.dtype(latent)? == w_dt {
        latent
    } else {
        ops.cast(latent, w_dt)?
    };
    if cfg.apply_scaling {
        if (cfg.scaling_factor - 1.0).abs() > 1e-9 {
            z = ops.scale(z, (1.0 / cfg.scaling_factor) as f32)?;
        }
        if cfg.shift_factor.abs() > 1e-9 {
            z = add_scalar_ops(ops, z, cfg.shift_factor as f32)?;
        }
    }
    if cfg.has_post_quant_conv {
        z = ops.conv2d(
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

    let dec = ops.sub("decoder");
    let mut cur = dec.conv2d("conv_in", z, top_c, [3, 3], [1, 1], [1, 1])?;
    cur = mid_block_ops(&dec, cur, top_c, cfg)?;

    let mut prev_c = top_c;
    for (stage_idx, &out_c) in rev_ch.iter().enumerate() {
        let has_up = stage_idx + 1 < rev_ch.len();
        cur = dec.block(stage_idx, "up_blocks", |up| {
            let mut h_s = cur;
            for r in 0..resnets_per_up {
                let r_in = if r == 0 { prev_c } else { out_c };
                h_s = resnet_block_ops(&up.sub(format!("resnets.{r}")), h_s, r_in, out_c, cfg)?;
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
    ops: &Ops<'g>,
    latent: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let [n, z_c, h_lat, w_lat] = shape_nchw_ops(ops, latent, "flux2_latent_nchw_to_tokens")?;
    let p = cfg.patch_size;
    if n != 1 || z_c != cfg.latent_channels || !h_lat.is_multiple_of(p) || !w_lat.is_multiple_of(p)
    {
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
        let r6 = ops.reshape(latent, [1, z_c, rows, p, cols, p])?;
        let p6 = ops.permute(r6, &[0, 1, 3, 5, 2, 4])?;
        ops.reshape(p6, [1, packed_c, rows, cols])?
    };
    if cfg.has_batch_norm
        && ops.has_weight("bn.weight")
        && ops.has_weight("bn.bias")
        && ops.has_weight("bn.running_mean")
        && ops.has_weight("bn.running_var")
    {
        grid = ops.batch_norm_2d("bn", grid, cfg.batch_norm_eps, false)?;
    }
    let nhwc = ops.permute(grid, &[0, 2, 3, 1])?;
    ops.reshape(nhwc, [rows * cols, packed_c])
}

/// Denormalize `[rows*cols, z_c*p*p]` FLUX.2/FLUX.3 tokens via `bn.inv` (when mounted) and
/// unpatchify back to `[1, z_c, rows*p, cols*p]` NCHW matching the decoder's native weight dtype
/// (`DType::F32` for FP32 `AutoencoderKLFlux2`, `DType::Bf16`/`Fp16` for half-precision checkpoints).
pub fn flux2_tokens_to_latent_nchw<'g>(
    ops: &Ops<'g>,
    tokens: Value<'g>,
    rows: usize,
    cols: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    cfg.validate()?;
    let shape = ops.shape(tokens)?;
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
    let mut grid = ops.permute(ops.reshape(tokens, [1, rows, cols, packed_c])?, &[0, 3, 1, 2])?;
    if cfg.has_batch_norm
        && ops.has_weight("bn.inv.weight")
        && ops.has_weight("bn.inv.bias")
        && ops.has_weight("bn.inv.running_mean")
        && ops.has_weight("bn.inv.running_var")
    {
        grid = ops.batch_norm_2d("bn.inv", grid, 0.0, false)?;
    }
    let target_dt = vae_weight_dtype(ops, "decoder.conv_in.weight", DType::F32);
    if ops.dtype(grid)? != target_dt {
        grid = ops.cast(grid, target_dt)?;
    }
    let p = cfg.patch_size;
    if p == 1 {
        Ok(grid)
    } else {
        let r6 = ops.reshape(grid, [1, cfg.latent_channels, p, p, rows, cols])?;
        let p6 = ops.permute(r6, &[0, 1, 4, 2, 5, 3])?;
        ops.reshape(p6, [1, cfg.latent_channels, rows * p, cols * p])
    }
}

/// Complete on-device `AutoencoderKLFlux2` encode (`[1, C, H, W]` -> `[rows*cols, packed_c]` tokens).
pub fn flux2_vae_encode_tokens<'g>(
    ops: &Ops<'g>,
    rgb: Value<'g>,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let mean = autoencoder_kl_encode_ops(ops, rgb, cfg)?;
    flux2_latent_nchw_to_tokens(ops, mean, cfg)
}

/// Complete on-device `AutoencoderKLFlux2` decode (`[rows*cols, packed_c]` tokens -> `[1, out_c, H, W]`).
pub fn flux2_vae_decode_tokens<'g>(
    ops: &Ops<'g>,
    tokens: Value<'g>,
    rows: usize,
    cols: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let latent = flux2_tokens_to_latent_nchw(ops, tokens, rows, cols, cfg)?;
    autoencoder_kl_decode_ops(ops, latent, cfg)
}

fn is_oom_or_infeasible(err: &AuthorError) -> bool {
    matches!(
        err,
        AuthorError::Exec(ExecError::OutOfMemory { .. } | ExecError::LadderExhausted { .. })
            | AuthorError::Plan(PlanError::InfeasibleFloor { .. })
    )
}

/// Untiled-first on-device `AutoencoderKLFlux2` encode inside a [`Request<'r>`], stepping down
/// to on-device feathered tiles (`req.tile_map`) ONLY if an extreme VRAM cap triggers OOM.
pub async fn encode_flux2_rgb_adaptive<'r>(
    req: &mut Request<'r>,
    rgb_nchw: HostTensor,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Tensor<'r>> {
    cfg.validate()?;
    let rgb_dev = req.import(rgb_nchw).await?;
    let mut lacked = match req
        .compute(&rgb_dev, |ops, x| {
            flux2_vae_encode_tokens(&ops.slot(vae_slot)?, x, cfg)
        })
        .await
    {
        Ok(toks) => return Ok(toks),
        Err(err) if is_oom_or_infeasible(&err) => err,
        Err(err) => return Err(err),
    };

    let shape = rgb_dev.shape();
    let scale = cfg.spatial_scale_factor();
    let (h_lat, w_lat) = (shape[2] / scale, shape[3] / scale);
    let max_lat = h_lat.max(w_lat);
    let (rank, mut attempt, mut tried) = (req.distributed().rank().rank, 0, None);
    for tile_lat in [128usize, 64, 32] {
        if tile_lat >= max_lat && tile_lat > 32 {
            continue;
        }
        let next = Some(tile_lat * scale);
        log_tile_step_down(rank, false, attempt, (1, tried), (1, next), &lacked);
        (attempt, tried) = (attempt + 1, next);
        let ov_lat = (tile_lat / 4).min(16);
        if h_lat == 0 || w_lat == 0 {
            return Err(AuthorError::InvalidShape {
                op: "encode_flux2_rgb_adaptive".into(),
                detail: format!("non-zero latent dims required, got {h_lat}x{w_lat}"),
            });
        }
        let y_spans = tile_spans_1d(h_lat, tile_lat.min(h_lat), ov_lat.min(tile_lat.saturating_sub(1)));
        let x_spans = tile_spans_1d(w_lat, tile_lat.min(w_lat), ov_lat.min(tile_lat.saturating_sub(1)));
        let mut tiles = Vec::with_capacity(y_spans.len() * x_spans.len());
        for &(y, th) in &y_spans {
            for &(x, tw) in &x_spans {
                tiles.push(Tile::new(
                    Region::rect_2d(y * scale, x * scale, th * scale, tw * scale),
                    Region::rect_2d(y, x, th, tw),
                    Window::Ramp,
                ));
            }
        }
        let plan = TilePlan::approximate("flux2_vae_encode", tiles);
        match req
            .tile_map(&rgb_dev, &plan, |ops, x_tile| {
                autoencoder_kl_encode_ops(&ops.slot(vae_slot)?, x_tile, cfg)
            })
            .await
        {
            Ok(latent_nchw) => {
                return req
                    .compute(&latent_nchw, |ops, z| {
                        flux2_latent_nchw_to_tokens(&ops.slot(vae_slot)?, z, cfg)
                    })
                    .await;
            }
            Err(err) if is_oom_or_infeasible(&err) => lacked = err,
            Err(err) => return Err(err),
        }
    }
    Err(lacked)
}

/// Untiled-first on-device `AutoencoderKLFlux2` decode inside a [`Request<'r>`], stepping down
/// to on-device feathered tiles (`req.tile_map`) ONLY if an extreme VRAM cap triggers OOM.
pub async fn decode_flux2_tokens_adaptive<'r>(
    req: &mut Request<'r>,
    tokens: &Tensor<'r>,
    rows: usize,
    cols: usize,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Tensor<'r>> {
    cfg.validate()?;
    let mut lacked = match req
        .compute(tokens, |ops, z| {
            flux2_vae_decode_tokens(&ops.slot(vae_slot)?, z, rows, cols, cfg)
        })
        .await
    {
        Ok(rgb_dev) => return Ok(rgb_dev),
        Err(err) if is_oom_or_infeasible(&err) => err,
        Err(err) => return Err(err),
    };

    let unpatched_dev = req
        .compute(tokens, |ops, z| {
            flux2_tokens_to_latent_nchw(&ops.slot(vae_slot)?, z, rows, cols, cfg)
        })
        .await?;

    let (h_lat, w_lat) = (rows * cfg.patch_size, cols * cfg.patch_size);
    let scale = cfg.decoder_spatial_scale_factor();
    let max_lat = h_lat.max(w_lat);
    let (rank, mut attempt, mut tried) = (req.distributed().rank().rank, 0, None);
    for tile_lat in [128usize, 64, 32] {
        if tile_lat >= max_lat && tile_lat > 32 {
            continue;
        }
        let next = Some(tile_lat * scale);
        log_tile_step_down(rank, false, attempt, (1, tried), (1, next), &lacked);
        (attempt, tried) = (attempt + 1, next);
        let ov_lat = (tile_lat / 4).min(16);
        if h_lat == 0 || w_lat == 0 {
            return Err(AuthorError::InvalidShape {
                op: "decode_flux2_tokens_adaptive".into(),
                detail: format!("non-zero latent dims required, got {h_lat}x{w_lat}"),
            });
        }
        let y_spans = tile_spans_1d(h_lat, tile_lat.min(h_lat), ov_lat.min(tile_lat.saturating_sub(1)));
        let x_spans = tile_spans_1d(w_lat, tile_lat.min(w_lat), ov_lat.min(tile_lat.saturating_sub(1)));
        let mut tiles = Vec::with_capacity(y_spans.len() * x_spans.len());
        for &(y, th) in &y_spans {
            for &(x, tw) in &x_spans {
                tiles.push(Tile::new(
                    Region::rect_2d(y, x, th, tw),
                    Region::rect_2d(y * scale, x * scale, th * scale, tw * scale),
                    Window::Ramp,
                ));
            }
        }
        let plan = TilePlan::approximate("flux2_vae_decode", tiles);
        match req
            .tile_map(&unpatched_dev, &plan, |ops, z_tile| {
                autoencoder_kl_decode_ops(&ops.slot(vae_slot)?, z_tile, cfg)
            })
            .await
        {
            Ok(rgb_dev) => return Ok(rgb_dev),
            Err(err) if is_oom_or_infeasible(&err) => lacked = err,
            Err(err) => return Err(err),
        }
    }
    Err(lacked)
}

fn shape_nchw_ops<'g>(ops: &Ops<'g>, x: Value<'g>, op: &str) -> AuthorResult<[usize; 4]> {
    let shape = ops.shape(x)?;
    shape
        .as_slice()
        .try_into()
        .map_err(|_| AuthorError::InvalidShape {
            op: op.to_owned(),
            detail: format!("expected 4D NCHW tensor, got {shape:?}"),
        })
}

/// Add a scalar constant `delta` via bindable elementwise ops (`two_sigmoid(x * 0) == 1`).
fn add_scalar_ops<'g>(ops: &Ops<'g>, x: Value<'g>, delta: f32) -> AuthorResult<Value<'g>> {
    let ones = ops.two_sigmoid(ops.scale(x, 0.0)?)?;
    ops.add(x, ops.scale(ones, delta)?)
}

fn mid_block_ops<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    c: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    ops.block_named("mid_block", |mid| {
        let h0 = resnet_block_ops(&mid.sub("resnets.0"), x, c, c, cfg)?;
        let ha = mid_attention_ops(&mid.sub("attentions.0"), h0, c, cfg)?;
        resnet_block_ops(&mid.sub("resnets.1"), ha, c, c, cfg)
    })
}

fn resnet_block_ops<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    in_c: usize,
    out_c: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let h = ops.silu(ops.group_norm("norm1", x, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let h = ops.conv2d("conv1", h, out_c, [3, 3], [1, 1], [1, 1])?;
    let h = ops.silu(ops.group_norm("norm2", h, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let h = ops.conv2d("conv2", h, out_c, [3, 3], [1, 1], [1, 1])?;
    let skip = if in_c != out_c {
        ops.conv2d("conv_shortcut", x, out_c, [1, 1], [1, 1], [0, 0])?
    } else {
        x
    };
    ops.add(h, skip)
}

fn mid_attention_ops<'g>(
    ops: &Ops<'g>,
    x: Value<'g>,
    c: usize,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Value<'g>> {
    let [n, ch, h, w] = shape_nchw_ops(ops, x, "mid_attention_ops")?;
    let seq = h * w;
    let normed = ops.group_norm("group_norm", x, cfg.norm_num_groups, cfg.norm_eps)?;
    let flat = ops.permute(ops.reshape(normed, [n, ch, seq])?, &[0, 2, 1])?;
    let q = ops.reshape(ops.linear_opt_bias("to_q", flat, c)?, [n, seq, 1, c])?;
    let k = ops.reshape(ops.linear_opt_bias("to_k", flat, c)?, [n, seq, 1, c])?;
    let v = ops.reshape(ops.linear_opt_bias("to_v", flat, c)?, [n, seq, 1, c])?;
    let (attn_prec, attn_approx) = if ops.dtype(x)? == DType::F32 {
        (PrecisionReq::exact_dense(), Approx::Exact)
    } else {
        (
            PrecisionReq::exact_dense().with_accumulation(
                AccumulationMask::F32
                    .union(AccumulationMask::BF16)
                    .union(AccumulationMask::F16),
            ),
            Approx::MayApproximate {
                protect_layers: false,
                protect_steps: false,
            },
        )
    };
    let attn = ops.with_precision(attn_prec).attention(
        q,
        &[(k, v)],
        &Attn {
            approx: attn_approx,
            ..Attn::new(1, 1, c)
        },
    )?;
    let proj = ops
        .sub("to_out")
        .linear_opt_bias("0", ops.reshape(attn, [n, seq, c])?, c)?;
    let proj_nchw = ops.reshape(ops.permute(proj, &[0, 2, 1])?, [n, c, h, w])?;
    ops.add(x, proj_nchw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::convert_bytes_to_bf16;
    use tensorfs::format::{Body, Dtype as CozyDtype, Location, Tensor as CozyTensor};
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
        add_wb(
            &mut r,
            "encoder.conv_in",
            vec![ec[0], cfg.in_channels, 3, 3],
            ec[0],
        );
        let mut prev = ec[0];
        for (i, &oc) in ec.iter().enumerate() {
            for j in 0..cfg.layers_per_block {
                add_resnet(
                    &mut r,
                    &format!("encoder.down_blocks.{i}.resnets.{j}"),
                    if j == 0 { prev } else { oc },
                    oc,
                );
            }
            if i + 1 < ec.len() {
                add_wb(
                    &mut r,
                    &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                    vec![oc, oc, 3, 3],
                    oc,
                );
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
        add_wb(
            &mut r,
            "decoder.conv_in",
            vec![rev_d[0], cfg.latent_channels, 3, 3],
            rev_d[0],
        );
        add_mid(&mut r, "decoder.mid_block", rev_d[0]);
        prev = rev_d[0];
        for (i, &oc) in rev_d.iter().enumerate() {
            for j in 0..(cfg.layers_per_block + 1) {
                add_resnet(
                    &mut r,
                    &format!("decoder.up_blocks.{i}.resnets.{j}"),
                    if j == 0 { prev } else { oc },
                    oc,
                );
            }
            if i + 1 < rev_d.len() {
                add_wb(
                    &mut r,
                    &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                    vec![oc, oc, 3, 3],
                    oc,
                );
            }
            prev = oc;
        }
        let bot_d = *rev_d.last().unwrap();
        add_wb(&mut r, "decoder.conv_norm_out", vec![bot_d], bot_d);
        add_wb(
            &mut r,
            "decoder.conv_out",
            vec![cfg.out_channels, bot_d, 3, 3],
            cfg.out_channels,
        );
        if cfg.has_batch_norm {
            let packed = cfg.packed_latent_channels();
            for pfx in ["bn", "bn.inv"] {
                for leaf in ["weight", "bias", "running_mean", "running_var"] {
                    r.insert_f32("model", format!("{pfx}.{leaf}"), vec![packed])
                        .unwrap();
                }
            }
        }
        r
    }

    #[test]
    fn autoencoder_kl_and_flux2_bn_ops_bind_cleanly_on_sm120() {
        let cfg = AutoencoderKlConfig {
            in_channels: 3,
            latent_channels: 4,
            out_channels: 3,
            block_out_channels: vec![8, 16],
            decoder_block_out_channels: Some(vec![8, 12]),
            layers_per_block: 1,
            norm_num_groups: 4,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            apply_scaling: true,
            has_batch_norm: true,
            batch_norm_eps: 1e-4,
            patch_size: 2,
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
            for plan in ladder.plans().unwrap() {
                bind_cuda_plan(graph, plan).expect("every AutoencoderKL op binds on sm_120");
            }
        };

        let rgb = TensorDesc::new(vec![1, 3, 8, 8], DType::Bf16, Layout::Nchw);
        let enc_graph = Ops::record(&[("rgb", rgb.clone())], &resolver, |ops, xs| {
            autoencoder_kl_encode_ops(ops, xs[0], &cfg)
        })
        .expect("AutoencoderKL encode ops records cleanly");
        check_sm120(&enc_graph, &[1, 4, 4, 4]);

        let flux2_enc = Ops::record(&[("rgb", rgb)], &resolver, |ops, xs| {
            flux2_vae_encode_tokens(ops, xs[0], &cfg)
        })
        .expect("Flux2 encode tokens records cleanly");
        check_sm120(&flux2_enc, &[4, 16]);

        let toks = TensorDesc::contiguous(vec![4, 16], DType::F32);
        let flux2_dec = Ops::record(&[("tokens", toks)], &resolver, |ops, xs| {
            flux2_vae_decode_tokens(ops, xs[0], 2, 2, &cfg)
        })
        .expect("Flux2 decode tokens records cleanly");
        check_sm120(&flux2_dec, &[1, 3, 8, 8]);
    }

    #[test]
    fn mount_autoencoder_kl_slot_converts_f32_and_preserves_bf16_and_bn() {
        use std::collections::BTreeMap;
        use strassen::author::WeightResolver;
        use strassen::exec::WeightByteSource;
        use tensorfs::format::{
            CHUNKS_DIR, COZY_ARCH_AUTOENCODER_KL, ClassRef, ComponentV2, Config,
            GROUP_PINNED_SHARED, GroupKind, GroupMeta, HEADER_PATH, Header, Metadata, ObjectRef,
        };

        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(CHUNKS_DIR)).unwrap();

        let align = tensorfs::format::ALIGN as usize;
        let mut chunk = Vec::new();
        let mut push_aligned = |bytes: &[u8]| -> Location {
            let rem = chunk.len() % align;
            if rem != 0 {
                chunk.resize(chunk.len() + (align - rem), 0);
            }
            let offset = chunk.len() as u64;
            chunk.extend_from_slice(bytes);
            Location {
                chunk: 0,
                offset,
                length: bytes.len() as u64,
            }
        };

        let f32_a: Vec<u8> = [1.0f32, -2.5, 3.25, 0.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let f32_b: Vec<u8> = [0.25f32, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let bf16_keep = convert_bytes_to_bf16("F32", &f32_a).unwrap();
        let bn_mean: Vec<u8> = [0.5f32; 16].into_iter().flat_map(f32::to_le_bytes).collect();
        let bn_var: Vec<u8> = [3.9999f32; 16]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        let loc_a = push_aligned(&f32_a);
        let loc_b = push_aligned(&f32_b);
        let loc_bf16 = push_aligned(&bf16_keep);
        let loc_mean = push_aligned(&bn_mean);
        let loc_var = push_aligned(&bn_var);

        let chunk_len = chunk.len().div_ceil(align) * align;
        chunk.resize(chunk_len, 0);
        let chunk_ref = ObjectRef::of(&chunk);
        std::fs::write(dir.path().join(CHUNKS_DIR).join(&chunk_ref.sha256), &chunk).unwrap();

        let mut cfg_map = Config::new();
        cfg_map.insert("in_channels".into(), serde_json::json!(3));
        cfg_map.insert("out_channels".into(), serde_json::json!(3));
        cfg_map.insert("latent_channels".into(), serde_json::json!(4));
        cfg_map.insert("block_out_channels".into(), serde_json::json!([8, 16]));
        cfg_map.insert("layers_per_block".into(), serde_json::json!(1));
        cfg_map.insert("norm_num_groups".into(), serde_json::json!(4));
        cfg_map.insert("patch_size".into(), serde_json::json!(2));

        let comp = Component {
            name: "vae".into(),
            class: ClassRef::new("diffusers", "0.35.0", "AutoencoderKLFlux2"),
            config: cfg_map,
            tensors: vec![
                CozyTensor {
                    key: "decoder.conv_out.weight".into(),
                    dtype: CozyDtype::F32,
                    shape: vec![4],
                    body: Body::Data(loc_a),
                },
                CozyTensor {
                    key: "decoder.conv_out.bias".into(),
                    dtype: CozyDtype::F32,
                    shape: vec![2],
                    body: Body::Data(loc_b),
                },
                CozyTensor {
                    key: "encoder.conv_in.weight".into(),
                    dtype: CozyDtype::BF16,
                    shape: vec![4],
                    body: Body::Data(loc_bf16),
                },
                CozyTensor {
                    key: "bn.running_mean".into(),
                    dtype: CozyDtype::F32,
                    shape: vec![16],
                    body: Body::Data(loc_mean),
                },
                CozyTensor {
                    key: "bn.running_var".into(),
                    dtype: CozyDtype::F32,
                    shape: vec![16],
                    body: Body::Data(loc_var),
                },
            ],
            assets: BTreeMap::new(),
            config_file: None,
        };
        let tensor_groups = vec![GROUP_PINNED_SHARED; comp.tensors.len()];
        let groups = BTreeMap::from([(
            GROUP_PINNED_SHARED,
            GroupMeta {
                kind: GroupKind::PinnedShared,
                aligned_bytes: chunk_ref.length,
            },
        )]);
        let header = Header::new_v2(
            vec![chunk_ref],
            None,
            vec![ComponentV2 {
                component: comp,
                arch: COZY_ARCH_AUTOENCODER_KL.into(),
                groups,
                tensor_groups,
            }],
            Metadata::new(),
        )
        .unwrap();
        std::fs::write(dir.path().join(HEADER_PATH), header.to_cbor().unwrap()).unwrap();

        let ck = Arc::new(Checkpoint::folder(dir.path(), None).unwrap());
        let store = CheckpointWeightStore::new();
        let cfg = mount_autoencoder_kl_slot(&store, "vae", ck, "vae").unwrap();
        assert!(cfg.has_batch_norm);

        // Plain F32 weights preserved verbatim as F32 (`cr-668`, matching BFL/Diffusers `force_upcast`).
        assert_eq!(
            store.resolve("vae", "decoder.conv_out.weight").unwrap().encoding,
            WeightEncoding::F32
        );
        assert_eq!(
            store.load_weight_bytes("vae", "decoder.conv_out.weight").unwrap(),
            f32_a
        );
        assert_eq!(
            store.resolve("vae", "decoder.conv_out.bias").unwrap().encoding,
            WeightEncoding::F32
        );
        assert_eq!(
            store.load_weight_bytes("vae", "decoder.conv_out.bias").unwrap(),
            f32_b
        );
        // BF16 weights preserved verbatim.
        assert_eq!(
            store.resolve("vae", "encoder.conv_in.weight").unwrap().encoding,
            WeightEncoding::Bf16
        );
        assert_eq!(
            store.load_weight_bytes("vae", "encoder.conv_in.weight").unwrap(),
            bf16_keep
        );
        // BN forward and inverse F32 overrides populated.
        assert_eq!(
            store.resolve("vae", "bn.inv.weight").unwrap().encoding,
            WeightEncoding::F32
        );
        let inv_w = store.load_weight_bytes("vae", "bn.inv.weight").unwrap();
        let inv_w0 = f32::from_le_bytes(inv_w[..4].try_into().unwrap());
        assert!((inv_w0 - 2.0_f32).abs() < 1e-4, "expected sqrt(3.9999+1e-4)=2.0, got {inv_w0}");
    }

    #[test]
    fn alphavae_config_parses_four_channels_from_v2_config_and_binds_on_sm120() {
        use std::collections::BTreeMap;
        use tensorfs::format::ClassRef;

        let comp = Component {
            name: "vae".into(),
            class: ClassRef::new("diffusers", "0.35.0", "AutoencoderKLFlux2"),
            config: serde_json::json!({
                "in_channels": 4,
                "out_channels": 4,
                "latent_channels": 32,
                "block_out_channels": [128, 256, 512, 512],
                "layers_per_block": 2,
                "has_batch_norm": true,
                "has_quant_conv": true,
                "has_post_quant_conv": true,
                "patch_size": 2
            })
            .as_object()
            .unwrap()
            .clone(),
            tensors: Vec::new(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        let inferred = AutoencoderKlConfig::from_config(&comp).unwrap();
        assert_eq!(
            (
                inferred.in_channels,
                inferred.out_channels,
                inferred.latent_channels,
                inferred.patch_size
            ),
            (4, 4, 32, 2)
        );
        assert!(inferred.has_batch_norm);

        // 4-channel Flux2 encode + decode graphs record & bind cleanly on sm_120.
        let cfg = AutoencoderKlConfig {
            in_channels: 4, latent_channels: 4, out_channels: 4,
            block_out_channels: vec![8, 16], decoder_block_out_channels: None,
            layers_per_block: 1, norm_num_groups: 4, ..AutoencoderKlConfig::flux2()
        };
        let resolver = populate_tiny_vae(&cfg);
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30, vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0,
        };
        let check_sm120 = |g: &strassen::OpGraph, expect: &[usize]| {
            assert_eq!(g.value_desc(g.outputs[0]).unwrap().shape, expect);
            let ladder = compile_plan_ladder_prepared(g, ExecTarget::Sm120, &budget, |_, _| Ok(1 << 20)).unwrap();
            for plan in ladder.plans().unwrap() {
                bind_cuda_plan(g, plan).unwrap();
            }
        };
        let rgba = TensorDesc::new(vec![1, 4, 8, 8], DType::Bf16, Layout::Nchw);
        let enc_g = Ops::record(&[("rgba", rgba)], &resolver, |ops, xs| flux2_vae_encode_tokens(ops, xs[0], &cfg)).unwrap();
        check_sm120(&enc_g, &[4, 16]);
        let toks = TensorDesc::contiguous(vec![4, 16], DType::F32);
        let dec_g = Ops::record(&[("tokens", toks)], &resolver, |ops, xs| flux2_vae_decode_tokens(ops, xs[0], 2, 2, &cfg)).unwrap();
        check_sm120(&dec_g, &[1, 4, 8, 8]);
    }

    #[test]
    fn autoencoder_kl_flux2_f32_binds_cleanly_on_sm89_and_sm120() {
        // Real AutoencoderKLFlux2 mid-block width (`512` > 256) with native F32 weights:
        // verifies `group_norm_f32`, `conv2d_f32`, `cublaslt_matmul_f32`, and
        // `single_head_sdpa_tiled_f32` bind cleanly on both Sm89 and Sm120 with ZERO BF16 casts.
        let cfg = AutoencoderKlConfig {
            in_channels: 3,
            latent_channels: 4,
            out_channels: 3,
            block_out_channels: vec![32, 512],
            decoder_block_out_channels: None,
            layers_per_block: 1,
            norm_num_groups: 32,
            ..AutoencoderKlConfig::flux2()
        };
        let mut r = MemoryWeightResolver::new();
        let add_f32 = |r: &mut MemoryWeightResolver, key: &str, w_shape: Vec<usize>, b_dim: usize| {
            r.insert_shaped("model", format!("{key}.weight"), w_shape, WeightEncoding::F32)
                .unwrap();
            r.insert_shaped("model", format!("{key}.bias"), vec![b_dim], WeightEncoding::F32)
                .unwrap();
        };
        let add_resnet_f32 = |r: &mut MemoryWeightResolver, prefix: &str, in_c: usize, out_c: usize| {
            add_f32(r, &format!("{prefix}.norm1"), vec![in_c], in_c);
            add_f32(r, &format!("{prefix}.conv1"), vec![out_c, in_c, 3, 3], out_c);
            add_f32(r, &format!("{prefix}.norm2"), vec![out_c], out_c);
            add_f32(r, &format!("{prefix}.conv2"), vec![out_c, out_c, 3, 3], out_c);
            if in_c != out_c {
                add_f32(r, &format!("{prefix}.conv_shortcut"), vec![out_c, in_c, 1, 1], out_c);
            }
        };
        let add_mid_f32 = |r: &mut MemoryWeightResolver, prefix: &str, c: usize| {
            add_resnet_f32(r, &format!("{prefix}.mid_block.resnets.0"), c, c);
            add_f32(r, &format!("{prefix}.mid_block.attentions.0.group_norm"), vec![c], c);
            for p in ["to_q", "to_k", "to_v", "to_out.0"] {
                add_f32(r, &format!("{prefix}.mid_block.attentions.0.{p}"), vec![c, c], c);
            }
            add_resnet_f32(r, &format!("{prefix}.mid_block.resnets.1"), c, c);
        };
        // Encoder F32 weights
        add_f32(&mut r, "encoder.conv_in", vec![32, 3, 3, 3], 32);
        add_resnet_f32(&mut r, "encoder.down_blocks.0.resnets.0", 32, 32);
        add_f32(&mut r, "encoder.down_blocks.0.downsamplers.0.conv", vec![32, 32, 3, 3], 32);
        add_resnet_f32(&mut r, "encoder.down_blocks.1.resnets.0", 32, 512);
        add_mid_f32(&mut r, "encoder", 512);
        add_f32(&mut r, "encoder.conv_norm_out", vec![512], 512);
        add_f32(&mut r, "encoder.conv_out", vec![8, 512, 3, 3], 8);
        add_f32(&mut r, "quant_conv", vec![8, 8, 1, 1], 8);
        // Decoder F32 weights
        add_f32(&mut r, "post_quant_conv", vec![4, 4, 1, 1], 4);
        add_f32(&mut r, "decoder.conv_in", vec![512, 4, 3, 3], 512);
        add_mid_f32(&mut r, "decoder", 512);
        add_resnet_f32(&mut r, "decoder.up_blocks.0.resnets.0", 512, 512);
        add_resnet_f32(&mut r, "decoder.up_blocks.0.resnets.1", 512, 512);
        add_f32(&mut r, "decoder.up_blocks.0.upsamplers.0.conv", vec![512, 512, 3, 3], 512);
        add_resnet_f32(&mut r, "decoder.up_blocks.1.resnets.0", 512, 32);
        add_resnet_f32(&mut r, "decoder.up_blocks.1.resnets.1", 32, 32);
        add_f32(&mut r, "decoder.conv_norm_out", vec![32], 32);
        add_f32(&mut r, "decoder.conv_out", vec![3, 32, 3, 3], 3);
        // BN forward + inverse F32 stats
        for p in ["bn", "bn.inv"] {
            for k in ["weight", "bias", "running_mean", "running_var"] {
                r.insert_shaped("model", format!("{p}.{k}"), vec![16], WeightEncoding::F32)
                    .unwrap();
            }
        }

        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 32,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        let rgb_f32 = TensorDesc::new(vec![1, 3, 8, 8], DType::F32, Layout::Nchw);
        let enc_g = Ops::record(&[("rgb", rgb_f32)], &r, |ops, xs| {
            flux2_vae_encode_tokens(ops, xs[0], &cfg)
        })
        .unwrap();
        assert_eq!(enc_g.value_desc(enc_g.outputs[0]).unwrap().dtype, DType::F32);

        let toks_f32 = TensorDesc::contiguous(vec![4, 16], DType::F32);
        let dec_g = Ops::record(&[("tokens", toks_f32)], &r, |ops, xs| {
            flux2_vae_decode_tokens(ops, xs[0], 2, 2, &cfg)
        })
        .unwrap();
        assert_eq!(dec_g.value_desc(dec_g.outputs[0]).unwrap().dtype, DType::F32);

        for g in [&enc_g, &dec_g] {
            // Must never cast down to BF16 inside F32 AutoencoderKLFlux2.
            assert!(
                !g.nodes.iter().any(|n| matches!(
                    n.op,
                    strassen::exec::OpKind::Cast { target: DType::Bf16 }
                )),
                "F32 AutoencoderKLFlux2 graph must not cast to BF16"
            );
            for target in [ExecTarget::Sm89, ExecTarget::Sm120] {
                let ladder = compile_plan_ladder_prepared(g, target, &budget, |_, _| Ok(1 << 20))
                    .expect("F32 AutoencoderKLFlux2 plans cleanly");
                let plan = ladder.plans().unwrap()[0];
                bind_cuda_plan(g, plan).expect("F32 AutoencoderKLFlux2 binds cleanly");
                let kernels: Vec<&str> = plan
                    .arena
                    .kernel_choices
                    .iter()
                    .map(|c| c.kernel_id.as_str())
                    .collect();
                assert!(kernels.contains(&"group_norm_f32"), "missing group_norm_f32 on {target}");
                assert!(kernels.contains(&"cuda_backend::conv2d_f32"), "missing conv2d_f32 on {target}");
                assert!(kernels.contains(&"cublaslt_matmul_f32"), "missing cublaslt_matmul_f32 on {target}");
                assert!(
                    kernels.contains(&"cuda_backend::single_head_sdpa_tiled_f32"),
                    "missing single_head_sdpa_tiled_f32 on {target}"
                );
            }
        }
    }
}
