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
    Approx, Attn, DType, MemoryPhase, Ops, Region, Request, Tensor, Tile, TilePlan, Window,
};
use strassen_media::tiling::tile_spans_1d;
use tensorfs::format::{Component, Dtype as CozyDtype};
use tensorfs::store::Checkpoint;

use strassen::diffusion::convert_bytes_to_f32;
use crate::vae::{in_fp16_or_bf16, vae_bf16_fallback_slot};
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
/// - For `AutoencoderKLFlux2` (`vae_cfg.variant == VaeVariant::Flux2`, including BN-stripped
///   variants such as Ideogram 4.6, `cr-709`): converts non-BN weights once to
///   `WeightEncoding::F16` (zero-copy for native F16 checkpoints; `+17.30 dB` PSNR over BF16 with
///   `>202×` headroom below `65,504`) AND registers a `BF16` slot for [`in_fp16_or_bf16`] under
///   [`vae_bf16_fallback_slot`], which costs nothing until it's read.
/// - For non-Flux2 `AutoencoderKL` checkpoints (e.g. SDXL): preserves native BF16/F16 weights
///   verbatim and converts F32 non-BN weights once to BF16 so CUDA `group_norm` binds cleanly.
/// - Mounts exact F32 forward (`bn.*`) and inverse (`bn.inv.*`) BatchNorm parameters on both the
///   primary and BF16 fallback slots when `cfg.has_batch_norm` and `bn.running_mean`/`bn.running_var`
///   are present.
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
    let vae_cfg = VaeConfig::from_config(comp).map_err(|e| AuthorError::InvalidOp {
        op: "mount_autoencoder_kl_slot".into(),
        detail: e.to_string(),
    })?;
    let cfg = AutoencoderKlConfig::try_from(&vae_cfg)?;
    store.mount(CheckpointMount::new(slot, Arc::clone(&checkpoint), &comp_name))?;

    let fallback_slot = (vae_cfg.variant == VaeVariant::Flux2).then(|| vae_bf16_fallback_slot(slot));
    if let Some(ref fb_slot) = fallback_slot {
        // Before the slot's own weights are converted, so that these come from the checkpoint's and are rounded once.
        store.mount_cast_slot(fb_slot, slot, WeightEncoding::Bf16, |k| {
            !k.starts_with("bn.")
        })?;
        store.convert_slot(slot, WeightEncoding::F16, |k| !k.starts_with("bn."))?;
    } else {
        // Non-Flux2 (e.g. SDXL): CUDA `group_norm` supports BF16/FP16 only, so F32 non-BN weights go to BF16 and native
        // BF16/F16 ones stay verbatim.
        let stored_f32: std::collections::BTreeSet<&str> = comp
            .tensors
            .iter()
            .filter(|t| t.dtype == CozyDtype::F32 && !t.key.starts_with("bn."))
            .map(|t| t.key.as_str())
            .collect();
        if !stored_f32.is_empty() {
            store.convert_slot(slot, WeightEncoding::Bf16, |k| stored_f32.contains(k))?;
        }
    }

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
            let mut target_slots = vec![slot];
            if let Some(ref fb_slot) = fallback_slot {
                target_slots.push(fb_slot.as_str());
            }
            for s in target_slots {
                store.insert_f32(s, "bn.weight", [packed], &ones)?;
                store.insert_f32(s, "bn.bias", [packed], &zeros)?;
                store.insert_f32(s, "bn.running_mean", [packed], &mean)?;
                store.insert_f32(s, "bn.running_var", [packed], &var)?;
                store.insert_f32(s, "bn.inv.weight", [packed], &stds)?;
                store.insert_f32(s, "bn.inv.bias", [packed], &mean)?;
                store.insert_f32(s, "bn.inv.running_mean", [packed], &zeros)?;
                store.insert_f32(s, "bn.inv.running_var", [packed], &ones)?;
            }
        }
    }
    Ok(cfg)
}

#[inline]
fn vae_slot_act_dtype<'g>(ops: &Ops<'g>, probe_keys: &[&str], fallback: DType) -> DType {
    for key in probe_keys {
        match ops.weight_encoding(key) {
            Ok(WeightEncoding::F16) => return DType::Fp16,
            Ok(WeightEncoding::Bf16) => return DType::Bf16,
            Ok(WeightEncoding::F32) => return DType::F32,
            _ => {}
        }
    }
    fallback
}

#[inline]
fn cast_if_needed<'g>(ops: &Ops<'g>, v: Value<'g>, target: DType) -> AuthorResult<Value<'g>> {
    if ops.dtype(v)? != target {
        ops.cast(v, target)
    } else {
        Ok(v)
    }
}

// ============================================================================
// Paper-Port `Ops<'g>` Encoder, Decoder & On-Device `AutoencoderKLFlux2`
// ============================================================================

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

    let act_dtype = vae_slot_act_dtype(
        ops,
        &["encoder.conv_in.weight", "quant_conv.weight"],
        ops.dtype(rgb)?,
    );
    let rgb = cast_if_needed(ops, rgb, act_dtype)?;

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

    let act_dtype = vae_slot_act_dtype(
        ops,
        &["post_quant_conv.weight", "decoder.conv_in.weight"],
        ops.dtype(latent)?,
    );
    let mut z = cast_if_needed(ops, latent, act_dtype)?;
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
/// unpatchify back to `[1, z_c, rows*p, cols*p]` NCHW in the mounted VAE slot's activation dtype.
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
    let target_dtype = vae_slot_act_dtype(
        ops,
        &["post_quant_conv.weight", "decoder.conv_in.weight"],
        ops.dtype(grid)?,
    );
    grid = cast_if_needed(ops, grid, target_dtype)?;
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

/// `f` over all of `x`, in parts of its rows where it doesn't fit whole. Both make the same picture. Tiles don't, as each one's
/// norms go by that tile alone, so they're for what doesn't fit so either.
async fn without_tiles<'r>(
    req: &mut Request<'r>,
    x: &Tensor<'r>,
    f: impl for<'g> FnOnce(&Ops<'g>, Value<'g>) -> AuthorResult<Value<'g>>,
) -> AuthorResult<Tensor<'r>> {
    let _ = req.memory_phase(MemoryPhase::MayGoInParts(true));
    let made = req.compute(x, f).await;
    let _ = req.memory_phase(MemoryPhase::MayGoInParts(false));
    made
}

async fn encode_autoencoder_kl_nchw_on_slot<'r>(
    req: &mut Request<'r>,
    rgb_dev: &Tensor<'r>,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Tensor<'r>> {
    let mut lacked = match without_tiles(req, rgb_dev, |ops, x| autoencoder_kl_encode_ops(&ops.slot(vae_slot)?, x, cfg)).await {
        Ok(latent_nchw) => return Ok(latent_nchw),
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
                op: "encode_autoencoder_kl_nchw_adaptive".into(),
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
        let plan = TilePlan::approximate("autoencoder_kl_encode", tiles);
        match req
            .tile_map(rgb_dev, &plan, |ops, x_tile| {
                autoencoder_kl_encode_ops(&ops.slot(vae_slot)?, x_tile, cfg)
            })
            .await
        {
            Ok(latent_nchw) => return Ok(latent_nchw),
            Err(err) if is_oom_or_infeasible(&err) => lacked = err,
            Err(err) => return Err(err),
        }
    }
    Err(lacked)
}

/// On-device raw NCHW `AutoencoderKL` encode (`[1, in_c, H, W]` ->
/// `[1, latent_c, H/scale, W/scale]` without Flux2 BN or patchification), whole, else in parts of
/// the rows, else in feathered tiles (`req.tile_map`), retrying automatically in `BF16` via [`vae_bf16_fallback_slot`] if an `FP16` encode ever
/// produces non-finite values.
pub async fn encode_autoencoder_kl_nchw_adaptive<'r>(
    req: &mut Request<'r>,
    rgb_nchw: HostTensor,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Tensor<'r>> {
    cfg.validate()?;
    let rgb_dev = req.import(rgb_nchw).await?;
    in_fp16_or_bf16(req, vae_slot, "encoder.conv_in.weight", "AutoencoderKL's encoder", async |req, slot| {
        let latent = encode_autoencoder_kl_nchw_on_slot(req, &rgb_dev, slot, cfg).await?;
        let finite = req.readback(&latent).await?.is_finite();
        Ok((latent, finite))
    })
    .await
}

async fn decode_autoencoder_kl_nchw_tiled<'r>(
    req: &mut Request<'r>,
    latent_nchw: &Tensor<'r>,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
    mut lacked: AuthorError,
) -> AuthorResult<Tensor<'r>> {
    let shape = latent_nchw.shape();
    if shape.len() != 4 || shape[2] == 0 || shape[3] == 0 {
        return Err(AuthorError::InvalidShape {
            op: "decode_autoencoder_kl_nchw_tiled".into(),
            detail: format!("expected non-empty 4D NCHW latent, got {shape:?}"),
        });
    }
    let (h_lat, w_lat) = (shape[2], shape[3]);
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
        let y_spans = tile_spans_1d(
            h_lat,
            tile_lat.min(h_lat),
            ov_lat.min(tile_lat.saturating_sub(1)),
        );
        let x_spans = tile_spans_1d(
            w_lat,
            tile_lat.min(w_lat),
            ov_lat.min(tile_lat.saturating_sub(1)),
        );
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
        let plan = TilePlan::approximate("autoencoder_kl_decode", tiles);
        match req
            .tile_map(latent_nchw, &plan, |ops, z_tile| {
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

async fn decode_autoencoder_kl_nchw_on_slot<'r>(
    req: &mut Request<'r>,
    latent_nchw: &Tensor<'r>,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<HostTensor> {
    let rgb_dev = match without_tiles(req, latent_nchw, |ops, z| autoencoder_kl_decode_ops(&ops.slot(vae_slot)?, z, cfg)).await {
        Ok(rgb_dev) => rgb_dev,
        Err(err) if is_oom_or_infeasible(&err) => {
            decode_autoencoder_kl_nchw_tiled(req, latent_nchw, vae_slot, cfg, err).await?
        }
        Err(err) => return Err(err),
    };
    let host = req.readback(&rgb_dev).await?;
    drop(rgb_dev);
    Ok(host)
}

/// On-device raw NCHW `AutoencoderKL` decode (`[1, latent_c, h_lat, w_lat]` ->
/// `[1, out_c, H, W]` [`HostTensor`] without Flux2 BN or unpatchification), whole, else in parts of
/// the rows, else in feathered tiles (`req.tile_map`), automatically retrying in `BF16` via [`vae_bf16_fallback_slot`] if an `FP16` decode ever
/// produces non-finite values.
pub async fn decode_autoencoder_kl_nchw_adaptive<'r>(
    req: &mut Request<'r>,
    latent_nchw: &Tensor<'r>,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<HostTensor> {
    cfg.validate()?;
    let shape = latent_nchw.shape();
    if shape.len() != 4 || shape[2] == 0 || shape[3] == 0 {
        return Err(AuthorError::InvalidShape {
            op: "decode_autoencoder_kl_nchw_adaptive".into(),
            detail: format!("expected non-empty 4D NCHW latent, got {shape:?}"),
        });
    }
    in_fp16_or_bf16(req, vae_slot, "decoder.conv_in.weight", "AutoencoderKL's decoder", async |req, slot| {
        let host = decode_autoencoder_kl_nchw_on_slot(req, latent_nchw, slot, cfg).await?;
        let finite = host.is_finite();
        Ok((host, finite))
    })
    .await
}

/// On-device `AutoencoderKLFlux2` encode inside a [`Request<'r>`], whole, else in parts of the
/// rows, else in feathered tiles (`req.tile_map`),
/// retrying in `BF16` on non-finite FP16 activations, and returning `DType::Bf16` DiT tokens.
pub async fn encode_flux2_rgb_adaptive<'r>(
    req: &mut Request<'r>,
    rgb_nchw: HostTensor,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<Tensor<'r>> {
    let latent_nchw = encode_autoencoder_kl_nchw_adaptive(req, rgb_nchw, vae_slot, cfg).await?;
    req.compute(&latent_nchw, |ops, z| {
        let toks = flux2_latent_nchw_to_tokens(&ops.slot(vae_slot)?, z, cfg)?;
        cast_if_needed(ops, toks, DType::Bf16)
    })
    .await
}

async fn decode_flux2_tokens_on_slot<'r>(
    req: &mut Request<'r>,
    tokens: &Tensor<'r>,
    rows: usize,
    cols: usize,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<HostTensor> {
    let rgb_dev = match without_tiles(req, tokens, |ops, z| flux2_vae_decode_tokens(&ops.slot(vae_slot)?, z, rows, cols, cfg)).await {
        Ok(rgb_dev) => rgb_dev,
        Err(err) if is_oom_or_infeasible(&err) => {
            let unpatched_dev = req
                .compute(tokens, |ops, z| {
                    flux2_tokens_to_latent_nchw(&ops.slot(vae_slot)?, z, rows, cols, cfg)
                })
                .await?;
            decode_autoencoder_kl_nchw_tiled(req, &unpatched_dev, vae_slot, cfg, err).await?
        }
        Err(err) => return Err(err),
    };
    let host = req.readback(&rgb_dev).await?;
    drop(rgb_dev);
    Ok(host)
}

/// On-device `AutoencoderKLFlux2` decode inside a [`Request<'r>`] returning a finite
/// [`HostTensor`], whole, else in parts of the rows, else in feathered tiles (`req.tile_map`),
/// automatically retrying in `BF16` via
/// [`vae_bf16_fallback_slot`] if an `FP16` decode ever produces non-finite pixels.
pub async fn decode_flux2_tokens_adaptive<'r>(
    req: &mut Request<'r>,
    tokens: &Tensor<'r>,
    rows: usize,
    cols: usize,
    vae_slot: &str,
    cfg: &AutoencoderKlConfig,
) -> AuthorResult<HostTensor> {
    cfg.validate()?;
    in_fp16_or_bf16(req, vae_slot, "decoder.conv_in.weight", "AutoencoderKLFlux2's decoder", async |req, slot| {
        let host = decode_flux2_tokens_on_slot(req, tokens, rows, cols, slot, cfg).await?;
        let finite = host.is_finite();
        Ok((host, finite))
    })
    .await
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
    // First, so that the norm behind it can take the place of `x`.
    let skip = if in_c != out_c {
        ops.conv2d("conv_shortcut", x, out_c, [1, 1], [1, 1], [0, 0])?
    } else {
        x
    };
    let h = ops.silu(ops.group_norm("norm1", x, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let h = ops.conv2d("conv1", h, out_c, [3, 3], [1, 1], [1, 1])?;
    let h = ops.silu(ops.group_norm("norm2", h, cfg.norm_num_groups, cfg.norm_eps)?)?;
    let h = ops.conv2d("conv2", h, out_c, [3, 3], [1, 1], [1, 1])?;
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
    let sh_prec = PrecisionReq::exact_dense().with_accumulation(
        AccumulationMask::F32
            .union(AccumulationMask::BF16)
            .union(AccumulationMask::F16),
    );
    let attn = ops.with_precision(sh_prec).attention(
        q,
        &[(k, v)],
        &Attn {
            approx: Approx::MayApproximate {
                protect_layers: false,
                protect_steps: false,
            },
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
    use strassen::diffusion::convert_bytes_to_bf16;
    use crate::vae::tests::block_on_ready;
    use strassen::SmArch;
    use strassen::author::facade::{SessionRequestHost, with_request};
    use strassen::author::{
        AuthorSession, MemoryWeightResolver, OperationId, ProbeWeightResolver, RequestSpec,
        derive_manifest_from_graph,
    };
    use strassen::engine::Engine;
    use strassen::exec::{
        ExecTarget, HardwareBudget, TensorDesc, bind_cuda_plan, compile_plan_ladder_prepared,
    };
    use strassen::{DType, Layout};
    use tensorfs::format::{Body, Location, Tensor as CozyTensor};

    fn add_wb(
        r: &mut MemoryWeightResolver,
        enc: WeightEncoding,
        key: &str,
        w_shape: Vec<usize>,
        b_dim: usize,
    ) {
        r.insert_shaped("model", format!("{key}.weight"), w_shape, enc)
            .unwrap();
        r.insert_shaped("model", format!("{key}.bias"), vec![b_dim], enc)
            .unwrap();
    }

    fn add_resnet(
        r: &mut MemoryWeightResolver,
        enc: WeightEncoding,
        pfx: &str,
        ic: usize,
        oc: usize,
    ) {
        add_wb(r, enc, &format!("{pfx}.norm1"), vec![ic], ic);
        add_wb(r, enc, &format!("{pfx}.conv1"), vec![oc, ic, 3, 3], oc);
        add_wb(r, enc, &format!("{pfx}.norm2"), vec![oc], oc);
        add_wb(r, enc, &format!("{pfx}.conv2"), vec![oc, oc, 3, 3], oc);
        if ic != oc {
            add_wb(r, enc, &format!("{pfx}.conv_shortcut"), vec![oc, ic, 1, 1], oc);
        }
    }

    fn add_mid(r: &mut MemoryWeightResolver, enc: WeightEncoding, pfx: &str, c: usize) {
        add_resnet(r, enc, &format!("{pfx}.resnets.0"), c, c);
        add_wb(r, enc, &format!("{pfx}.attentions.0.group_norm"), vec![c], c);
        for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
            add_wb(r, enc, &format!("{pfx}.attentions.0.{leaf}"), vec![c, c], c);
        }
        add_resnet(r, enc, &format!("{pfx}.resnets.1"), c, c);
    }

    fn populate_tiny_vae(cfg: &AutoencoderKlConfig, enc: WeightEncoding) -> MemoryWeightResolver {
        let mut r = MemoryWeightResolver::new();
        let (ec, dc) = (
            &cfg.block_out_channels,
            cfg.effective_decoder_block_out_channels(),
        );
        let two_z = cfg.latent_channels * 2;
        add_wb(
            &mut r,
            enc,
            "encoder.conv_in",
            vec![ec[0], cfg.in_channels, 3, 3],
            ec[0],
        );
        let mut prev = ec[0];
        for (i, &oc) in ec.iter().enumerate() {
            for j in 0..cfg.layers_per_block {
                add_resnet(
                    &mut r,
                    enc,
                    &format!("encoder.down_blocks.{i}.resnets.{j}"),
                    if j == 0 { prev } else { oc },
                    oc,
                );
            }
            if i + 1 < ec.len() {
                add_wb(
                    &mut r,
                    enc,
                    &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                    vec![oc, oc, 3, 3],
                    oc,
                );
            }
            prev = oc;
        }
        let last_e = *ec.last().unwrap();
        add_mid(&mut r, enc, "encoder.mid_block", last_e);
        add_wb(&mut r, enc, "encoder.conv_norm_out", vec![last_e], last_e);
        add_wb(
            &mut r,
            enc,
            "encoder.conv_out",
            vec![two_z, last_e, 3, 3],
            two_z,
        );
        if cfg.has_quant_conv {
            add_wb(&mut r, enc, "quant_conv", vec![two_z, two_z, 1, 1], two_z);
        }
        if cfg.has_post_quant_conv {
            let z = cfg.latent_channels;
            add_wb(&mut r, enc, "post_quant_conv", vec![z, z, 1, 1], z);
        }
        let rev_d: Vec<usize> = dc.iter().copied().rev().collect();
        add_wb(
            &mut r,
            enc,
            "decoder.conv_in",
            vec![rev_d[0], cfg.latent_channels, 3, 3],
            rev_d[0],
        );
        add_mid(&mut r, enc, "decoder.mid_block", rev_d[0]);
        prev = rev_d[0];
        for (i, &oc) in rev_d.iter().enumerate() {
            for j in 0..(cfg.layers_per_block + 1) {
                add_resnet(
                    &mut r,
                    enc,
                    &format!("decoder.up_blocks.{i}.resnets.{j}"),
                    if j == 0 { prev } else { oc },
                    oc,
                );
            }
            if i + 1 < rev_d.len() {
                add_wb(
                    &mut r,
                    enc,
                    &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                    vec![oc, oc, 3, 3],
                    oc,
                );
            }
            prev = oc;
        }
        let bot_d = *rev_d.last().unwrap();
        add_wb(&mut r, enc, "decoder.conv_norm_out", vec![bot_d], bot_d);
        add_wb(
            &mut r,
            enc,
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

    /// By the planner, in values of the picture's size and 128 channels. The decoder needs the most where it goes from 256 to 128
    /// channels: the block's input or its norm (2), the side path (1) and what the block makes (1). cuDNN takes a convolution's
    /// input and result again, 3 for the whole. On an RTX 4090 the whole took 8,148 MiB for a value of 1,014.
    #[test]
    fn the_decoder_holds_little_more_than_four_values_in_parts() {
        use strassen::exec::graph::{OpGraph, OpKind, OpNode};
        use strassen::exec::parts::in_parts;
        use strassen::exec::planner::{PlanSearchPolicy, compile_plan_ladder_prepared_with_policy};
        let cfg = AutoencoderKlConfig::flux2();
        let r = populate_tiny_vae(&cfg, WeightEncoding::F16);
        let budget = HardwareBudget { usable_vram_bytes: 200 << 30, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 1.0 };
        let (h, w) = (1664, 2496);
        let needs = |graph: &OpGraph, over_operands: bool| {
            let policy = PlanSearchPolicy { tight: over_operands, over_operands, ..PlanSearchPolicy::default() };
            let room = |node: &OpNode, _: &_| {
                let bytes = |v| graph.value_desc(v).unwrap().byte_len().unwrap();
                Ok(if matches!(node.op, OpKind::Conv2d { .. }) { bytes(node.inputs[0]) + bytes(node.outputs[0]) } else { 1 << 20 })
            };
            let ladder = compile_plan_ladder_prepared_with_policy(graph, ExecTarget::Sm89, &budget, policy, room).unwrap();
            bind_cuda_plan(graph, ladder.primary().unwrap()).unwrap();
            ladder.primary().unwrap().arena.total_arena_bytes as f64 / (2 * 128 * h * w) as f64
        };
        for (decode, shape, whole, parts) in [(true, vec![1, 32, h / 8, w / 8], 8.1, 4.4), (false, vec![1, 3, h, w], 6.1, 3.3)] {
            let graph = Ops::record_multi(&[("x", TensorDesc::contiguous(shape, DType::Fp16))], &r, |ops, xs| {
                Ok(vec![if decode { autoencoder_kl_decode_ops(ops, xs[0], &cfg)? } else { autoencoder_kl_encode_ops(ops, xs[0], &cfg)? }])
            })
            .unwrap();
            let (all, cut) = (needs(&graph, false), [4, 8, 16].map(|parts| needs(&in_parts(&graph, parts).unwrap(), true)));
            eprintln!("NEEDS decode={decode}: {all:.2} values whole, {cut:.2?} in 4, 8 and 16 parts");
            assert!(all <= whole && cut[2] <= parts, "decode={decode}: {all} whole, {cut:?} in parts");
        }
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
        let budget = HardwareBudget {
            usable_vram_bytes: 1 << 30,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 1.0,
        };
        for (enc, act_dt, expect_conv_kernel) in [
            (WeightEncoding::F16, DType::Fp16, "cudnn_conv2d_f16_ex"),
            (WeightEncoding::Bf16, DType::Bf16, "cudnn_conv2d_bf16_ex"),
        ] {
            let resolver = populate_tiny_vae(&cfg, enc);
            let check_sm120 = |graph: &strassen::OpGraph, expect_shape: &[usize]| {
                assert_eq!(
                    graph.value_desc(graph.outputs[0]).unwrap().shape,
                    expect_shape
                );
                let ladder = compile_plan_ladder_prepared(graph, ExecTarget::Sm120, &budget, |_, _| {
                    Ok(1 << 20)
                })
                .expect("AutoencoderKL plans on sm_120");
                let primary = ladder.primary().unwrap();
                assert!(
                    primary
                        .arena
                        .kernel_choices
                        .iter()
                        .any(|c| c.kernel_id == expect_conv_kernel),
                    "expected {expect_conv_kernel} in planned kernels for {act_dt}"
                );
                for plan in ladder.plans().unwrap() {
                    bind_cuda_plan(graph, plan).expect("every AutoencoderKL op binds on sm_120");
                }
            };

            let rgb = TensorDesc::new(vec![1, 3, 8, 8], act_dt, Layout::Nchw);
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

        // Flux2's own slot has all non-BN dense weights in F16 (`cr-709`).
        assert_eq!(
            store.resolve("vae", "decoder.conv_out.weight").unwrap().encoding,
            WeightEncoding::F16
        );
        assert_eq!(
            store.resolve("vae", "encoder.conv_in.weight").unwrap().encoding,
            WeightEncoding::F16
        );
        assert_eq!(
            store.read_f32("vae", "decoder.conv_out.weight").unwrap(),
            vec![1.0_f32, -2.5, 3.25, 0.5]
        );
        assert_eq!(
            store.read_f32("vae", "decoder.conv_out.bias").unwrap(),
            vec![0.25_f32, 4.0]
        );
        // Lazy BF16 fallback slot converts F32 directly to BF16 and preserves BF16 verbatim.
        let fb = vae_bf16_fallback_slot("vae");
        assert_eq!(
            store.resolve(&fb, "decoder.conv_out.weight").unwrap().encoding,
            WeightEncoding::Bf16
        );
        assert_eq!(
            store.load_weight_bytes(&fb, "decoder.conv_out.weight").unwrap(),
            convert_bytes_to_bf16("F32", &f32_a).unwrap()
        );
        assert_eq!(
            store.load_weight_bytes(&fb, "encoder.conv_in.weight").unwrap(),
            bf16_keep
        );
        // BN forward and inverse F32 overrides populated in BOTH primary and fallback slots.
        for s in ["vae", fb.as_str()] {
            assert_eq!(
                store.resolve(s, "bn.inv.weight").unwrap().encoding,
                WeightEncoding::F32
            );
            let inv_w = store.load_weight_bytes(s, "bn.inv.weight").unwrap();
            let inv_w0 = f32::from_le_bytes(inv_w[..4].try_into().unwrap());
            assert!(
                (inv_w0 - 2.0_f32).abs() < 1e-4,
                "slot {s}: expected sqrt(3.9999+1e-4)=2.0, got {inv_w0}"
            );
        }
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

        // 4-channel Flux2 encode + decode graphs record & bind cleanly on sm_120 in FP16.
        let cfg = AutoencoderKlConfig {
            in_channels: 4, latent_channels: 4, out_channels: 4,
            block_out_channels: vec![8, 16], decoder_block_out_channels: None,
            layers_per_block: 1, norm_num_groups: 4, ..AutoencoderKlConfig::flux2()
        };
        let resolver = populate_tiny_vae(&cfg, WeightEncoding::F16);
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
        let rgba = TensorDesc::new(vec![1, 4, 8, 8], DType::Fp16, Layout::Nchw);
        let enc_g = Ops::record(&[("rgba", rgba)], &resolver, |ops, xs| flux2_vae_encode_tokens(ops, xs[0], &cfg)).unwrap();
        check_sm120(&enc_g, &[4, 16]);
        let toks = TensorDesc::contiguous(vec![4, 16], DType::F32);
        let dec_g = Ops::record(&[("tokens", toks)], &resolver, |ops, xs| flux2_vae_decode_tokens(ops, xs[0], 2, 2, &cfg)).unwrap();
        check_sm120(&dec_g, &[1, 4, 8, 8]);
    }

    /// Parts make the picture the whole makes, tiles another one (cr-705), so they come last. There's no room for any of it here.
    #[test]
    fn what_doesnt_fit_whole_is_tried_in_parts_before_tiles() {
        let cfg = AutoencoderKlConfig {
            latent_channels: 2,
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            has_batch_norm: false,
            patch_size: 1,
            ..AutoencoderKlConfig::flux2()
        };
        let store = Arc::new(CheckpointWeightStore::new());
        let nchw = |shape: [usize; 4]| TensorDesc::new(shape.to_vec(), DType::F32, Layout::Nchw);
        for graph in [
            Ops::record(&[("x", nchw([1, 3, 128, 128]))], &ProbeWeightResolver, |ops, xs| autoencoder_kl_encode_ops(ops, xs[0], &cfg)).unwrap(),
            Ops::record(&[("z", nchw([1, 2, 64, 64]))], &ProbeWeightResolver, |ops, xs| autoencoder_kl_decode_ops(ops, xs[0], &cfg)).unwrap(),
        ] {
            for w in derive_manifest_from_graph(&graph, |_| false).unwrap().weights {
                store.insert_f32("vae", &w.key, w.shape.to_vec(), &vec![0.0; w.shape.iter().product()]).unwrap();
            }
        }
        for decode in [false, true] {
            let log = tempfile::NamedTempFile::new().unwrap();
            let to_log = tracing_subscriber::fmt().with_writer(std::sync::Mutex::new(log.reopen().unwrap())).with_ansi(false).finish();
            let made = tracing::subscriber::with_default(to_log, || {
                let budget = HardwareBudget { usable_vram_bytes: 1 << 20, vram_cap_bytes: None, pcie_h2d_gbps: 25.0, steps: 1, block_compute_ms_hint: 0.1 };
                let mut session = AuthorSession::new(Engine::cpu(SmArch::Sm120), RequestSpec::new(1, OperationId::new("test", "no room"), budget));
                session.rebind_weights(Arc::clone(&store));
                let mut host = SessionRequestHost::new(&mut session);
                with_request(&mut host, |req| {
                    let shape = if decode { [1, 2, 64, 64] } else { [1, 3, 128, 128] };
                    let x = HostTensor::from_f32(&vec![0.0; shape.iter().product()], shape)?.with_layout(Layout::Nchw);
                    if decode {
                        let z = block_on_ready(req.import(x))?;
                        block_on_ready(decode_autoencoder_kl_nchw_adaptive(req, &z, "vae", &cfg)).map(drop)
                    } else {
                        block_on_ready(encode_autoencoder_kl_nchw_adaptive(req, x, "vae", &cfg)).map(drop)
                    }
                })
            });
            assert!(made.is_err_and(|err| is_oom_or_infeasible(&err)));
            let said = std::fs::read_to_string(log.path()).unwrap();
            let first = |what: &str| said.find(what).unwrap_or_else(|| panic!("no {what:?} in\n{said}"));
            assert!(first("parts of the picture's rows") < first("tile"), "{said}");
        }
    }

    #[test]
    fn flux2_decode_and_encode_fall_back_to_bf16_on_fp16_overflow() {
        let cfg = AutoencoderKlConfig {
            in_channels: 3,
            latent_channels: 2,
            out_channels: 3,
            block_out_channels: vec![4],
            decoder_block_out_channels: None,
            layers_per_block: 1,
            norm_num_groups: 2,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            apply_scaling: true,
            has_batch_norm: false,
            batch_norm_eps: 1e-4,
            patch_size: 1,
        };
        let enc_probe = Ops::record(
            &[("x", TensorDesc::new(vec![1, 3, 2, 2], DType::F32, Layout::Nchw))],
            &ProbeWeightResolver,
            |ops, xs| autoencoder_kl_encode_ops(ops, xs[0], &cfg),
        )
        .unwrap();
        let dec_probe = Ops::record(
            &[("z", TensorDesc::new(vec![1, 2, 2, 2], DType::F32, Layout::Nchw))],
            &ProbeWeightResolver,
            |ops, xs| autoencoder_kl_decode_ops(ops, xs[0], &cfg),
        )
        .unwrap();

        let store = CheckpointWeightStore::new();
        for g in [&enc_probe, &dec_probe] {
            for w in derive_manifest_from_graph(g, |_| false).unwrap().weights {
                let shape = w.shape.to_vec();
                let n: usize = shape.iter().product();
                // Large conv_in gain causes 100.0 * 1000.0 = 100_000.0 (> FP16 max 65,504 -> +Inf),
                // turning GroupNorm into NaN in FP16 while BF16 stays finite!
                let val = if w.key == "encoder.conv_in.weight" || w.key == "decoder.conv_in.weight" {
                    1000.0_f32
                } else if w.key == "post_quant_conv.weight" || w.key == "quant_conv.weight" {
                    1.0_f32
                } else if w.key.contains("norm") && w.key.ends_with(".weight") {
                    1.0_f32
                } else if w.key.ends_with(".bias") {
                    0.0_f32
                } else {
                    0.05_f32
                };
                store.insert_f32("vae", &w.key, shape, &vec![val; n]).unwrap();
            }
        }
        store
            .mount_cast_slot("vae_bf16", "vae", WeightEncoding::Bf16, |_| true)
            .unwrap();
        store
            .mount_cast_slot("vae", "vae", WeightEncoding::F16, |_| true)
            .unwrap();

        let budget = HardwareBudget {
            usable_vram_bytes: 256 << 20,
            vram_cap_bytes: None,
            pcie_h2d_gbps: 25.0,
            steps: 1,
            block_compute_ms_hint: 0.1,
        };
        let mut session = AuthorSession::new(
            Engine::cpu(SmArch::Sm120),
            RequestSpec::new(1, OperationId::new("test", "flux2_fb"), budget),
        );
        session.rebind_weights(Arc::new(store));
        let mut host = SessionRequestHost::new(&mut session);

        let (fp16_dec_raw_finite, dec_host, enc_host) = with_request(&mut host, |req| {
            let z_dev = block_on_ready(
                req.import(
                    HostTensor::from_f32(&[100.0_f32; 8], [1, 2, 2, 2])?.with_layout(Layout::Nchw),
                ),
            )?;
            // 1. Confirm raw FP16 decode genuinely overflows to non-finite.
            let raw_fp16 = block_on_ready(req.compute(&z_dev, |ops, z| {
                autoencoder_kl_decode_ops(&ops.slot("vae")?, z, &cfg)
            }))?;
            let raw_finite = block_on_ready(req.readback(&raw_fp16))?.is_finite();

            // 2. Adaptive decode automatically retries on `vae_bf16` and returns finite BF16 output.
            let dec_out = block_on_ready(decode_autoencoder_kl_nchw_adaptive(
                req, &z_dev, "vae", &cfg,
            ))?;

            // 3. Adaptive encode also detects FP16 overflow and retries on `vae_bf16`.
            let rgb_ht =
                HostTensor::from_f32(&[100.0_f32; 12], [1, 3, 2, 2])?.with_layout(Layout::Nchw);
            let enc_dev = block_on_ready(encode_autoencoder_kl_nchw_adaptive(
                req, rgb_ht, "vae", &cfg,
            ))?;
            let enc_out = block_on_ready(req.readback(&enc_dev))?;

            // 4. A convolution that cuDNN doesn't take in FP16 goes the same way; one that BF16 doesn't take either is said.
            let declined = || PlanError::KernelDeclined { kernel_id: "cudnn_conv2d_f16_ex".into(), node_name: "conv_in".into() };
            let probe = "decoder.conv_in.weight";
            let on = block_on_ready(in_fp16_or_bf16(req, "vae", probe, "a decoder", async |_, slot| match slot {
                "vae" => Err(AuthorError::Exec(declined().into())),
                slot => Ok((slot.to_owned(), true)),
            }))?;
            assert_eq!(on, "vae_bf16");
            let err = block_on_ready(in_fp16_or_bf16(req, "vae", probe, "a decoder", async |_, _| {
                Err::<((), bool), _>(AuthorError::Plan(declined()))
            }))
            .unwrap_err();
            assert!(err.is_declined(), "{err}");
            Ok::<_, AuthorError>((raw_finite, dec_out, enc_out))
        })
        .unwrap();

        assert!(
            !fp16_dec_raw_finite,
            "synthetic overflow test must genuinely overflow FP16 before fallback"
        );
        assert_eq!(dec_host.dtype(), DType::Bf16);
        assert!(dec_host.is_finite(), "BF16 fallback decode must be finite");
        assert_eq!(enc_host.dtype(), DType::Bf16);
        assert!(enc_host.is_finite(), "BF16 fallback encode must be finite");
    }
}
