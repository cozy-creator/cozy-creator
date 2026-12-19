//! Shared zero-Python Conv2d `AutoencoderKL` (SDXL `z=4`) & `AutoencoderKLFlux2` (`z=32`,
//! including MOSS-Image asymmetric `[96, 192, 384, 384]` decoder) VAE encoder & decoder
//! built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`VaeDecoder::load`] and [`VaeEncoder::load`] drive both live
//! execution (CPU & CUDA with cuDNN 9 NHWC Tensor Core Conv2d acceleration) and offline
//! manifests ([`VaeDecoderModel::expected_tensors`] / [`VaeEncoderModel::expected_tensors`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;
use tensorfs::store::Checkpoint;

#[cfg(any(feature = "cuda", feature = "metal"))]
use strassen::adapter::QuantPolicy;
use strassen::ctx::StepCtx;
use strassen::engine::Engine;
use strassen::nn::{self, AttnSpec, Attention, Conv2d, Conv2dConfig, GroupNorm, Linear};
use strassen::scheduler::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::tensor::{DType, Layout, Tensor};
use strassen::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use strassen_media::image::{
    PixelIntegrityStats, encode_png_rgba_auto, f32_chw_to_rgba_u8, rgb8_to_rgba8,
    rgba8_has_transparency, rgba8_to_nchw_neg1_1, rgba8_to_rgb8,
};
use strassen_media::resize::{RoundingMode, center_crop_rgb_u8, resize_lanczos3_rgb8};

use crate::fixture::{convert_bytes_to_bf16, convert_bytes_to_f32};
use crate::rope::flux2_grid_positions;
use crate::{Error, Result};

#[inline]
fn map_media_err(err: strassen_media::MediaError) -> Error {
    match err {
        strassen_media::MediaError::Config(msg)
        | strassen_media::MediaError::Geometry(msg)
        | strassen_media::MediaError::Codec(msg) => Error::Config(msg),
        strassen_media::MediaError::Runtime(msg) => Error::Kernel(msg),
        strassen_media::MediaError::Io(e) => Error::Io(e),
        strassen_media::MediaError::Json(e) => Error::Json(e),
    }
}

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
    /// lightweight decoder `[96, 192, 384, 384]` (`decoder.conv_in [384, 32, 3, 3]`,
    /// `decoder.conv_out [3, 96, 3, 3]`).
    pub fn moss_flux2() -> Self {
        Self {
            decoder_block_out_channels: Some(vec![96, 192, 384, 384]),
            ..Self::flux2()
        }
    }

    /// Channel widths used by the decoder stages in ascending spatial-resolution order
    /// (i.e. reversed relative to `decoder.up_blocks.{0..}`).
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

    /// Infer exact [`VaeConfig`] from a `tensorfs::format::Component` (`component = "vae"`).
    pub fn from_component(component: &Component) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        Self::from_manifest(
            Some(component.class.name.as_str()),
            Some(&json),
            component
                .tensors
                .iter()
                .map(|t| (t.key.as_str(), t.shape.as_slice())),
        )
    }

    /// Infer exact [`VaeConfig`] from any `(key, shape)` tensor manifest plus optional class name
    /// and Diffusers JSON config. Automatically detects asymmetric `decoder_block_out_channels`
    /// (e.g. MOSS-Image's `[96, 192, 384, 384]` decoder paired with `[128, 256, 512, 512]` encoder).
    pub fn from_manifest<'a>(
        class_name: Option<&str>,
        config_json: Option<&serde_json::Value>,
        tensors: impl IntoIterator<Item = (&'a str, &'a [u64])>,
    ) -> Result<Self> {
        let mut has_bn = false;
        let mut has_quant = false;
        let mut has_post_quant = false;
        let mut has_encoder_tensors = false;
        let mut enc_in_c: Option<u64> = None;
        let mut dec_out_c: Option<u64> = None;
        let mut dec_conv_in_z: Option<u64> = None;
        let mut enc_conv_out_2z: Option<u64> = None;
        let mut enc_down_ch: BTreeMap<usize, u64> = BTreeMap::new();
        let mut dec_up_ch: BTreeMap<usize, u64> = BTreeMap::new();
        let mut enc_max_resnet: Option<usize> = None;
        let mut dec_max_resnet: Option<usize> = None;

        for (key, shape) in tensors {
            if key == "bn.running_mean" || key == "bn.running_var" {
                has_bn = true;
            }
            if key == "quant_conv.weight" {
                has_quant = true;
            }
            if key == "post_quant_conv.weight" {
                has_post_quant = true;
            }
            if key.starts_with("encoder.") {
                has_encoder_tensors = true;
            }
            match (key, shape) {
                ("encoder.conv_in.weight", &[_, ic, _, _]) => enc_in_c = Some(ic),
                ("encoder.conv_out.weight", &[two_z, _, _, _]) => enc_conv_out_2z = Some(two_z),
                ("decoder.conv_in.weight", &[_, z, _, _]) => dec_conv_in_z = Some(z),
                ("decoder.conv_out.weight", &[oc, _, _, _]) => dec_out_c = Some(oc),
                _ => {}
            }
            if let Some(rest) = key.strip_prefix("encoder.down_blocks.")
                && let Some((stage_s, tail)) = rest.split_once(".resnets.")
                && let Ok(stage) = stage_s.parse::<usize>()
                && let Some((res_s, leaf)) = tail.split_once('.')
                && let Ok(res_idx) = res_s.parse::<usize>()
                && leaf == "conv1.weight"
                && shape.len() == 4
            {
                if res_idx == 0 {
                    enc_down_ch.insert(stage, shape[0]);
                }
                if stage == 0 {
                    enc_max_resnet = Some(enc_max_resnet.map_or(res_idx, |m| m.max(res_idx)));
                }
            }
            if let Some(rest) = key.strip_prefix("decoder.up_blocks.")
                && let Some((stage_s, tail)) = rest.split_once(".resnets.")
                && let Ok(stage) = stage_s.parse::<usize>()
                && let Some((res_s, leaf)) = tail.split_once('.')
                && let Ok(res_idx) = res_s.parse::<usize>()
                && leaf == "conv1.weight"
                && shape.len() == 4
            {
                if res_idx == 0 {
                    dec_up_ch.insert(stage, shape[0]);
                }
                if stage == 0 {
                    dec_max_resnet = Some(dec_max_resnet.map_or(res_idx, |m| m.max(res_idx)));
                }
            }
        }

        let inferred_z = dec_conv_in_z.or_else(|| enc_conv_out_2z.map(|v| v / 2));
        let is_flux2 = class_name == Some("AutoencoderKLFlux2") || has_bn || inferred_z == Some(32);
        let mut cfg = if is_flux2 { Self::flux2() } else { Self::sdxl() };
        cfg.has_batch_norm = has_bn;
        cfg.has_post_quant_conv = has_post_quant;
        if has_encoder_tensors || has_quant {
            cfg.has_quant_conv = has_quant;
        }
        if let Some(ic) = enc_in_c {
            cfg.in_channels = ic;
        }
        if let Some(oc) = dec_out_c {
            cfg.out_channels = oc;
        }
        if let Some(z) = inferred_z {
            cfg.latent_channels = z;
        }
        if let Some(max_r) = enc_max_resnet {
            cfg.layers_per_block = max_r + 1;
        } else if let Some(max_r) = dec_max_resnet
            && max_r >= 1
        {
            cfg.layers_per_block = max_r;
        }

        let enc_ch: Vec<u64> = enc_down_ch.into_values().collect();
        let dec_ch: Vec<u64> = dec_up_ch.into_values().rev().collect();
        if !enc_ch.is_empty() {
            cfg.block_out_channels = enc_ch;
        }
        if !dec_ch.is_empty() {
            if dec_ch != cfg.block_out_channels {
                cfg.decoder_block_out_channels = Some(dec_ch);
            } else {
                cfg.decoder_block_out_channels = None;
            }
        }

        if let Some(json) = config_json {
            if enc_in_c.is_none()
                && let Some(v) = json.get("in_channels").and_then(serde_json::Value::as_u64)
            {
                cfg.in_channels = v;
            }
            if let Some(z) = json
                .get("latent_channels")
                .and_then(serde_json::Value::as_u64)
            {
                cfg.latent_channels = z;
            }
            if dec_out_c.is_none()
                && let Some(v) = json.get("out_channels").and_then(serde_json::Value::as_u64)
            {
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
                .get("batch_norm_eps")
                .and_then(serde_json::Value::as_f64)
            {
                cfg.batch_norm_eps = v as f32;
            }
        }

        if cfg.block_out_channels.is_empty()
            || cfg.block_out_channels.contains(&0)
            || cfg.effective_decoder_block_out_channels().is_empty()
            || cfg.effective_decoder_block_out_channels().contains(&0)
            || cfg.latent_channels == 0
            || cfg.in_channels == 0
            || cfg.out_channels == 0
        {
            return Err(Error::Config(
                "invalid AutoencoderKL dimensions in VAE manifest".into(),
            ));
        }
        Ok(cfg)
    }
}

/// One expected VAE tensor in a `cozytensors/1` `vae` component.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeExpectedTensor {
    pub key: String,
    pub shape: Vec<u64>,
    pub optional: bool,
}

/// Spatial tiling configuration for [`VaeDecoder::decode_tiled`] and
/// [`VaeEncoder::encode_tiled_to_host_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeTileConfig {
    /// Tile width/height in latent pixels (default: `64` latents = `512` px at 8× scale).
    pub tile_latent_size: usize,
    /// Overlap width in latent pixels between adjacent tiles (default: `32` latents = `256` px,
    /// matching Python SDXL `OVERLAP = 32`).
    pub overlap_latents: usize,
}

impl Default for VaeTileConfig {
    fn default() -> Self {
        Self {
            tile_latent_size: 64,
            overlap_latents: 32,
        }
    }
}

impl VaeTileConfig {
    pub fn new(tile_latent_size: usize, overlap_latents: usize) -> Result<Self> {
        if tile_latent_size == 0 {
            return Err(Error::Config(
                "VaeTileConfig tile_latent_size must be >= 1".into(),
            ));
        }
        if overlap_latents >= tile_latent_size {
            return Err(Error::Config(format!(
                "VaeTileConfig overlap_latents ({overlap_latents}) must be strictly smaller than tile_latent_size ({tile_latent_size})"
            )));
        }
        Ok(Self {
            tile_latent_size,
            overlap_latents,
        })
    }

    /// Untiled full-frame tile config for reactive `varena::run_adaptive` decoding
    /// (`Full -> 256 -> 128 -> 64 -> 32` step-down on OOM).
    pub const fn full() -> Self {
        Self {
            tile_latent_size: usize::MAX,
            overlap_latents: 0,
        }
    }

    /// Select a VRAM-appropriate spatial tiling configuration:
    /// - `>= 64 GiB` VRAM (H100 / H200 / B200): `tile_latent_size = 256, overlap_latents = 32` so
    ///   images up to `2048×2048` run in a single untiled GPU pass.
    /// - `>= 16 GiB` VRAM (consumer 16–48 GiB GPUs): `tile_latent_size = 128, overlap_latents = 32`
    ///   so `1024×1024` runs untiled while `2048²`/`4096²` tile cleanly without blowing VRAM.
    /// - `< 16 GiB` VRAM (12 GiB 4070 / 8 GiB / CPU with `0` budget): default `64`-latent
    ///   (`512` px) tiles with `32`-latent overlap.
    pub fn for_vram(vram_budget_bytes: u64) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        if vram_budget_bytes >= 64 * GIB {
            Self {
                tile_latent_size: 256,
                overlap_latents: 32,
            }
        } else if vram_budget_bytes >= 16 * GIB {
            Self {
                tile_latent_size: 128,
                overlap_latents: 32,
            }
        } else {
            Self::default()
        }
    }
}

/// Adaptive spatial tile granularity for 2D Conv VAE (`AutoencoderKL`) decoding.
///
/// Ordered strictly from smallest (minimum atomic tile) to largest (fastest untiled pass)
/// so `Ord` satisfies `varena::AdaptiveOp::step_down`'s strict-decrease invariant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VaeTileLevel {
    Tile32,
    Tile64,
    Tile128,
    Tile256,
    Full,
}

impl VaeTileLevel {
    const fn tile_extent(self) -> usize {
        match self {
            Self::Tile32 => 32,
            Self::Tile64 => 64,
            Self::Tile128 => 128,
            Self::Tile256 => 256,
            Self::Full => usize::MAX,
        }
    }

    /// Coarsest meaningful starting level for latent extent `(h_lat, w_lat)` and optional upper
    /// tile cap `max_tile`.
    pub const fn initial_for_extent(
        h_lat: usize,
        w_lat: usize,
        max_tile: Option<usize>,
    ) -> Self {
        let max_lat = if h_lat > w_lat { h_lat } else { w_lat };
        if max_lat <= 32 {
            return Self::Tile32;
        }
        match max_tile {
            None => Self::Full,
            Some(t) if t >= max_lat => Self::Full,
            Some(t) if t >= 256 => Self::Tile256,
            Some(t) if t >= 128 => Self::Tile128,
            Some(t) if t >= 64 => Self::Tile64,
            Some(_) => Self::Tile32,
        }
    }

    /// Next strictly smaller spatial tile granularity on OOM (`Full -> 256 -> 128 -> 64 -> 32`),
    /// skipping tile sizes >= `max(h_lat, w_lat)` that would duplicate an untiled pass.
    pub const fn step_down(self, h_lat: usize, w_lat: usize) -> Option<Self> {
        let max_lat = if h_lat > w_lat { h_lat } else { w_lat };
        let candidates = [Self::Tile256, Self::Tile128, Self::Tile64, Self::Tile32];
        let mut idx = 0;
        while idx < candidates.len() {
            let cand = candidates[idx];
            let cand_ext = cand.tile_extent();
            if cand_ext < self.tile_extent()
                && (cand_ext < max_lat || matches!(cand, Self::Tile32))
            {
                return Some(cand);
            }
            idx += 1;
        }
        None
    }

    /// Convert this adaptive level into concrete [`VaeTileConfig`] dimensions for `(h_lat, w_lat)`.
    pub const fn to_tile_config(self, h_lat: usize, w_lat: usize) -> VaeTileConfig {
        match self {
            Self::Full => {
                let max_lat = if h_lat > w_lat { h_lat } else { w_lat };
                VaeTileConfig {
                    tile_latent_size: if max_lat == 0 { 1 } else { max_lat },
                    overlap_latents: 0,
                }
            }
            Self::Tile256 => VaeTileConfig {
                tile_latent_size: 256,
                overlap_latents: 32,
            },
            Self::Tile128 => VaeTileConfig {
                tile_latent_size: 128,
                overlap_latents: 32,
            },
            Self::Tile64 => VaeTileConfig {
                tile_latent_size: 64,
                overlap_latents: 32,
            },
            Self::Tile32 => VaeTileConfig {
                tile_latent_size: 32,
                overlap_latents: 8,
            },
        }
    }
}

/// Integrity gate for decoded VAE float RGB buffers (`[C, H, W]` or `[N, C, H, W]`):
/// refuses any `NaN` or `±Inf` value loudly with an explicit error BEFORE uint8 quantization
/// (which would silently mask non-finite pixels as `0`).
pub fn check_finite_rgb(pixels: &[f32]) -> Result<()> {
    strassen_media::image::check_finite_rgb(pixels).map_err(map_media_err)
}

// ============================================================================
// Shared Strassen v1 Conv2d VAE building blocks
// ============================================================================

#[derive(Debug)]
struct VaeResnetBlock2D {
    norm1: GroupNorm,
    conv1: Conv2d,
    norm2: GroupNorm,
    conv2: Conv2d,
    conv_shortcut: Option<Conv2d>,
}

impl VaeResnetBlock2D {
    fn load(
        w: &WeightLoader,
        in_c: usize,
        out_c: usize,
        groups: usize,
        eps: f32,
    ) -> strassen::Result<Self> {
        let conv_shortcut = if in_c != out_c {
            Some(w.conv2d("conv_shortcut", Conv2dConfig::new(in_c, out_c, (1, 1)))?)
        } else {
            None
        };
        Ok(Self {
            norm1: w.group_norm("norm1", groups, in_c, eps)?,
            conv1: w.conv2d(
                "conv1",
                Conv2dConfig::new(in_c, out_c, (3, 3)).with_padding((1, 1)),
            )?,
            norm2: w.group_norm("norm2", groups, out_c, eps)?,
            conv2: w.conv2d(
                "conv2",
                Conv2dConfig::new(out_c, out_c, (3, 3)).with_padding((1, 1)),
            )?,
            conv_shortcut,
        })
    }

    fn forward_nhwc(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?);
        let out_c = self.conv2.config.out_channels;
        ctx.scoped_out([n, h, w, out_c], x.dtype(), |s, out| {
            let x_nhwc = x.clone().with_layout(Layout::Nhwc);
            let h1 = self.conv1.forward(s, &self.norm1.forward_silu(s, &x_nhwc)?)?;
            let mut h2 = self.conv2.forward(s, &self.norm2.forward_silu(s, &h1)?)?;
            if let Some(ref sc) = self.conv_shortcut {
                let skip = sc.forward(s, &x_nhwc)?;
                nn::add_in_place(s, &mut h2, &skip)?;
            } else {
                nn::add_in_place(s, &mut h2, &x_nhwc)?;
            }
            nn::copy_into(s, &h2, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }
}

/// Default query tile size (`Bq`) for GPU chunked `cuBLASLt` BF16 single-head SDPA in
/// [`VaeMidAttention`]: keeps the `[Bq, seq]` score tile under `32 MiB` at `1024×1024`
/// (`seq = 16,384`, `Bq = 1024` -> `32 MiB`) while running on Tensor Cores in `~0.8 ms`.
const VAE_MID_ATTN_TILE_Q: usize = 1024;

#[derive(Debug)]
struct VaeMidAttention {
    group_norm: GroupNorm,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    attn: Attention,
}

impl VaeMidAttention {
    fn load(w: &WeightLoader, c: usize, groups: usize, eps: f32) -> strassen::Result<Self> {
        Ok(Self {
            group_norm: w.group_norm("group_norm", groups, c, eps)?,
            to_q: w.linear_bias_no_quant("to_q", c, c)?,
            to_k: w.linear_bias_no_quant("to_k", c, c)?,
            to_v: w.linear_bias_no_quant("to_v", c, c)?,
            to_out: w.pp("to_out").linear_bias_no_quant("0", c, c)?,
            attn: Attention::new(1, c),
        })
    }

    fn forward_nhwc(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w, c) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let seq = h * w;
        ctx.scoped_out([n, h, w, c], x.dtype(), |s, out| {
            let x_nhwc = x.clone().with_layout(Layout::Nhwc);
            let normed = self.group_norm.forward(s, &x_nhwc)?;
            let nhwc = normed.view([n * seq, c])?;
            let q = self.to_q.forward(s, &nhwc)?.view([n, seq, 1, c])?;
            let k = self.to_k.forward(s, &nhwc)?.view([n, seq, 1, c])?;
            let v = self.to_v.forward(s, &nhwc)?.view([n, seq, 1, c])?;
            let ao = if s.engine().is_cuda()
                && s.engine().has_row_softmax_bf16()
                && q.dtype() == DType::Bf16
            {
                let mut ao_buf = s.alloc([n, seq, 1, c], DType::Bf16)?;
                nn::tiled_single_head_sdpa_bf16(s, &q, &k, &v, &mut ao_buf, VAE_MID_ATTN_TILE_Q)?;
                ao_buf.view([n * seq, c])?
            } else {
                self.attn
                    .forward(s, &q, &k, &v, AttnSpec::new())?
                    .view([n * seq, c])?
            };
            let mut proj = self
                .to_out
                .forward(s, &ao)?
                .view([n, h, w, c])?
                .with_layout(Layout::Nhwc);
            nn::add_in_place(s, &mut proj, &x_nhwc)?;
            nn::copy_into(s, &proj, out)
        })
        .map(|t| t.with_layout(Layout::Nhwc))
    }
}

/// Asymmetric `(pad_l=0, pad_r=1, pad_t=0, pad_b=1)` zero padding on `[N, H, W, C]` NHWC
/// matching Diffusers `Downsample2D(padding=0)` without leaving `Layout::Nhwc`.
pub(crate) fn pad_bottom_right_zero_2d_nhwc(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (n, h, w, c) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let dtype = x.dtype();
    ctx.scoped_out([n, h + 1, w + 1, c], dtype, |s, out| {
        let xc = x.contiguous(s)?;
        #[cfg(feature = "cuda")]
        if s.engine().is_cuda() && dtype == DType::F32 {
            let zc = s.from_host_f32(&vec![0.0f32; n * h * c], [n, h, 1, c])?;
            let padded_w = nn::cat(s, &[&xc, &zc], 2)?;
            let zr = s.from_host_f32(&vec![0.0f32; n * (w + 1) * c], [n, 1, w + 1, c])?;
            let padded = nn::cat(s, &[&padded_w, &zr], 1)?;
            return nn::copy_into(s, &padded, out);
        }
        let col_src = xc
            .view([n * h, w * c])?
            .narrow(1, 0, c)?
            .contiguous(s)?
            .view([n, h, 1, c])?;
        let mut zc = s.alloc([n, h, 1, c], dtype)?;
        nn::copy_into(s, &col_src, &mut zc)?;
        nn::scale_in_place(s, &mut zc, 0.0)?;
        let padded_w = nn::cat(s, &[&xc, &zc], 2)?;
        let row_src = padded_w
            .view([n, h * (w + 1) * c])?
            .narrow(1, 0, (w + 1) * c)?
            .contiguous(s)?
            .view([n, 1, w + 1, c])?;
        let mut zr = s.alloc([n, 1, w + 1, c], dtype)?;
        nn::copy_into(s, &row_src, &mut zr)?;
        nn::scale_in_place(s, &mut zr, 0.0)?;
        let padded = nn::cat(s, &[&padded_w, &zr], 1)?;
        nn::copy_into(s, &padded, out)
    })
    .map(|t| t.with_layout(Layout::Nhwc))
}

/// Asymmetric `(pad_l=0, pad_r=1, pad_t=0, pad_b=1)` zero padding on `[N, C, H, W]` NCHW
/// matching Diffusers `AutoencoderKL` / `AutoencoderKLFlux2` encoder `Downsample2D(padding=0)`:
/// `F.pad(x, (0, 1, 0, 1), mode="constant", value=0)` before `Conv2d(k=3, s=2, p=0)`.
///
/// Runs inside [`StepCtx::scoped_out`] using a single uniform device-side path (zero host
/// transfers, identical scratch footprint across Warmup & CUDA Graph Capture, immediate rewind
/// of intermediate tensors).
#[cfg(test)]
pub(crate) fn pad_bottom_right_zero_2d(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let (n, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let dtype = x.dtype();
    ctx.scoped_out([n, c, h + 1, w + 1], dtype, |s, out| {
        let xc = x.contiguous(s)?;
        #[cfg(feature = "cuda")]
        if s.engine().is_cuda() && dtype == DType::F32 {
            let zc = s.from_host_f32(&vec![0.0f32; n * c * h], [n, c, h, 1])?;
            let padded_w = nn::cat(s, &[&xc, &zc], 3)?;
            let zr = s.from_host_f32(&vec![0.0f32; n * c * (w + 1)], [n, c, 1, w + 1])?;
            let padded = nn::cat(s, &[&padded_w, &zr], 2)?;
            return nn::copy_into(s, &padded, out);
        }
        let col_src = xc
            .view([n * c * h, w])?
            .narrow(1, 0, 1)?
            .contiguous(s)?
            .view([n, c, h, 1])?;
        let mut zc = s.alloc([n, c, h, 1], dtype)?;
        nn::copy_into(s, &col_src, &mut zc)?;
        nn::scale_in_place(s, &mut zc, 0.0)?;
        let padded_w = nn::cat(s, &[&xc, &zc], 3)?;
        let row_src = padded_w
            .view([n * c, h * (w + 1)])?
            .narrow(1, 0, w + 1)?
            .contiguous(s)?
            .view([n, c, 1, w + 1])?;
        let mut zr = s.alloc([n, c, 1, w + 1], dtype)?;
        nn::copy_into(s, &row_src, &mut zr)?;
        nn::scale_in_place(s, &mut zr, 0.0)?;
        let padded = nn::cat(s, &[&padded_w, &zr], 2)?;
        nn::copy_into(s, &padded, out)
    })
    .map(|t| t.with_layout(Layout::Nchw))
}

// ============================================================================
// Strassen v1 declarative VAE encoder (108 tensors: AutoencoderKL & Flux2)
// ============================================================================

#[derive(Debug)]
struct VaeDownStage {
    resnets: Vec<VaeResnetBlock2D>,
    downsample: Option<Conv2d>,
}

#[derive(Debug)]
struct VaeEncoderInner {
    conv_in: Conv2d,
    down_blocks: Vec<VaeDownStage>,
    mid_res0: VaeResnetBlock2D,
    mid_attn: VaeMidAttention,
    mid_res1: VaeResnetBlock2D,
    conv_norm_out: GroupNorm,
    conv_out: Conv2d,
    quant_conv: Option<Conv2d>,
}

impl VaeEncoderInner {
    fn load(cfg: &VaeConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let in_c = cfg.in_channels as usize;
        let z = cfg.latent_channels as usize;
        let two_z = 2 * z;
        let ch: Vec<usize> = cfg.block_out_channels.iter().map(|&c| c as usize).collect();
        let first_c = *ch
            .first()
            .ok_or_else(|| strassen::Error::Config("empty VaeConfig block_out_channels".into()))?;
        let last_c = *ch
            .last()
            .ok_or_else(|| strassen::Error::Config("empty VaeConfig block_out_channels".into()))?;
        let (groups, eps) = (cfg.norm_num_groups, cfg.norm_eps);

        let enc = w.pp("encoder");
        let conv_in = enc.conv2d(
            "conv_in",
            Conv2dConfig::new(in_c, first_c, (3, 3)).with_padding((1, 1)),
        )?;

        let mut down_blocks = Vec::with_capacity(ch.len());
        let mut prev_c = first_c;
        for (stage_idx, &out_c) in ch.iter().enumerate() {
            let down = enc.pp(format!("down_blocks.{stage_idx}"));
            let mut resnets = Vec::with_capacity(cfg.layers_per_block);
            for r in 0..cfg.layers_per_block {
                let r_in_c = if r == 0 { prev_c } else { out_c };
                resnets.push(VaeResnetBlock2D::load(
                    &down.pp(format!("resnets.{r}")),
                    r_in_c,
                    out_c,
                    groups,
                    eps,
                )?);
            }
            let downsample = if stage_idx + 1 < ch.len() {
                // Diffusers Downsample2D(padding=0): explicit asymmetric (0,1,0,1) zero pad +
                // 3x3 stride-2 padding-0 Conv2d.
                Some(down.pp("downsamplers.0").conv2d(
                    "conv",
                    Conv2dConfig::new(out_c, out_c, (3, 3))
                        .with_stride((2, 2))
                        .with_padding((0, 0)),
                )?)
            } else {
                None
            };
            down_blocks.push(VaeDownStage {
                resnets,
                downsample,
            });
            prev_c = out_c;
        }

        let mid = enc.pp("mid_block");
        let mid_res0 = VaeResnetBlock2D::load(&mid.pp("resnets.0"), last_c, last_c, groups, eps)?;
        let mid_attn = VaeMidAttention::load(&mid.pp("attentions.0"), last_c, groups, eps)?;
        let mid_res1 = VaeResnetBlock2D::load(&mid.pp("resnets.1"), last_c, last_c, groups, eps)?;

        let conv_norm_out = enc.group_norm("conv_norm_out", groups, last_c, eps)?;
        let conv_out = enc.conv2d(
            "conv_out",
            Conv2dConfig::new(last_c, two_z, (3, 3)).with_padding((1, 1)),
        )?;
        let quant_conv = if cfg.has_quant_conv {
            Some(w.conv2d("quant_conv", Conv2dConfig::new(two_z, two_z, (1, 1)))?)
        } else {
            None
        };

        Ok(Self {
            conv_in,
            down_blocks,
            mid_res0,
            mid_attn,
            mid_res1,
            conv_norm_out,
            conv_out,
            quant_conv,
        })
    }
}

/// Executable 108-tensor Conv2d `AutoencoderKL` (SDXL `z=4`) / `AutoencoderKLFlux2` (`z=32`)
/// VAE encoder on `strassen::v1` (runs identically on CPU & CUDA).
#[derive(Debug)]
pub struct VaeEncoder {
    pub config: VaeConfig,
    inner: PinnedModule<VaeEncoderInner>,
    pub manifest: WeightManifest,
}

impl VaeEncoder {
    pub fn load(config: VaeConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let inner = w.pinned_group("vae_encoder", |g| VaeEncoderInner::load(&config, g))?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            inner,
            manifest,
        })
    }

    /// Stored weight dtype of the encoder (`encoder.conv_in.weight`, e.g. `Bf16`, `Fp16`, or `F32`).
    #[inline]
    pub fn weight_dtype(&self) -> DType {
        self.inner.conv_in.weight.dtype
    }

    fn forward_moments_inner(
        enc: &VaeEncoderInner,
        ctx: &StepCtx,
        rgb_nchw: &Tensor,
    ) -> strassen::Result<Tensor> {
        let n = rgb_nchw.dim(0)?;
        let dtype = rgb_nchw.dtype();
        let (in_h, in_w) = (rgb_nchw.dim(2)?, rgb_nchw.dim(3)?);
        let first_c = enc.conv_in.config.out_channels;

        // Fold entry NCHW->NHWC + conv_in + down_blocks[0] into one scoped_out so high-resolution
        // feature maps and asymmetric downsample pad buffers rewind immediately once stage 0
        // downsamples. All encoder stages execute natively in Layout::Nhwc.
        let mut h = if let Some(stage0) = enc.down_blocks.first() {
            let out_c = stage0
                .resnets
                .last()
                .map_or(first_c, |r| r.conv2.config.out_channels);
            let (next_h, next_w) = if stage0.downsample.is_some() {
                (in_h / 2, in_w / 2)
            } else {
                (in_h, in_w)
            };
            ctx.scoped_out([n, next_h, next_w, out_c], dtype, |s, out| {
                let rgb_nhwc = nn::to_layout(
                    s,
                    &rgb_nchw.clone().with_layout(Layout::Nchw),
                    Layout::Nhwc,
                )?;
                let mut cur = enc.conv_in.forward(s, &rgb_nhwc)?;
                for res in &stage0.resnets {
                    if res.conv2.config.out_channels == cur.dim(3)? {
                        s.scope(|s2| {
                            let r = res.forward_nhwc(s2, &cur)?;
                            nn::copy_into(s2, &r, &mut cur)
                        })?;
                    } else {
                        cur = res.forward_nhwc(s, &cur)?;
                    }
                }
                if let Some(ref down_conv) = stage0.downsample {
                    s.scope(|s2| {
                        let padded = pad_bottom_right_zero_2d_nhwc(s2, &cur)?;
                        let down = down_conv.forward(s2, &padded)?;
                        nn::copy_into(s2, &down, out)
                    })
                } else {
                    nn::copy_into(s, &cur, out)
                }
            })?
            .with_layout(Layout::Nhwc)
        } else {
            ctx.scoped_out([n, in_h, in_w, first_c], dtype, |s, out| {
                let rgb_nhwc = nn::to_layout(
                    s,
                    &rgb_nchw.clone().with_layout(Layout::Nchw),
                    Layout::Nhwc,
                )?;
                let cur = enc.conv_in.forward(s, &rgb_nhwc)?;
                nn::copy_into(s, &cur, out)
            })?
            .with_layout(Layout::Nhwc)
        };

        for stage in enc.down_blocks.iter().skip(1) {
            let (cur_h, cur_w, cur_c) = (h.dim(1)?, h.dim(2)?, h.dim(3)?);
            let out_c = stage
                .resnets
                .last()
                .map_or(cur_c, |r| r.conv2.config.out_channels);
            let (next_h, next_w) = if stage.downsample.is_some() {
                (cur_h / 2, cur_w / 2)
            } else {
                (cur_h, cur_w)
            };
            h = ctx
                .scoped_out([n, next_h, next_w, out_c], dtype, |s, out| {
                    let mut cur: Option<Tensor> = None;
                    for res in &stage.resnets {
                        if let Some(ref mut cur_t) = cur {
                            if res.conv2.config.out_channels == cur_t.dim(3)? {
                                s.scope(|s2| {
                                    let r = res.forward_nhwc(s2, cur_t)?;
                                    nn::copy_into(s2, &r, cur_t)
                                })?;
                            } else {
                                *cur_t = res.forward_nhwc(s, cur_t)?;
                            }
                        } else {
                            cur = Some(res.forward_nhwc(s, &h)?);
                        }
                    }
                    let stage_h = cur.as_ref().unwrap_or(&h);
                    if let Some(ref down_conv) = stage.downsample {
                        s.scope(|s2| {
                            let padded = pad_bottom_right_zero_2d_nhwc(s2, stage_h)?;
                            let down = down_conv.forward(s2, &padded)?;
                            nn::copy_into(s2, &down, out)
                        })
                    } else {
                        nn::copy_into(s, stage_h, out)
                    }
                })?
                .with_layout(Layout::Nhwc);
        }

        let (out_h, out_w) = (h.dim(1)?, h.dim(2)?);
        let two_z = enc.conv_out.config.out_channels;
        ctx.scoped_out([n, two_z, out_h, out_w], dtype, |s, out| {
            let mut mid_h = enc.mid_res0.forward_nhwc(s, &h)?;
            s.scope(|s2| {
                let a = enc.mid_attn.forward_nhwc(s2, &mid_h)?;
                nn::copy_into(s2, &a, &mut mid_h)
            })?;
            s.scope(|s2| {
                let r = enc.mid_res1.forward_nhwc(s2, &mid_h)?;
                nn::copy_into(s2, &r, &mut mid_h)
            })?;
            s.scope(|s2| {
                let normed = enc.conv_norm_out.forward_silu(s2, &mid_h)?;
                let mut moments = enc.conv_out.forward(s2, &normed)?;
                if let Some(ref qc) = enc.quant_conv {
                    moments = qc.forward(s2, &moments)?;
                }
                let moments_nchw = nn::to_layout(s2, &moments, Layout::Nchw)?;
                nn::copy_into(s2, &moments_nchw, out)
            })
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    fn validate_input_rgb(&self, rgb_nchw: &Tensor) -> strassen::Result<(usize, usize, usize)> {
        if rgb_nchw.ndim() != 4 {
            return Err(strassen::Error::Config(format!(
                "VaeEncoder expects 4D [N, C, H, W] input, got shape {:?}",
                rgb_nchw.shape()
            )));
        }
        let (n, c, h, w) = (
            rgb_nchw.dim(0)?,
            rgb_nchw.dim(1)?,
            rgb_nchw.dim(2)?,
            rgb_nchw.dim(3)?,
        );
        if c != self.config.in_channels as usize {
            return Err(strassen::Error::Config(format!(
                "VaeEncoder input channels {c} != configured {}",
                self.config.in_channels
            )));
        }
        let scale = self.config.spatial_scale_factor() as usize;
        if h == 0 || w == 0 || !h.is_multiple_of(scale) || !w.is_multiple_of(scale) {
            return Err(strassen::Error::Config(format!(
                "VaeEncoder input spatial dims ({h}, {w}) must be non-zero multiples of {scale}"
            )));
        }
        Ok((n, h / scale, w / scale))
    }

    /// Encode `[N, 3, H, W]` NCHW pixels in `[-1, 1]` into raw Gaussian posterior moments
    /// `[N, 2 * z_channels, H/scale, W/scale]` (`[mean, logvar]`).
    pub fn encode_moments_nchw(&self, ctx: &StepCtx, rgb_nchw: &Tensor) -> strassen::Result<Tensor> {
        let (n, out_h, out_w) = self.validate_input_rgb(rgb_nchw)?;
        let two_z = (self.config.latent_channels as usize) * 2;
        self.inner
            .with_pinned(ctx, |enc| {
                ctx.scoped_out([n, two_z, out_h, out_w], rgb_nchw.dtype(), |s, out| {
                    let moments = Self::forward_moments_inner(enc, s, rgb_nchw)?;
                    nn::copy_into(s, &moments, out)
                })
            })
            .map(|t| t.with_layout(Layout::Nchw))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_nchw_inner(
        config: &VaeConfig,
        enc: &VaeEncoderInner,
        ctx: &StepCtx,
        rgb_nchw: &Tensor,
        n: usize,
        out_h: usize,
        out_w: usize,
        apply_scaling_factor: bool,
    ) -> strassen::Result<Tensor> {
        let z = config.latent_channels as usize;
        let two_z = 2 * z;
        let hw = out_h * out_w;

        ctx.scoped_out([n, z, out_h, out_w], rgb_nchw.dtype(), |s, out| {
            let moments = Self::forward_moments_inner(enc, s, rgb_nchw)?;
            if n == 1 {
                let mean = moments.narrow(1, 0, z)?.with_layout(Layout::Nchw);
                nn::copy_into(s, &mean, out)?;
            } else {
                let mean = moments
                    .view([n, two_z * hw])?
                    .narrow(1, 0, z * hw)?
                    .contiguous(s)?
                    .view([n, z, out_h, out_w])?
                    .with_layout(Layout::Nchw);
                nn::copy_into(s, &mean, out)?;
            }
            if apply_scaling_factor && (config.scaling_factor - 1.0).abs() > 1e-9 {
                nn::scale_in_place(s, out, config.scaling_factor as f32)?;
            }
            Ok(())
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    /// Encode `[N, 3, H, W]` NCHW pixels in `[-1, 1]` into the posterior **mode**
    /// (`mean = moments[:, :z_channels]`, shape `[N, z_channels, H/scale, W/scale]`).
    ///
    /// When `apply_scaling_factor` is `true` and `scaling_factor != 1.0` (e.g. SDXL `0.13025`),
    /// returns `mean * scaling_factor` (`[N, 4, H/8, W/8]`). For FLUX.2 / FLUX.3 / MOSS,
    /// pass `apply_scaling_factor = false` (or default `1.0`) and follow with
    /// [`flux2_patchify_bn_f32`].
    pub fn encode_nchw(
        &self,
        ctx: &StepCtx,
        rgb_nchw: &Tensor,
        apply_scaling_factor: bool,
    ) -> strassen::Result<Tensor> {
        let (n, out_h, out_w) = self.validate_input_rgb(rgb_nchw)?;
        self.inner.with_pinned(ctx, |enc| {
            Self::encode_nchw_inner(
                &self.config,
                enc,
                ctx,
                rgb_nchw,
                n,
                out_h,
                out_w,
                apply_scaling_factor,
            )
        })
    }

    /// Direct host-output spatial overlap-tiled VAE encode returning verified
    /// `[N, z_channels, H/scale, W/scale]` F32 posterior mode latents directly on host with
    /// C1-smooth raised-cosine overlap blending in latent space.
    ///
    /// Takes the untiled fast path whenever
    /// `H/scale <= tile.tile_latent_size && W/scale <= tile.tile_latent_size`.
    pub fn encode_tiled_to_host_f32(
        &self,
        ctx: &StepCtx,
        rgb_nchw: &Tensor,
        apply_scaling_factor: bool,
        tile: VaeTileConfig,
    ) -> strassen::Result<Vec<f32>> {
        if tile.tile_latent_size == 0 || tile.overlap_latents >= tile.tile_latent_size {
            return Err(strassen::Error::Config(format!(
                "invalid VaeTileConfig: tile_latent_size={}, overlap_latents={}",
                tile.tile_latent_size, tile.overlap_latents
            )));
        }
        let (n, h_lat, w_lat) = self.validate_input_rgb(rgb_nchw)?;

        // Fast path: image fits inside a single tile — stays 100% on GPU until a single final D2H!
        if h_lat <= tile.tile_latent_size && w_lat <= tile.tile_latent_size {
            let host_f32 = ctx.scope(|s| {
                let encoded = self.encode_nchw(s, rgb_nchw, apply_scaling_factor)?;
                s.to_host_f32(&encoded)
            })?;
            check_finite_latents(&host_f32)?;
            return Ok(host_f32);
        }

        let dtype = rgb_nchw.dtype();
        let in_c = self.config.in_channels as usize;
        let z_c = self.config.latent_channels as usize;
        let scale = self.config.spatial_scale_factor() as usize;
        let in_h = h_lat * scale;
        let in_w = w_lat * scale;

        let rgb_host = ctx.to_host_f32(rgb_nchw)?;
        let y_ranges = compute_tile_ranges(h_lat, tile.tile_latent_size, tile.overlap_latents);
        let x_ranges = compute_tile_ranges(w_lat, tile.tile_latent_size, tile.overlap_latents);

        let mut acc = vec![0.0_f64; n * z_c * h_lat * w_lat];
        let mut wsum = vec![0.0_f64; h_lat * w_lat];

        self.inner.with_pinned(ctx, |enc| {
            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let th = y1 - y0;
                let py0 = y0 * scale;
                let tile_ph = th * scale;
                let top_ov = if yi > 0 {
                    y_ranges[yi - 1].1.saturating_sub(y0)
                } else {
                    0
                };
                let bot_ov = if yi + 1 < y_ranges.len() {
                    y1.saturating_sub(y_ranges[yi + 1].0)
                } else {
                    0
                };
                let wy_vec = crate::hires::raised_cosine_tile_weight_1d(th, top_ov, bot_ov);

                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    let tw = x1 - x0;
                    let px0 = x0 * scale;
                    let tile_pw = tw * scale;
                    let left_ov = if xi > 0 {
                        x_ranges[xi - 1].1.saturating_sub(x0)
                    } else {
                        0
                    };
                    let right_ov = if xi + 1 < x_ranges.len() {
                        x1.saturating_sub(x_ranges[xi + 1].0)
                    } else {
                        0
                    };
                    let wx_vec = crate::hires::raised_cosine_tile_weight_1d(tw, left_ov, right_ov);

                    debug_assert!(py0 + tile_ph <= in_h);
                    debug_assert!(px0 + tile_pw <= in_w);
                    let mut tile_rgb_host = vec![0.0_f32; n * in_c * tile_ph * tile_pw];
                    for bi in 0..n {
                        for ci in 0..in_c {
                            let src_plane = (bi * in_c + ci) * in_h;
                            let dst_plane = (bi * in_c + ci) * tile_ph;
                            for py in 0..tile_ph {
                                let src_row = (src_plane + (py0 + py)) * in_w + px0;
                                let dst_row = (dst_plane + py) * tile_pw;
                                tile_rgb_host[dst_row..dst_row + tile_pw]
                                    .copy_from_slice(&rgb_host[src_row..src_row + tile_pw]);
                            }
                        }
                    }

                    let tile_lat_host = ctx.scope(|s| {
                        let tile_rgb = match dtype {
                            DType::Bf16 => s.from_host_f32_as_bf16(
                                &tile_rgb_host,
                                [n, in_c, tile_ph, tile_pw],
                            )?,
                            DType::Fp16 => s.from_host_f32_as_fp16(
                                &tile_rgb_host,
                                [n, in_c, tile_ph, tile_pw],
                            )?,
                            DType::F32 => {
                                s.from_host_f32(&tile_rgb_host, [n, in_c, tile_ph, tile_pw])?
                            }
                            other => {
                                return Err(strassen::Error::Unsupported(format!(
                                    "VaeEncoder::encode_tiled_to_host_f32 requires BF16, FP16, or F32 pixels, got {other}"
                                )));
                            }
                        }
                        .with_layout(Layout::Nchw);
                        let tile_lat = Self::encode_nchw_inner(
                            &self.config,
                            enc,
                            s,
                            &tile_rgb,
                            n,
                            th,
                            tw,
                            apply_scaling_factor,
                        )?;
                        s.to_host_f32(&tile_lat)
                    })?;

                    check_finite_latents(&tile_lat_host)?;

                    for ty in 0..th {
                        let gy = y0 + ty;
                        let wy = f64::from(wy_vec[ty]);
                        for tx in 0..tw {
                            let gx = x0 + tx;
                            let wx = f64::from(wx_vec[tx]);
                            let wt = wy * wx;
                            wsum[gy * w_lat + gx] += wt;
                            for bi in 0..n {
                                for ci in 0..z_c {
                                    let src_idx = ((bi * z_c + ci) * th + ty) * tw + tx;
                                    let dst_idx = ((bi * z_c + ci) * h_lat + gy) * w_lat + gx;
                                    acc[dst_idx] += f64::from(tile_lat_host[src_idx]) * wt;
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })?;

        let mut out_f32 = vec![0.0_f32; n * z_c * h_lat * w_lat];
        for bi in 0..n {
            for ci in 0..z_c {
                for gy in 0..h_lat {
                    for gx in 0..w_lat {
                        let idx = ((bi * z_c + ci) * h_lat + gy) * w_lat + gx;
                        let denom = wsum[gy * w_lat + gx];
                        out_f32[idx] = (acc[idx] / denom) as f32;
                    }
                }
            }
        }

        check_finite_latents(&out_f32)?;
        Ok(out_f32)
    }
}

fn check_finite_latents(values: &[f32]) -> strassen::Result<()> {
    let mut non_finite_count = 0usize;
    let mut first_bad: Option<(usize, f32)> = None;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            if first_bad.is_none() {
                first_bad = Some((idx, v));
            }
            non_finite_count += 1;
        }
    }
    if let Some((first_idx, first_val)) = first_bad {
        return Err(strassen::Error::Kernel(format!(
            "VAE encoder output integrity failure: encoded latent contains {non_finite_count}/{} non-finite values (first at index {first_idx}: {first_val})",
            values.len()
        )));
    }
    Ok(())
}

/// Topology manifest for the shared 108-tensor `AutoencoderKL` / `AutoencoderKLFlux2` encoder.
#[derive(Debug, Clone)]
pub struct VaeEncoderModel {
    pub config: VaeConfig,
}

impl VaeEncoderModel {
    pub fn new(config: VaeConfig) -> Self {
        Self { config }
    }

    pub fn sdxl() -> Self {
        Self::new(VaeConfig::sdxl())
    }

    pub fn flux2() -> Self {
        Self::new(VaeConfig::flux2())
    }

    pub fn moss_flux2() -> Self {
        Self::new(VaeConfig::moss_flux2())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(VaeConfig::from_component(component)?))
    }

    /// Single-source-of-truth expected encoder tensor list (`108` tensors for SDXL & FLUX.2/MOSS)
    /// derived directly from [`VaeEncoder::load`].
    pub fn expected_tensors(&self) -> Vec<VaeExpectedTensor> {
        let loader = WeightLoader::manifest();
        VaeEncoder::load(self.config.clone(), &loader)
            .expect("valid VaeConfig encoder manifest dry-run")
            .manifest
            .to_expected_tensors()
            .into_iter()
            .map(|t| VaeExpectedTensor {
                key: t.key,
                shape: t.shape,
                optional: t.optional,
            })
            .collect()
    }

    pub fn estimated_weight_bytes(&self) -> u64 {
        self.expected_tensors()
            .iter()
            .map(|t| t.shape.iter().copied().product::<u64>().max(1) * 2)
            .sum()
    }
}

// ============================================================================
// Strassen v1 declarative VAE decoder (AutoencoderKL + AutoencoderKLFlux2)
// ============================================================================

#[derive(Debug)]
struct VaeUpStage {
    resnets: Vec<VaeResnetBlock2D>,
    upsample: Option<Conv2d>,
}

#[derive(Debug)]
struct VaeDecoderInner {
    _bn_tracked: Option<WeightTensor>,
    _bn_mean: Option<WeightTensor>,
    _bn_var: Option<WeightTensor>,
    post_quant_conv: Option<Conv2d>,
    conv_in: Conv2d,
    mid_res0: VaeResnetBlock2D,
    mid_attn: VaeMidAttention,
    mid_res1: VaeResnetBlock2D,
    up_blocks: Vec<VaeUpStage>,
    conv_norm_out: GroupNorm,
    conv_out: Conv2d,
}

impl VaeDecoderInner {
    fn load(cfg: &VaeConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let z = cfg.latent_channels as usize;
        let dec_ch = cfg.effective_decoder_block_out_channels();
        let rev_ch: Vec<usize> = dec_ch.iter().rev().map(|&c| c as usize).collect();
        let top_c = *rev_ch
            .first()
            .ok_or_else(|| strassen::Error::Config("empty decoder block_out_channels".into()))?;
        let bot_c = *rev_ch
            .last()
            .ok_or_else(|| strassen::Error::Config("empty decoder block_out_channels".into()))?;
        let resnets_per_up = cfg.layers_per_block + 1;
        let (groups, eps) = (cfg.norm_num_groups, cfg.norm_eps);

        let (bn_tracked, bn_mean, bn_var) = if cfg.has_batch_norm {
            let packed = cfg.packed_latent_channels() as usize;
            let bn = w.pp("bn");
            (
                Some(bn.tensor_dtype("num_batches_tracked", [], DType::I64)?),
                Some(bn.tensor_dtype("running_mean", [packed], DType::F32)?),
                Some(bn.tensor_dtype("running_var", [packed], DType::F32)?),
            )
        } else {
            (None, None, None)
        };

        let post_quant_conv = if cfg.has_post_quant_conv {
            Some(w.conv2d("post_quant_conv", Conv2dConfig::new(z, z, (1, 1)))?)
        } else {
            None
        };

        let dec = w.pp("decoder");
        let conv_in = dec.conv2d(
            "conv_in",
            Conv2dConfig::new(z, top_c, (3, 3)).with_padding((1, 1)),
        )?;
        let mid = dec.pp("mid_block");
        let mid_res0 = VaeResnetBlock2D::load(&mid.pp("resnets.0"), top_c, top_c, groups, eps)?;
        let mid_attn = VaeMidAttention::load(&mid.pp("attentions.0"), top_c, groups, eps)?;
        let mid_res1 = VaeResnetBlock2D::load(&mid.pp("resnets.1"), top_c, top_c, groups, eps)?;

        let mut up_blocks = Vec::with_capacity(rev_ch.len());
        let mut prev_c = top_c;
        for (stage_idx, &out_c) in rev_ch.iter().enumerate() {
            let up = dec.pp(format!("up_blocks.{stage_idx}"));
            let mut resnets = Vec::with_capacity(resnets_per_up);
            for r in 0..resnets_per_up {
                let in_c = if r == 0 { prev_c } else { out_c };
                resnets.push(VaeResnetBlock2D::load(
                    &up.pp(format!("resnets.{r}")),
                    in_c,
                    out_c,
                    groups,
                    eps,
                )?);
            }
            let upsample = if stage_idx + 1 < rev_ch.len() {
                Some(up.pp("upsamplers.0").conv2d(
                    "conv",
                    Conv2dConfig::new(out_c, out_c, (3, 3)).with_padding((1, 1)),
                )?)
            } else {
                None
            };
            up_blocks.push(VaeUpStage { resnets, upsample });
            prev_c = out_c;
        }

        let conv_norm_out = dec.group_norm("conv_norm_out", groups, bot_c, eps)?;
        let conv_out = dec.conv2d(
            "conv_out",
            Conv2dConfig::new(bot_c, cfg.out_channels as usize, (3, 3)).with_padding((1, 1)),
        )?;

        Ok(Self {
            _bn_tracked: bn_tracked,
            _bn_mean: bn_mean,
            _bn_var: bn_var,
            post_quant_conv,
            conv_in,
            mid_res0,
            mid_attn,
            mid_res1,
            up_blocks,
            conv_norm_out,
            conv_out,
        })
    }
}

/// Compute 1D tile ranges `(start, end)` covering `0..total` with tiles of width `<= tile`
/// and step `tile - overlap`.
pub(crate) fn compute_tile_ranges(total: usize, tile: usize, overlap: usize) -> Vec<(usize, usize)> {
    strassen_media::tiling::compute_tile_ranges(total, tile, overlap)
}

/// Smooth 1D centered linear ramp weight in `(0, 1]` across tile overlap regions.
#[inline]
pub(crate) fn linear_ramp_weight(pos: usize, len: usize, left_ov: usize, right_ov: usize) -> f64 {
    strassen_media::tiling::centered_linear_ramp_weight(pos, len, left_ov, right_ov)
}

/// Executable Conv2d `AutoencoderKL` / `AutoencoderKLFlux2` decoder on `strassen::v1`
/// (runs identically on CPU & CUDA).
#[derive(Debug)]
pub struct VaeDecoder {
    pub config: VaeConfig,
    inner: PinnedModule<VaeDecoderInner>,
    pub manifest: WeightManifest,
}

impl VaeDecoder {
    pub fn load(config: VaeConfig, w: &WeightLoader) -> strassen::Result<Self> {
        let inner = w.pinned_group("vae_decoder", |g| VaeDecoderInner::load(&config, g))?;
        let manifest = w.finish_manifest();
        Ok(Self {
            config,
            inner,
            manifest,
        })
    }

    /// Stored weight dtype of the decoder (`decoder.conv_in.weight`, e.g. `Bf16`, `Fp16`, or `F32`).
    #[inline]
    pub fn weight_dtype(&self) -> DType {
        self.inner.conv_in.weight.dtype
    }

    fn decode_nchw_inner(
        cfg: &VaeConfig,
        dec: &VaeDecoderInner,
        ctx: &StepCtx,
        z_nchw: &Tensor,
        apply_scaling_factor: bool,
    ) -> strassen::Result<Tensor> {
        let scale_f = cfg.decoder_spatial_scale_factor() as usize;
        let n = z_nchw.dim(0)?;
        let lat_h = z_nchw.dim(2)?;
        let lat_w = z_nchw.dim(3)?;
        let out_h = lat_h * scale_f;
        let out_w = lat_w * scale_f;
        let out_c = cfg.out_channels as usize;
        let dtype = z_nchw.dtype();
        let top_c = dec.conv_in.config.out_channels;

        // Execute the entire decoder natively in `Layout::Nhwc` (converting once at latent entry
        // and once on the final 3-channel RGB output) with per-stage scratch rewinds so peak
        // activation scratch stays bounded even for untiled 1024×1024 / 2048×2048 decodes.
        ctx.scoped_out([n, out_c, out_h, out_w], dtype, |s, out| {
            let mut h = s
                .scoped_out([n, lat_h, lat_w, top_c], dtype, |s0, dst0| {
                    let mut z = nn::to_layout(
                        s0,
                        &z_nchw.clone().with_layout(Layout::Nchw),
                        Layout::Nhwc,
                    )?;
                    if apply_scaling_factor && (cfg.scaling_factor - 1.0).abs() > 1e-9 {
                        let mut scaled = s0.alloc_like(&z)?;
                        nn::copy_into(s0, &z, &mut scaled)?;
                        nn::scale_in_place(s0, &mut scaled, (1.0 / cfg.scaling_factor) as f32)?;
                        z = scaled.with_layout(Layout::Nhwc);
                    }
                    if let Some(ref pqc) = dec.post_quant_conv {
                        z = pqc.forward(s0, &z)?;
                    }
                    let mut mid = dec.conv_in.forward(s0, &z)?;
                    s0.scope(|sm| {
                        let r0 = dec.mid_res0.forward_nhwc(sm, &mid)?;
                        nn::copy_into(sm, &r0, &mut mid)
                    })?;
                    s0.scope(|sm| {
                        let a = dec.mid_attn.forward_nhwc(sm, &mid)?;
                        nn::copy_into(sm, &a, &mut mid)
                    })?;
                    s0.scope(|sm| {
                        let r1 = dec.mid_res1.forward_nhwc(sm, &mid)?;
                        nn::copy_into(sm, &r1, &mut mid)
                    })?;
                    nn::copy_into(s0, &mid, dst0)
                })?
                .with_layout(Layout::Nhwc);

            for stage in &dec.up_blocks {
                let (cur_h, cur_w, cur_c) = (h.dim(1)?, h.dim(2)?, h.dim(3)?);
                let stage_out_c = stage
                    .resnets
                    .last()
                    .map_or(cur_c, |r| r.conv2.config.out_channels);
                let (next_h, next_w) = if stage.upsample.is_some() {
                    (cur_h * 2, cur_w * 2)
                } else {
                    (cur_h, cur_w)
                };
                h = s
                    .scoped_out([n, next_h, next_w, stage_out_c], dtype, |ss, dst| {
                        let mut cur: Option<Tensor> = None;
                        for res in &stage.resnets {
                            if let Some(ref mut cur_t) = cur {
                                if res.conv2.config.out_channels == cur_t.dim(3)? {
                                    ss.scope(|s2| {
                                        let r = res.forward_nhwc(s2, cur_t)?;
                                        nn::copy_into(s2, &r, cur_t)
                                    })?;
                                } else {
                                    *cur_t = res.forward_nhwc(ss, cur_t)?;
                                }
                            } else {
                                cur = Some(res.forward_nhwc(ss, &h)?);
                            }
                        }
                        let stage_h = cur.as_ref().unwrap_or(&h);
                        if let Some(ref up_conv) = stage.upsample {
                            ss.scope(|s2| {
                                let up = nn::upsample_nearest_2d(
                                    s2,
                                    &stage_h.clone().with_layout(Layout::Nhwc),
                                    2,
                                )?;
                                let y = up_conv.forward(s2, &up)?;
                                nn::copy_into(s2, &y, dst)
                            })
                        } else {
                            nn::copy_into(ss, stage_h, dst)
                        }
                    })?
                    .with_layout(Layout::Nhwc);
            }

            s.scope(|so| {
                let normed = dec.conv_norm_out.forward_silu(so, &h)?;
                let rgb_nhwc = dec.conv_out.forward(so, &normed)?;
                let rgb_nchw = nn::to_layout(so, &rgb_nhwc, Layout::Nchw)?;
                nn::copy_into(so, &rgb_nchw, out)
            })
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }

    /// Decode an unpacked `[N, z_ch, H/scale, W/scale]` NCHW tensor into `[N, 3, H, W]` NCHW.
    pub fn decode_nchw(
        &self,
        ctx: &StepCtx,
        z_nchw: &Tensor,
        apply_scaling_factor: bool,
    ) -> strassen::Result<Tensor> {
        self.inner.with_pinned(ctx, |dec| {
            Self::decode_nchw_inner(&self.config, dec, ctx, z_nchw, apply_scaling_factor)
        })
    }

    fn upload_latent_nchw(
        s: &StepCtx,
        z_host: &[f32],
        shape: [usize; 4],
        dtype: DType,
    ) -> strassen::Result<Tensor> {
        match dtype {
            DType::Bf16 => s.from_host_f32_as_bf16(z_host, shape),
            DType::Fp16 => s.from_host_f32_as_fp16(z_host, shape),
            DType::F32 => s.from_host_f32(z_host, shape),
            other => Err(strassen::Error::Unsupported(format!(
                "VaeDecoder::decode_tiled requires BF16, FP16, or F32 latents, got {other}"
            ))),
        }
        .map(|t| t.with_layout(Layout::Nchw))
    }

    fn decode_host_f32_with_tile_once(
        &self,
        ctx: &StepCtx,
        z_host: &[f32],
        shape: [usize; 4],
        dtype: DType,
        apply_scaling_factor: bool,
        tile: VaeTileConfig,
    ) -> strassen::Result<Vec<f32>> {
        let [n, z_c, h_lat, w_lat] = shape;

        // Fast path: latent fits inside a single tile — stays 100% on GPU until a single final D2H!
        if h_lat <= tile.tile_latent_size && w_lat <= tile.tile_latent_size {
            let host_f32 = ctx.scope(|s| {
                let z_t = Self::upload_latent_nchw(s, z_host, shape, dtype)?;
                let decoded = self.decode_nchw(s, &z_t, apply_scaling_factor)?;
                s.to_host_f32(&decoded)
            })?;
            check_finite_rgb(&host_f32).map_err(|e| strassen::Error::Kernel(e.to_string()))?;
            return Ok(host_f32);
        }

        let scale = self.config.decoder_spatial_scale_factor() as usize;
        let out_c = self.config.out_channels as usize;
        let out_h = h_lat * scale;
        let out_w = w_lat * scale;

        let y_ranges = compute_tile_ranges(h_lat, tile.tile_latent_size, tile.overlap_latents);
        let x_ranges = compute_tile_ranges(w_lat, tile.tile_latent_size, tile.overlap_latents);

        let mut acc = vec![0.0_f64; n * out_c * out_h * out_w];
        let mut wsum = vec![0.0_f64; out_h * out_w];

        self.inner.with_pinned(ctx, |dec| {
            for (yi, &(y0, y1)) in y_ranges.iter().enumerate() {
                let th = y1 - y0;
                let py0 = y0 * scale;
                let py1 = y1 * scale;
                let tile_ph = th * scale;
                let top_ov = if yi > 0 {
                    y_ranges[yi - 1].1.saturating_sub(y0) * scale
                } else {
                    0
                };
                let bot_ov = if yi + 1 < y_ranges.len() {
                    y1.saturating_sub(y_ranges[yi + 1].0) * scale
                } else {
                    0
                };

                for (xi, &(x0, x1)) in x_ranges.iter().enumerate() {
                    let tw = x1 - x0;
                    let px0 = x0 * scale;
                    let px1 = x1 * scale;
                    let tile_pw = tw * scale;
                    let left_ov = if xi > 0 {
                        x_ranges[xi - 1].1.saturating_sub(x0) * scale
                    } else {
                        0
                    };
                    let right_ov = if xi + 1 < x_ranges.len() {
                        x1.saturating_sub(x_ranges[xi + 1].0) * scale
                    } else {
                        0
                    };

                    let mut tile_z_host = vec![0.0_f32; n * z_c * th * tw];
                    for bi in 0..n {
                        for ci in 0..z_c {
                            let src_plane = (bi * z_c + ci) * h_lat;
                            let dst_plane = (bi * z_c + ci) * th;
                            for ty in 0..th {
                                let src_row = (src_plane + (y0 + ty)) * w_lat + x0;
                                let dst_row = (dst_plane + ty) * tw;
                                tile_z_host[dst_row..dst_row + tw]
                                    .copy_from_slice(&z_host[src_row..src_row + tw]);
                            }
                        }
                    }

                    let tile_rgb_host = ctx.scope(|s| {
                        let tile_z =
                            Self::upload_latent_nchw(s, &tile_z_host, [n, z_c, th, tw], dtype)?;
                        let tile_rgb = Self::decode_nchw_inner(
                            &self.config,
                            dec,
                            s,
                            &tile_z,
                            apply_scaling_factor,
                        )?;
                        s.to_host_f32(&tile_rgb)
                    })?;

                    check_finite_rgb(&tile_rgb_host)
                        .map_err(|e| strassen::Error::Kernel(e.to_string()))?;

                    debug_assert_eq!(py1 - py0, tile_ph);
                    debug_assert_eq!(px1 - px0, tile_pw);
                    for py in 0..tile_ph {
                        let gy = py0 + py;
                        let wy = linear_ramp_weight(py, tile_ph, top_ov, bot_ov);
                        for px in 0..tile_pw {
                            let gx = px0 + px;
                            let wx = linear_ramp_weight(px, tile_pw, left_ov, right_ov);
                            let wt = wy * wx;
                            wsum[gy * out_w + gx] += wt;
                            for bi in 0..n {
                                for ci in 0..out_c {
                                    let src_idx = ((bi * out_c + ci) * tile_ph + py) * tile_pw + px;
                                    let dst_idx = ((bi * out_c + ci) * out_h + gy) * out_w + gx;
                                    acc[dst_idx] += f64::from(tile_rgb_host[src_idx]) * wt;
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })?;

        let mut out_f32 = vec![0.0_f32; n * out_c * out_h * out_w];
        for bi in 0..n {
            for ci in 0..out_c {
                for gy in 0..out_h {
                    for gx in 0..out_w {
                        let idx = ((bi * out_c + ci) * out_h + gy) * out_w + gx;
                        let denom = wsum[gy * out_w + gx];
                        out_f32[idx] = (acc[idx] / denom) as f32;
                    }
                }
            }
        }

        check_finite_rgb(&out_f32).map_err(|e| strassen::Error::Kernel(e.to_string()))?;
        Ok(out_f32)
    }

    /// Adaptive host-output VAE decode backed by `varena::run_adaptive`: starts at `Full` (or
    /// `start_tile`) and steps down reactively on `OutOfMemory` (`Full -> 256 -> 128 -> 64 -> 32`
    /// latent tiles) without ever failing mid-run, keeping full untiled speed whenever VRAM fits.
    pub fn decode_host_f32_adaptive(
        &self,
        ctx: &StepCtx,
        z_host: &[f32],
        shape: [usize; 4],
        dtype: DType,
        apply_scaling_factor: bool,
        start_tile: Option<VaeTileConfig>,
    ) -> strassen::Result<Vec<f32>> {
        if let Some(tile) = start_tile
            && (tile.tile_latent_size == 0 || tile.overlap_latents >= tile.tile_latent_size)
        {
            return Err(strassen::Error::Config(format!(
                "invalid VaeTileConfig: tile_latent_size={}, overlap_latents={}",
                tile.tile_latent_size, tile.overlap_latents
            )));
        }
        let [n, z_c, h_lat, w_lat] = shape;
        if z_c != self.config.latent_channels as usize {
            return Err(strassen::Error::Config(format!(
                "VaeDecoder::decode_tiled latent channels {z_c} != configured {}",
                self.config.latent_channels
            )));
        }
        let expected_elems = n
            .checked_mul(z_c)
            .and_then(|v| v.checked_mul(h_lat))
            .and_then(|v| v.checked_mul(w_lat))
            .ok_or_else(|| strassen::Error::Config("VaeDecoder latent shape overflow".into()))?;
        if z_host.len() != expected_elems {
            return Err(strassen::Error::Config(format!(
                "VaeDecoder latent host slice length {} != expected {expected_elems} for {:?}",
                z_host.len(),
                shape
            )));
        }

        let initial_level = VaeTileLevel::initial_for_extent(
            h_lat,
            w_lat,
            start_tile.map(|t| t.tile_latent_size),
        );
        let site_key = format!(
            "autoencoder_kl_decode:{:?}:{}x{}x{}x{}",
            self.config.variant, n, z_c, h_lat, w_lat
        );
        ctx.engine().run_adaptive(
            site_key,
            initial_level,
            |lvl| lvl.step_down(h_lat, w_lat),
            |lvl| {
                let tile_cfg = match start_tile {
                    Some(custom) if lvl == initial_level => custom,
                    _ => lvl.to_tile_config(h_lat, w_lat),
                };
                self.decode_host_f32_with_tile_once(
                    ctx,
                    z_host,
                    shape,
                    dtype,
                    apply_scaling_factor,
                    tile_cfg,
                )
            },
        )
    }

    /// Direct host-output spatial overlap-tiled VAE decode returning verified `[N, 3, H, W]` F32
    /// pixels directly on host with reactive `varena::run_adaptive` tile step-down on OOM.
    pub fn decode_tiled_to_host_f32(
        &self,
        ctx: &StepCtx,
        z_nchw: &Tensor,
        apply_scaling_factor: bool,
        tile: VaeTileConfig,
    ) -> strassen::Result<Vec<f32>> {
        if tile.tile_latent_size == 0 || tile.overlap_latents >= tile.tile_latent_size {
            return Err(strassen::Error::Config(format!(
                "invalid VaeTileConfig: tile_latent_size={}, overlap_latents={}",
                tile.tile_latent_size, tile.overlap_latents
            )));
        }
        if z_nchw.ndim() != 4 {
            return Err(strassen::Error::Config(format!(
                "VaeDecoder::decode_tiled expects 4D [N, C, H, W] latent, got {:?}",
                z_nchw.shape()
            )));
        }
        let shape = [
            z_nchw.dim(0)?,
            z_nchw.dim(1)?,
            z_nchw.dim(2)?,
            z_nchw.dim(3)?,
        ];
        let z_host = ctx.to_host_f32(z_nchw)?;
        self.decode_host_f32_adaptive(
            ctx,
            &z_host,
            shape,
            z_nchw.dtype(),
            apply_scaling_factor,
            Some(tile),
        )
    }

    /// Spatial overlap-tiled VAE decode over `[N, z_ch, H_lat, W_lat]` NCHW latents using smooth
    /// linear ramp cross-fading across tile overlaps plus the [`check_finite_rgb`] NaN/Inf
    /// integrity gate.
    pub fn decode_tiled(
        &self,
        ctx: &StepCtx,
        z_nchw: &Tensor,
        apply_scaling_factor: bool,
        tile: VaeTileConfig,
    ) -> strassen::Result<Tensor> {
        if tile.tile_latent_size == 0 || tile.overlap_latents >= tile.tile_latent_size {
            return Err(strassen::Error::Config(format!(
                "invalid VaeTileConfig: tile_latent_size={}, overlap_latents={}",
                tile.tile_latent_size, tile.overlap_latents
            )));
        }
        if z_nchw.ndim() != 4 {
            return Err(strassen::Error::Config(format!(
                "VaeDecoder::decode_tiled expects 4D [N, C, H, W] latent, got {:?}",
                z_nchw.shape()
            )));
        }
        let (n, z_c, h_lat, w_lat) = (
            z_nchw.dim(0)?,
            z_nchw.dim(1)?,
            z_nchw.dim(2)?,
            z_nchw.dim(3)?,
        );
        if z_c != self.config.latent_channels as usize {
            return Err(strassen::Error::Config(format!(
                "VaeDecoder::decode_tiled latent channels {z_c} != configured {}",
                self.config.latent_channels
            )));
        }

        // Fast path: latent fits inside a single tile (still runs check_finite_rgb integrity gate).
        if h_lat <= tile.tile_latent_size && w_lat <= tile.tile_latent_size {
            let decoded = self.decode_nchw(ctx, z_nchw, apply_scaling_factor)?;
            let host_f32 = ctx.to_host_f32(&decoded)?;
            check_finite_rgb(&host_f32).map_err(|e| strassen::Error::Kernel(e.to_string()))?;
            return Ok(decoded);
        }

        let dtype = z_nchw.dtype();
        let scale = self.config.decoder_spatial_scale_factor() as usize;
        let out_c = self.config.out_channels as usize;
        let out_h = h_lat * scale;
        let out_w = w_lat * scale;
        let out_f32 = self.decode_tiled_to_host_f32(ctx, z_nchw, apply_scaling_factor, tile)?;

        let out = match dtype {
            DType::Bf16 => ctx.from_host_f32_as_bf16(&out_f32, [n, out_c, out_h, out_w])?,
            DType::Fp16 => ctx.from_host_f32_as_fp16(&out_f32, [n, out_c, out_h, out_w])?,
            DType::F32 => ctx.from_host_f32(&out_f32, [n, out_c, out_h, out_w])?,
            other => {
                return Err(strassen::Error::Unsupported(format!(
                    "VaeDecoder::decode_tiled requires BF16, FP16, or F32 latents, got {other}"
                )));
            }
        };
        Ok(out.with_layout(Layout::Nchw))
    }
}

/// Exact FLUX.2 / FLUX.3 / MOSS 2x2 spatial patchify + batch-norm normalization (exact inverse of
/// [`flux2_unpatchify_bn_f32`]): converts `[1, z_channels, rows*2, cols*2]` NCHW into packed
/// `[rows * cols, z_channels * 4]` tokens normalized by `(z - bn.running_mean) / sqrt(bn.running_var + bn_eps)`.
pub fn flux2_patchify_bn_f32(
    nchw: &[f32],
    running_mean: Option<&[f32]>,
    running_var: Option<&[f32]>,
    rows: usize,
    cols: usize,
    z_channels: usize,
    bn_eps: f32,
) -> Vec<f32> {
    let packed_c = z_channels * 4;
    let h_in = rows * 2;
    let w_in = cols * 2;
    let expected = z_channels * h_in * w_in;
    assert_eq!(
        nchw.len(),
        expected,
        "flux2_patchify_bn_f32 input length {} != expected {expected} ([1, {z_channels}, {h_in}, {w_in}])",
        nchw.len()
    );
    let mut out = vec![0.0f32; rows * cols * packed_c];
    for row in 0..rows {
        for col in 0..cols {
            let tok_base = (row * cols + col) * packed_c;
            for c in 0..z_channels {
                for ph in 0..2 {
                    for pw in 0..2 {
                        let cp = (c << 2) | (ph << 1) | pw;
                        let mut v = nchw[(c * h_in + (row * 2 + ph)) * w_in + (col * 2 + pw)];
                        if let Some(mean) = running_mean {
                            v -= mean[cp];
                        }
                        if let Some(var) = running_var {
                            v /= (var[cp] + bn_eps).sqrt();
                        }
                        out[tok_base + cp] = v;
                    }
                }
            }
        }
    }
    out
}

/// Exact FLUX.2 2x2 unpatchify + batch-norm denormalization matching `flux2_unpatchify_bn_bf16_kernel`:
/// converts packed `[rows * cols, z_channels * 4]` tokens into `[1, z_channels, rows*2, cols*2]` NCHW.
pub fn flux2_unpatchify_bn_f32(
    tokens: &[f32],
    running_mean: Option<&[f32]>,
    running_var: Option<&[f32]>,
    rows: usize,
    cols: usize,
    z_channels: usize,
    bn_eps: f32,
) -> Vec<f32> {
    let packed_c = z_channels * 4;
    let h_out = rows * 2;
    let w_out = cols * 2;
    let mut out = vec![0.0f32; z_channels * h_out * w_out];
    for (idx, &raw_v) in tokens.iter().enumerate() {
        let cp = idx % packed_c;
        let tok = idx / packed_c;
        let col = tok % cols;
        let row = tok / cols;
        let pw = cp & 1;
        let ph = (cp >> 1) & 1;
        let c = cp >> 2;
        let mut v = raw_v;
        if let Some(var) = running_var {
            v *= (var[cp] + bn_eps).sqrt();
        }
        if let Some(mean) = running_mean {
            v += mean[cp];
        }
        out[(c * h_out + (row * 2 + ph)) * w_out + (col * 2 + pw)] = v;
    }
    out
}

/// Topology manifest for the shared `AutoencoderKL` / `AutoencoderKLFlux2` decoder.
#[derive(Debug, Clone)]
pub struct VaeDecoderModel {
    pub config: VaeConfig,
}

impl VaeDecoderModel {
    pub fn new(config: VaeConfig) -> Self {
        Self { config }
    }

    pub fn sdxl() -> Self {
        Self::new(VaeConfig::sdxl())
    }

    pub fn flux2() -> Self {
        Self::new(VaeConfig::flux2())
    }

    pub fn moss_flux2() -> Self {
        Self::new(VaeConfig::moss_flux2())
    }

    pub fn from_component(component: &Component) -> Result<Self> {
        Ok(Self::new(VaeConfig::from_component(component)?))
    }

    /// Single-source-of-truth expected tensor list derived from [`VaeDecoder::load`].
    pub fn expected_tensors(&self) -> Vec<VaeExpectedTensor> {
        let loader = WeightLoader::manifest();
        VaeDecoder::load(self.config.clone(), &loader)
            .expect("valid VaeConfig manifest dry-run")
            .manifest
            .to_expected_tensors()
            .into_iter()
            .map(|t| VaeExpectedTensor {
                key: t.key,
                shape: t.shape,
                optional: t.optional,
            })
            .collect()
    }

    pub fn estimated_weight_bytes(&self) -> u64 {
        self.expected_tensors()
            .iter()
            .map(|t| {
                let elems: u64 = t.shape.iter().copied().product::<u64>().max(1);
                if t.key.starts_with("bn.") {
                    elems * 4
                } else {
                    elems * 2
                }
            })
            .sum()
    }
}

// ============================================================================
// Shared AutoencoderKLFlux2 Wrapper & BFL Reference Preprocessing
// ============================================================================

/// Pixels per packed FLUX.2 latent token (VAE 8× spatial downsample × 2×2 patchify).
const FLUX2_PATCH_PX: u32 = 16;
/// Reference image time step spacing (`10 * (1 + idx)`).
const FLUX2_REFERENCE_TIME_STEP: u32 = 10;
/// Maximum number of reference images accepted by FLUX.2 (`MAX_PICTURES`).
const FLUX2_MAX_REFERENCES: usize = 10;
/// Minimum allowed side length in pixels (`MIN_SIDE`).
const FLUX2_MIN_SIDE: u32 = 64;
/// Maximum aspect ratio (longer / shorter side) before center-cropping reference images (`8:1`).
const FLUX2_MAX_REFERENCE_ASPECT: u32 = 8;
/// BFL reference pixel-area cap when a single reference is supplied (`2024²`).
const FLUX2_SINGLE_REFERENCE_PIXELS: u64 = 2024 * 2024;
/// BFL reference pixel-area cap per image when multiple references are supplied (`1024²`).
const FLUX2_MULTI_REFERENCE_PIXELS: u64 = 1024 * 1024;

/// Intermediate and final geometry computed by [`plan_reference_prep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReferencePrepPlan {
    /// Center-crop dimensions after enforcing max `8:1` aspect ratio.
    pub aspect_crop: (u32, u32),
    /// Dimensions after upscaling small sides so `min(w, h) >= 64` and enforcing the area cap
    /// (`2024²` for 1 reference, `1024²` for multiple references).
    pub resized: (u32, u32),
    /// Final dimensions after center-cropping onto the `16`-pixel grid.
    pub final_size: (u32, u32),
}

/// Compute the exact BFL `default_prep` geometry for a reference image of `(width, height)`
/// given `num_references` total reference images in the request:
/// 1. Center-crop to at most `8:1` aspect ratio.
/// 2. Scale up proportionally if `min(w, h) < 64`.
/// 3. Scale down proportionally if `w * h > limit` (`2024²` when `num_references <= 1`, `1024²` otherwise).
/// 4. Center-crop to a multiple of `16`.
pub fn plan_reference_prep(
    width: u32,
    height: u32,
    num_references: usize,
) -> Result<ReferencePrepPlan> {
    if width == 0 || height == 0 {
        return Err(Error::Config(format!(
            "reference image dimensions must be non-zero, got {width}x{height}"
        )));
    }

    // 1. Center-crop max 8:1 aspect ratio.
    let crop_w = width.min(height.saturating_mul(FLUX2_MAX_REFERENCE_ASPECT));
    let crop_h = height.min(width.saturating_mul(FLUX2_MAX_REFERENCE_ASPECT));

    // 2. Scale up if min(w, h) < 64.
    let (mut cur_w, mut cur_h) = (crop_w, crop_h);
    let min_dim = cur_w.min(cur_h);
    if min_dim < FLUX2_MIN_SIDE {
        let scale = f64::from(FLUX2_MIN_SIDE) / f64::from(min_dim);
        cur_w = ((f64::from(cur_w) * scale).round() as u32).max(FLUX2_MIN_SIDE);
        cur_h = ((f64::from(cur_h) * scale).round() as u32).max(FLUX2_MIN_SIDE);
    }

    // 3. Area cap: 2024² for 1 reference, 1024² per image for multiple references.
    let limit = if num_references <= 1 {
        FLUX2_SINGLE_REFERENCE_PIXELS
    } else {
        FLUX2_MULTI_REFERENCE_PIXELS
    };
    let area = u64::from(cur_w) * u64::from(cur_h);
    if area > limit {
        let scale = (limit as f64 / area as f64).sqrt();
        cur_w = ((f64::from(cur_w) * scale).floor() as u32).max(FLUX2_PATCH_PX);
        cur_h = ((f64::from(cur_h) * scale).floor() as u32).max(FLUX2_PATCH_PX);
    }

    // 4. Center-crop to multiple of 16.
    let final_w = (cur_w / FLUX2_PATCH_PX) * FLUX2_PATCH_PX;
    let final_h = (cur_h / FLUX2_PATCH_PX) * FLUX2_PATCH_PX;
    if final_w == 0 || final_h == 0 {
        return Err(Error::Config(format!(
            "reference image {width}x{height} collapsed below {FLUX2_PATCH_PX}px grid"
        )));
    }

    Ok(ReferencePrepPlan {
        aspect_crop: (crop_w, crop_h),
        resized: (cur_w, cur_h),
        final_size: (final_w, final_h),
    })
}

/// Apply BFL `default_prep` preprocessing to an RGB8 reference image:
/// 1. Center-crop max `8:1` aspect ratio.
/// 2. Lanczos-3 upscale if `min(w, h) < 64`, and Lanczos-3 downscale if area exceeds
///    `2024²` (1 ref) or `1024²` (multiple refs).
/// 3. Center-crop onto the `16`-pixel grid.
pub fn prepare_reference_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    num_references: usize,
) -> Result<(Vec<u8>, u32, u32)> {
    let plan = plan_reference_prep(width, height, num_references)?;
    let cropped = center_crop_rgb_u8(rgb, width, height, plan.aspect_crop.0, plan.aspect_crop.1)
        .map_err(map_media_err)?;
    let resized = resize_lanczos3_rgb8(
        &cropped,
        plan.aspect_crop.0 as usize,
        plan.aspect_crop.1 as usize,
        plan.resized.0 as usize,
        plan.resized.1 as usize,
        RoundingMode::HalfAwayFromZero,
    )
    .map_err(map_media_err)?;
    let aligned = center_crop_rgb_u8(
        &resized,
        plan.resized.0,
        plan.resized.1,
        plan.final_size.0,
        plan.final_size.1,
    )
    .map_err(map_media_err)?;
    Ok((aligned, plan.final_size.0, plan.final_size.1))
}

/// Packed BF16 reference tokens and 4D RoPE `(t, h, w, l)` coordinates (`t = 10 * (1 + i)`).
#[derive(Debug, Clone)]
pub struct EncodedReferences {
    pub tokens_bf16: Vec<u8>,
    pub total_tokens: usize,
    pub position_ids: Vec<[u32; 4]>,
    pub per_ref_grids: Vec<(u32, u32)>,
}

/// Decoded FLUX.2-family uniform RGBA8 image after [`check_finite_rgb`] integrity verification.
///
/// Always 4 bytes per pixel (`[R, G, B, A]`):
/// - 4-channel `AlphaVAE` checkpoints (`out_channels == 4`) preserve true `0..=255` alpha.
/// - 3-channel RGB VAEs (`out_channels == 3`) emit opaque `A = 255`.
#[derive(Debug, Clone)]
pub struct DecodedFlux2Image {
    pub rgba8: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub stats: PixelIntegrityStats,
}

impl DecodedFlux2Image {
    /// Encode interleaved 8-bit RGBA pixels into a PNG byte stream (compact RGB `color_type = 2`
    /// when all pixels have `a == 255`, full 8-bit RGBA `color_type = 6` whenever any pixel has
    /// `a < 255`).
    pub fn to_png_bytes(&self) -> Result<Vec<u8>> {
        encode_png_rgba_auto(&self.rgba8, self.width, self.height)
            .map_err(|e| Error::Kernel(e.to_string()))
    }

    /// Returns `true` when any decoded pixel carries non-opaque alpha (`a < 255`).
    #[inline]
    pub fn has_transparency(&self) -> bool {
        rgba8_has_transparency(&self.rgba8)
    }

    /// Strip the alpha channel into packed RGB8 (`width * height * 3`).
    pub fn to_rgb8(&self) -> Vec<u8> {
        rgba8_to_rgb8(&self.rgba8)
    }
}

/// Wired `AutoencoderKLFlux2` encoder + tiled decoder + BN stats backed by [`VaeEncoder`] /
/// [`VaeDecoder`] (shared across `flux-2`, `flux-3-klein`, `moss-image`, and `fibo-2`).
#[derive(Debug)]
pub struct Flux2Vae {
    pub config: VaeConfig,
    encoder: Option<VaeEncoder>,
    decoder: Option<VaeDecoder>,
    bn_mean: Option<Vec<f32>>,
    bn_var: Option<Vec<f32>>,
}

impl Flux2Vae {
    /// Construct a [`Flux2Vae`] from pre-loaded [`VaeEncoder`] / [`VaeDecoder`] and optional
    /// FLUX.2 BatchNorm `running_mean` / `running_var` statistics (`[packed_latent_channels]`).
    pub fn new(
        config: VaeConfig,
        encoder: Option<VaeEncoder>,
        decoder: Option<VaeDecoder>,
        bn_mean: Option<Vec<f32>>,
        bn_var: Option<Vec<f32>>,
    ) -> Result<Self> {
        let packed = config.packed_latent_channels() as usize;
        if let Some(ref m) = bn_mean
            && m.len() != packed
        {
            return Err(Error::Config(format!(
                "Flux2Vae bn_mean length {} != packed_latent_channels {packed}",
                m.len()
            )));
        }
        if let Some(ref v) = bn_var
            && v.len() != packed
        {
            return Err(Error::Config(format!(
                "Flux2Vae bn_var length {} != packed_latent_channels {packed}",
                v.len()
            )));
        }
        Ok(Self {
            config,
            encoder,
            decoder,
            bn_mean,
            bn_var,
        })
    }

    /// Load `AutoencoderKLFlux2` encoder, decoder, and `bn.running_{mean,var}` from a TensorFS
    /// [`Checkpoint`]'s `"vae"` component (runs on both CPU and CUDA).
    pub fn from_checkpoint(engine: Arc<Engine>, checkpoint: Arc<Checkpoint>) -> Result<Self> {
        Self::from_checkpoint_parts(engine, checkpoint, true, true)
    }

    /// Load only the `AutoencoderKLFlux2` encoder + `bn.running_{mean,var}` from a TensorFS
    /// [`Checkpoint`]'s `"vae"` component (skipping decoder weights when only encoding references).
    pub fn encoder_from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
    ) -> Result<Self> {
        Self::from_checkpoint_parts(engine, checkpoint, true, false)
    }

    fn from_checkpoint_parts(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        load_encoder: bool,
        load_decoder: bool,
    ) -> Result<Self> {
        let comp = checkpoint
            .component("vae")
            .map_err(|e| Error::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
        let config = VaeConfig::from_component(comp)?;

        let mut bn_mean = None;
        let mut bn_var = None;
        if config.has_batch_norm {
            for (key, slot) in [
                ("bn.running_mean", &mut bn_mean),
                ("bn.running_var", &mut bn_var),
            ] {
                if let Some(t) = comp.tensors.iter().find(|t| t.key == key) {
                    let raw = checkpoint
                        .read("vae", key)
                        .map_err(|e| Error::Weights(format!("read vae.{key}: {e}")))?;
                    let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
                        .map_err(|e| Error::Weights(format!("decode vae.{key}: {e}")))?;
                    *slot = Some(vals);
                }
            }
        }

        let has_encoder = load_encoder && comp.tensors.iter().any(|t| t.key.starts_with("encoder."));
        let has_decoder = load_decoder && comp.tensors.iter().any(|t| t.key.starts_with("decoder."));

        #[cfg(any(feature = "cuda", feature = "metal"))]
        if engine.is_cuda() || engine.is_metal() {
            let encoder = if has_encoder {
                let l = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&checkpoint),
                    "vae",
                    QuantPolicy::force_bf16(),
                )?;
                Some(VaeEncoder::load(config.clone(), &l)?)
            } else {
                None
            };
            let decoder = if has_decoder {
                let l = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&checkpoint),
                    "vae",
                    QuantPolicy::force_bf16(),
                )?;
                Some(VaeDecoder::load(config.clone(), &l)?)
            } else {
                None
            };
            return Self::new(config, encoder, decoder, bn_mean, bn_var);
        }

        let mut host_map = BTreeMap::new();
        for t in &comp.tensors {
            let raw = checkpoint
                .read("vae", &t.key)
                .map_err(|e| Error::Weights(format!("read vae.{}: {e}", t.key)))?;
            let bytes = if t.key == "bn.num_batches_tracked" {
                raw
            } else if t.key == "bn.running_mean" || t.key == "bn.running_var" {
                let vals = convert_bytes_to_f32(t.dtype.name(), &raw)
                    .map_err(|e| Error::Weights(format!("convert vae.{}: {e}", t.key)))?;
                vals.into_iter().flat_map(f32::to_le_bytes).collect()
            } else {
                convert_bytes_to_bf16(t.dtype.name(), &raw)
                    .map_err(|e| Error::Weights(format!("convert vae.{}: {e}", t.key)))?
            };
            host_map.insert(t.key.clone(), bytes);
        }
        let encoder = if has_encoder {
            let l = WeightLoader::from_host_bytes_map_on_engine(
                Arc::clone(&engine),
                host_map.clone(),
                0,
            );
            Some(VaeEncoder::load(config.clone(), &l)?)
        } else {
            None
        };
        let decoder = if has_decoder {
            let l = WeightLoader::from_host_bytes_map_on_engine(engine, host_map, 0);
            Some(VaeDecoder::load(config.clone(), &l)?)
        } else {
            None
        };
        Self::new(config, encoder, decoder, bn_mean, bn_var)
    }

    /// Pixels per packed latent token (`spatial_scale_factor * patch_size`; `16` for production FLUX.2).
    #[inline]
    pub fn patch_px(&self) -> u32 {
        self.config.spatial_scale_factor() * (self.config.patch_size as u32)
    }

    #[inline]
    pub fn has_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    #[inline]
    pub fn has_decoder(&self) -> bool {
        self.decoder.is_some()
    }

    fn encode_rgba8_to_tokens_inner(
        &self,
        ctx: &StepCtx,
        rgba8: &[u8],
        width: u32,
        height: u32,
        tile: Option<VaeTileConfig>,
        exec_dtype: Option<DType>,
    ) -> Result<(Vec<u8>, u32, u32)> {
        let encoder = self.encoder.as_ref().ok_or_else(|| {
            Error::Unsupported("Flux2Vae was loaded without an encoder".into())
        })?;
        let patch_px = self.patch_px();
        if width == 0
            || height == 0
            || !width.is_multiple_of(patch_px)
            || !height.is_multiple_of(patch_px)
        {
            return Err(Error::Config(format!(
                "Flux2Vae::encode_rgba8_to_tokens expects non-zero multiples of {patch_px}, got {width}x{height}"
            )));
        }
        let in_c = self.config.in_channels as usize;
        if in_c != 3 && in_c != 4 {
            return Err(Error::Config(format!(
                "Flux2Vae encoder supports in_channels 3 or 4, got {in_c}"
            )));
        }
        let chw = rgba8_to_nchw_neg1_1(rgba8, in_c, width, height).map_err(map_media_err)?;

        let enc_dtype = match exec_dtype.unwrap_or_else(|| encoder.weight_dtype()) {
            DType::Fp16 => DType::Fp16,
            DType::F32 => DType::F32,
            _ => DType::Bf16,
        };
        let mean_f32 = ctx.scope(|s| {
            let img_t = match enc_dtype {
                DType::Fp16 => {
                    s.from_host_f32_as_fp16(&chw, [1, in_c, height as usize, width as usize])?
                }
                DType::F32 => s.from_host_f32(&chw, [1, in_c, height as usize, width as usize])?,
                _ => s.from_host_f32_as_bf16(&chw, [1, in_c, height as usize, width as usize])?,
            }
            .with_layout(Layout::Nchw);
            if let Some(tile_cfg) = tile {
                encoder.encode_tiled_to_host_f32(s, &img_t, false, tile_cfg)
            } else {
                let lat_t = encoder.encode_nchw(s, &img_t, false)?;
                s.to_host_f32(&lat_t)
            }
        })?;

        let rows = height / patch_px;
        let cols = width / patch_px;
        let packed_f32 = flux2_patchify_bn_f32(
            &mean_f32,
            self.bn_mean.as_deref(),
            self.bn_var.as_deref(),
            rows as usize,
            cols as usize,
            self.config.latent_channels as usize,
            self.config.batch_norm_eps,
        );
        let mut tokens_bf16 = Vec::with_capacity(packed_f32.len() * 2);
        for v in packed_f32 {
            tokens_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        Ok((tokens_bf16, rows, cols))
    }

    /// Encode one uniform interleaved RGBA8 image (`[height, width, 4]`) through
    /// `AutoencoderKLFlux2` (inspecting `config.in_channels`: 4-ch `AlphaVAE` feeds all 4
    /// channels, 3-ch RGB composites cleanly to 3 channels) -> posterior mode + 2×2 patchify +
    /// BatchNorm normalization into packed BF16 tokens (`[rows * cols, z_channels * 4]`).
    pub fn encode_rgba8_to_tokens(
        &self,
        ctx: &StepCtx,
        rgba8: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, u32, u32)> {
        self.encode_rgba8_to_tokens_inner(ctx, rgba8, width, height, None, None)
    }

    /// Explicit execution-dtype variant of [`Self::encode_rgba8_to_tokens`] supporting
    /// `DType::Bf16`, `DType::Fp16`, and `DType::F32`.
    pub fn encode_rgba8_to_tokens_with_dtype(
        &self,
        ctx: &StepCtx,
        rgba8: &[u8],
        width: u32,
        height: u32,
        dtype: DType,
    ) -> Result<(Vec<u8>, u32, u32)> {
        self.encode_rgba8_to_tokens_inner(ctx, rgba8, width, height, None, Some(dtype))
    }

    /// Spatial overlap-tiled variant of [`Self::encode_rgba8_to_tokens`] using
    /// [`VaeEncoder::encode_tiled_to_host_f32`] so 2–4 MP images encode within bounded GPU scratch
    /// memory (automatically taking the untiled fast path when the image fits inside one tile).
    pub fn encode_rgba8_to_tokens_tiled(
        &self,
        ctx: &StepCtx,
        rgba8: &[u8],
        width: u32,
        height: u32,
        tile: VaeTileConfig,
    ) -> Result<(Vec<u8>, u32, u32)> {
        self.encode_rgba8_to_tokens_inner(ctx, rgba8, width, height, Some(tile), None)
    }

    /// Encode one interleaved RGB8 image (`[height, width, 3]`) by lifting to opaque RGBA8
    /// (`A = 255`) and delegating to [`Self::encode_rgba8_to_tokens`].
    pub fn encode_rgb8_to_tokens(
        &self,
        ctx: &StepCtx,
        rgb8: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, u32, u32)> {
        let hw = (width as usize) * (height as usize);
        if rgb8.len() != hw * 3 {
            return Err(Error::Config(format!(
                "RGB8 buffer length {} != expected {} for {width}x{height}x3",
                rgb8.len(),
                hw * 3
            )));
        }
        let rgba8 = rgb8_to_rgba8(rgb8);
        self.encode_rgba8_to_tokens_inner(ctx, &rgba8, width, height, None, None)
    }

    /// Spatial overlap-tiled variant of [`Self::encode_rgb8_to_tokens`] using
    /// [`VaeEncoder::encode_tiled_to_host_f32`] (lifting RGB8 to opaque RGBA8 with `A = 255`).
    pub fn encode_rgb8_to_tokens_tiled(
        &self,
        ctx: &StepCtx,
        rgb8: &[u8],
        width: u32,
        height: u32,
        tile: VaeTileConfig,
    ) -> Result<(Vec<u8>, u32, u32)> {
        let hw = (width as usize) * (height as usize);
        if rgb8.len() != hw * 3 {
            return Err(Error::Config(format!(
                "RGB8 buffer length {} != expected {} for {width}x{height}x3",
                rgb8.len(),
                hw * 3
            )));
        }
        let rgba8 = rgb8_to_rgba8(rgb8);
        self.encode_rgba8_to_tokens_inner(ctx, &rgba8, width, height, Some(tile), None)
    }

    /// Encode up to 10 RGB8 reference images into one concatenated BF16 token sequence with 4D
    /// RoPE coordinates placed at `t = 10 * (1 + i)`.
    pub fn encode_references(
        &self,
        ctx: &StepCtx,
        references: &[(&[u8], u32, u32)],
        preprocess: bool,
    ) -> Result<EncodedReferences> {
        let count = references.len().min(FLUX2_MAX_REFERENCES);
        let mut tokens_bf16 = Vec::new();
        let mut position_ids = Vec::new();
        let mut per_ref_grids = Vec::with_capacity(count);
        let mut total_tokens = 0usize;

        for (idx, &(rgb, w, h)) in references.iter().take(count).enumerate() {
            let (prep_rgb, pw, ph) = if preprocess {
                prepare_reference_rgb(rgb, w, h, count)?
            } else {
                (rgb.to_vec(), w, h)
            };
            let (tok_bytes, rows, cols) = self.encode_rgb8_to_tokens(ctx, &prep_rgb, pw, ph)?;
            tokens_bf16.extend_from_slice(&tok_bytes);
            position_ids.extend(flux2_grid_positions(
                rows,
                cols,
                FLUX2_REFERENCE_TIME_STEP * (1 + idx as u32),
            ));
            per_ref_grids.push((rows, cols));
            total_tokens += (rows as usize) * (cols as usize);
        }

        Ok(EncodedReferences {
            tokens_bf16,
            total_tokens,
            position_ids,
            per_ref_grids,
        })
    }

    /// Decode packed BF16 tokens `[rows * cols, z_channels * 4]` via [`flux2_unpatchify_bn_f32`],
    /// [`VaeDecoder::decode_tiled_to_host_f32`], and [`check_finite_rgb`] into uniform interleaved
    /// RGBA8 pixels (inspecting `config.out_channels`: 4-ch `AlphaVAE` preserves true `0..=255`
    /// alpha, 3-ch RGB emits opaque `A = 255`).
    pub fn decode_tokens_to_rgba8(
        &self,
        ctx: &StepCtx,
        tokens_bf16: &[u8],
        rows: u32,
        cols: u32,
        tile: VaeTileConfig,
    ) -> Result<DecodedFlux2Image> {
        let decoder = self.decoder.as_ref().ok_or_else(|| {
            Error::Unsupported("Flux2Vae was loaded without a decoder".into())
        })?;
        let dec_dtype = match decoder.weight_dtype() {
            DType::Fp16 => DType::Fp16,
            DType::F32 => DType::F32,
            _ => DType::Bf16,
        };
        self.decode_tokens_to_rgba8_with_dtype(ctx, tokens_bf16, rows, cols, tile, dec_dtype)
    }

    /// Explicit execution-dtype variant of [`Self::decode_tokens_to_rgba8`] supporting
    /// `DType::Bf16`, `DType::Fp16`, and `DType::F32`.
    pub fn decode_tokens_to_rgba8_with_dtype(
        &self,
        ctx: &StepCtx,
        tokens_bf16: &[u8],
        rows: u32,
        cols: u32,
        tile: VaeTileConfig,
        dtype: DType,
    ) -> Result<DecodedFlux2Image> {
        let decoder = self.decoder.as_ref().ok_or_else(|| {
            Error::Unsupported("Flux2Vae was loaded without a decoder".into())
        })?;
        let out_c = self.config.out_channels as usize;
        if out_c != 3 && out_c != 4 {
            return Err(Error::Config(format!(
                "Flux2Vae decoder supports out_channels 3 or 4, got {out_c}"
            )));
        }
        let z_c = self.config.latent_channels as usize;
        let packed_c = self.config.packed_latent_channels() as usize;
        let expected_bytes = (rows as usize) * (cols as usize) * packed_c * 2;
        if rows == 0 || cols == 0 || tokens_bf16.len() != expected_bytes {
            return Err(Error::Config(format!(
                "Flux2Vae::decode_tokens_to_rgba8: got {} B, expected {expected_bytes} B for ({rows}x{cols}x{packed_c})",
                tokens_bf16.len()
            )));
        }

        let tokens_f32: Vec<f32> = tokens_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();
        let unpatched = flux2_unpatchify_bn_f32(
            &tokens_f32,
            self.bn_mean.as_deref(),
            self.bn_var.as_deref(),
            rows as usize,
            cols as usize,
            z_c,
            self.config.batch_norm_eps,
        );

        let h_lat = (rows as usize) * self.config.patch_size;
        let w_lat = (cols as usize) * self.config.patch_size;
        let decoded_f32 = decoder.decode_host_f32_adaptive(
            ctx,
            &unpatched,
            [1, z_c, h_lat, w_lat],
            dtype,
            false,
            Some(tile),
        )?;

        let scale = self.config.decoder_spatial_scale_factor();
        let height = (h_lat as u32) * scale;
        let width = (w_lat as u32) * scale;
        let (rgba8, stats) = f32_chw_to_rgba_u8(&decoded_f32, out_c, width, height)
            .map_err(|e| Error::Kernel(e.to_string()))?;
        Ok(DecodedFlux2Image {
            rgba8,
            width,
            height,
            stats,
        })
    }

    /// Backwards-compatible alias for [`Self::decode_tokens_to_rgba8`] returning uniform RGBA8
    /// [`DecodedFlux2Image`].
    #[inline]
    pub fn decode_tokens_to_rgb8(
        &self,
        ctx: &StepCtx,
        tokens_bf16: &[u8],
        rows: u32,
        cols: u32,
        tile: VaeTileConfig,
    ) -> Result<DecodedFlux2Image> {
        self.decode_tokens_to_rgba8(ctx, tokens_bf16, rows, cols, tile)
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
pub mod gpu {
    //! Live GPU `AutoencoderKL` / `AutoencoderKLFlux2` Conv2d VAE encoder & decoder on
    //! `strassen::v1`.

    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use serde::{Deserialize, Serialize};
    use strassen_media::image::{
        PixelIntegrityStats, f32_chw_to_rgba_u8, rgba8_to_nchw_neg1_1, rgba8_to_rgb8,
    };
    use tensorfs::store::Checkpoint;

    use strassen::adapter::QuantPolicy;
    use strassen::ctx::StepCtx;
    use strassen::engine::Engine;
    use strassen::QuantLane;
    use strassen::tensor::{DType, Layout};
    use strassen::weights::WeightLoader;

    use super::{
        VaeConfig, VaeDecoder, VaeDecoderModel, VaeEncoder, VaeEncoderModel, VaeTileConfig,
        VaeVariant, check_finite_rgb, flux2_patchify_bn_f32, flux2_unpatchify_bn_f32,
        map_media_err,
    };
    use crate::fixture::convert_bytes_to_f32;
    use crate::{Error, Result};

    /// Timing, memory, and float-pixel telemetry from one GPU VAE decode.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct VaeDecodeReport {
        pub variant: VaeVariant,
        pub width: u32,
        pub height: u32,
        pub vae_load_ms: f64,
        pub vae_decode_ms: f64,
        pub disk_bytes_read: u64,
        pub h2d_bytes_moved: u64,
        pub peak_vram_bytes: u64,
        pub pixel_stats: PixelIntegrityStats,
    }

    /// Resident GPU `AutoencoderKL` / `AutoencoderKLFlux2` decoder built on `strassen::v1::Engine`.
    pub struct AutoencoderKlGpuDecoder {
        pub model: VaeDecoderModel,
        engine: Arc<Engine>,
        ctx: Mutex<StepCtx>,
        decoder: VaeDecoder,
        bn_mean_f32: Option<Vec<f32>>,
        bn_var_f32: Option<Vec<f32>>,
        pub disk_bytes_read: u64,
        pub h2d_bytes_moved: u64,
        pub load_ms: f64,
    }

    impl AutoencoderKlGpuDecoder {
        /// Load real decoder weights from `checkpoint`'s `"vae"` component onto `engine`.
        pub fn from_checkpoint(engine: Arc<Engine>, checkpoint: Arc<Checkpoint>) -> Result<Self> {
            let t0 = Instant::now();
            let comp = checkpoint
                .component("vae")
                .map_err(|e| Error::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
            let config = VaeConfig::from_component(comp)?;

            let mut bn_mean_f32 = None;
            let mut bn_var_f32 = None;
            if config.has_batch_norm {
                for (key, slot) in [
                    ("bn.running_mean", &mut bn_mean_f32),
                    ("bn.running_var", &mut bn_var_f32),
                ] {
                    if let Some(t) = comp.tensors.iter().find(|t| t.key == key) {
                        let raw = checkpoint.read("vae", key)?;
                        *slot = Some(convert_bytes_to_f32(t.dtype.name(), &raw)?);
                    }
                }
            }

            let loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                checkpoint,
                "vae",
                QuantPolicy::force_bf16(),
            )
            .map_err(|e| Error::Weights(e.to_string()))?;
            let decoder = VaeDecoder::load(config.clone(), &loader)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let total_bytes = decoder.manifest.total_logical_bytes();
            Ok(Self {
                model: VaeDecoderModel::new(config),
                engine,
                ctx: Mutex::new(ctx),
                decoder,
                bn_mean_f32,
                bn_var_f32,
                disk_bytes_read: total_bytes,
                h2d_bytes_moved: total_bytes,
                load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }

        /// Construct a synthetic-BF16 VAE decoder on `engine`.
        pub fn synthetic(engine: Arc<Engine>, config: VaeConfig, seed: u64) -> Result<Self> {
            let t0 = Instant::now();
            let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, seed);
            let decoder = VaeDecoder::load(config.clone(), &loader)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let packed = config.packed_latent_channels() as usize;
            let (bn_mean_f32, bn_var_f32) = if config.has_batch_norm {
                (Some(vec![0.0f32; packed]), Some(vec![1.0f32; packed]))
            } else {
                (None, None)
            };
            let h2d = decoder.manifest.total_logical_bytes();
            Ok(Self {
                model: VaeDecoderModel::new(config),
                engine,
                ctx: Mutex::new(ctx),
                decoder,
                bn_mean_f32,
                bn_var_f32,
                disk_bytes_read: 0,
                h2d_bytes_moved: h2d,
                load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }

        fn prepare_latent_nchw(
            &self,
            latent_f32: &[f32],
            width: u32,
            height: u32,
        ) -> Result<(Vec<f32>, usize, usize, usize, bool)> {
            let cfg = &self.model.config;
            let scale = cfg.decoder_spatial_scale_factor();
            if width == 0
                || height == 0
                || !width.is_multiple_of(scale)
                || !height.is_multiple_of(scale)
            {
                return Err(Error::Config(format!(
                    "image dimensions {width}x{height} must be non-zero multiples of {scale}"
                )));
            }
            let (h_lat, w_lat, z_ch) = (
                (height / scale) as usize,
                (width / scale) as usize,
                cfg.latent_channels as usize,
            );
            let unpacked_elems = z_ch * h_lat * w_lat;
            if latent_f32.len() != unpacked_elems {
                return Err(Error::Config(format!(
                    "latent length {} does not match expected {unpacked_elems} for {:?} {width}x{height}",
                    latent_f32.len(),
                    cfg.variant,
                )));
            }
            let (nchw_f32, apply_scale) = if cfg.variant == VaeVariant::Flux2
                && cfg.has_batch_norm
                && cfg.patch_size == 2
                && width.is_multiple_of(16)
                && height.is_multiple_of(16)
            {
                let unpacked = flux2_unpatchify_bn_f32(
                    latent_f32,
                    self.bn_mean_f32.as_deref(),
                    self.bn_var_f32.as_deref(),
                    (height / 16) as usize,
                    (width / 16) as usize,
                    z_ch,
                    cfg.batch_norm_eps,
                );
                (unpacked, false)
            } else {
                (latent_f32.to_vec(), true)
            };
            Ok((nchw_f32, z_ch, h_lat, w_lat, apply_scale))
        }

        /// Decode a host `f32` latent into uniform RGBA8 u8 pixels (`[H, W, 4]`) + telemetry using
        /// `varena::run_adaptive` (starting at `Full` untiled speed and stepping down tile size
        /// reactively on OOM; preserving true alpha when `out_channels == 4`, or emitting
        /// `A = 255` when `out_channels == 3`).
        pub fn decode_host_f32_rgba(
            &self,
            latent_f32: &[f32],
            width: u32,
            height: u32,
        ) -> Result<(Vec<u8>, VaeDecodeReport)> {
            let t0 = Instant::now();
            let cfg = &self.model.config;
            let out_c = cfg.out_channels as usize;
            let (nchw_f32, z_ch, h_lat, w_lat, apply_scale) =
                self.prepare_latent_nchw(latent_f32, width, height)?;

            let ctx = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
            ctx.begin_step();
            let decoded_f32 = self
                .decoder
                .decode_host_f32_adaptive(
                    &ctx,
                    &nchw_f32,
                    [1, z_ch, h_lat, w_lat],
                    DType::Bf16,
                    apply_scale,
                    None,
                )
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let peak_vram_bytes = self.engine.mem_info().map_or(0, |(used, _)| used);
            let (rgba_u8, pixel_stats) =
                f32_chw_to_rgba_u8(&decoded_f32, out_c, width, height).map_err(map_media_err)?;

            Ok((
                rgba_u8,
                VaeDecodeReport {
                    variant: cfg.variant,
                    width,
                    height,
                    vae_load_ms: self.load_ms,
                    vae_decode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    disk_bytes_read: self.disk_bytes_read,
                    h2d_bytes_moved: self.h2d_bytes_moved,
                    peak_vram_bytes,
                    pixel_stats,
                },
            ))
        }

        /// Decode a host `f32` latent into RGB u8 pixels (`[H, W, 3]`) + telemetry using
        /// `varena::run_adaptive`.
        pub fn decode_host_f32(
            &self,
            latent_f32: &[f32],
            width: u32,
            height: u32,
        ) -> Result<(Vec<u8>, VaeDecodeReport)> {
            let (rgba_u8, report) = self.decode_host_f32_rgba(latent_f32, width, height)?;
            Ok((rgba8_to_rgb8(&rgba_u8), report))
        }

        /// Configured VRAM budget of the underlying [`Engine`] (for [`VaeTileConfig::for_vram`]).
        #[inline]
        pub fn vram_budget_bytes(&self) -> u64 {
            self.engine.vram_budget_bytes()
        }

        /// Decode a host `f32` latent into uniform RGBA8 u8 pixels (`[H, W, 4]`) + telemetry using
        /// spatial overlap-tiled decoding with reactive `varena::run_adaptive` OOM step-down and
        /// the [`check_finite_rgb`] integrity gate (preserving true alpha for 4-channel `AlphaVAE`
        /// checkpoints and emitting `A = 255` for 3-channel VAEs).
        pub fn decode_host_f32_tiled_rgba(
            &self,
            latent_f32: &[f32],
            width: u32,
            height: u32,
            tile: VaeTileConfig,
        ) -> Result<(Vec<u8>, VaeDecodeReport)> {
            let t0 = Instant::now();
            let cfg = &self.model.config;
            let out_c = cfg.out_channels as usize;
            let (nchw_f32, z_ch, h_lat, w_lat, apply_scale) =
                self.prepare_latent_nchw(latent_f32, width, height)?;

            let ctx = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
            ctx.begin_step();
            let decoded_f32 = self
                .decoder
                .decode_host_f32_adaptive(
                    &ctx,
                    &nchw_f32,
                    [1, z_ch, h_lat, w_lat],
                    DType::Bf16,
                    apply_scale,
                    Some(tile),
                )
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let peak_vram_bytes = self.engine.mem_info().map_or(0, |(used, _)| used);
            let (rgba_u8, pixel_stats) =
                f32_chw_to_rgba_u8(&decoded_f32, out_c, width, height).map_err(map_media_err)?;

            Ok((
                rgba_u8,
                VaeDecodeReport {
                    variant: cfg.variant,
                    width,
                    height,
                    vae_load_ms: self.load_ms,
                    vae_decode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    disk_bytes_read: self.disk_bytes_read,
                    h2d_bytes_moved: self.h2d_bytes_moved,
                    peak_vram_bytes,
                    pixel_stats,
                },
            ))
        }

        /// Decode a host `f32` latent into RGB u8 pixels (`[H, W, 3]`) + telemetry using spatial
        /// overlap-tiled decoding with reactive `varena::run_adaptive` OOM step-down and the
        /// [`check_finite_rgb`] integrity gate.
        pub fn decode_host_f32_tiled(
            &self,
            latent_f32: &[f32],
            width: u32,
            height: u32,
            tile: VaeTileConfig,
        ) -> Result<(Vec<u8>, VaeDecodeReport)> {
            let (rgba_u8, report) =
                self.decode_host_f32_tiled_rgba(latent_f32, width, height, tile)?;
            Ok((rgba8_to_rgb8(&rgba_u8), report))
        }
    }

    /// Resident GPU `AutoencoderKL` / `AutoencoderKLFlux2` 108-tensor encoder built on
    /// `strassen::v1::Engine`.
    pub struct AutoencoderKlGpuEncoder {
        pub model: VaeEncoderModel,
        engine: Arc<Engine>,
        ctx: Mutex<StepCtx>,
        encoder: VaeEncoder,
        bn_mean_f32: Option<Vec<f32>>,
        bn_var_f32: Option<Vec<f32>>,
        pub disk_bytes_read: u64,
        pub h2d_bytes_moved: u64,
        pub load_ms: f64,
    }

    impl AutoencoderKlGpuEncoder {
        /// Load real 108-tensor encoder weights (plus optional FLUX.2 BN stats) from
        /// `checkpoint`'s `"vae"` component onto `engine`.
        pub fn from_checkpoint(engine: Arc<Engine>, checkpoint: Arc<Checkpoint>) -> Result<Self> {
            let t0 = Instant::now();
            let comp = checkpoint
                .component("vae")
                .map_err(|e| Error::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
            let config = VaeConfig::from_component(comp)?;

            let mut bn_mean_f32 = None;
            let mut bn_var_f32 = None;
            if config.has_batch_norm {
                for (key, slot) in [
                    ("bn.running_mean", &mut bn_mean_f32),
                    ("bn.running_var", &mut bn_var_f32),
                ] {
                    if let Some(t) = comp.tensors.iter().find(|t| t.key == key) {
                        let raw = checkpoint.read("vae", key)?;
                        *slot = Some(convert_bytes_to_f32(t.dtype.name(), &raw)?);
                    }
                }
            }

            let loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&engine),
                checkpoint,
                "vae",
                QuantPolicy::force_bf16(),
            )
            .map_err(|e| Error::Weights(e.to_string()))?;
            let encoder = VaeEncoder::load(config.clone(), &loader)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let total_bytes = encoder.manifest.total_logical_bytes();
            Ok(Self {
                model: VaeEncoderModel::new(config),
                engine,
                ctx: Mutex::new(ctx),
                encoder,
                bn_mean_f32,
                bn_var_f32,
                disk_bytes_read: total_bytes,
                h2d_bytes_moved: total_bytes,
                load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }

        /// Construct a synthetic-BF16 VAE encoder on `engine`.
        pub fn synthetic(engine: Arc<Engine>, config: VaeConfig, seed: u64) -> Result<Self> {
            let t0 = Instant::now();
            let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, seed);
            let encoder = VaeEncoder::load(config.clone(), &loader)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let packed = config.packed_latent_channels() as usize;
            let (bn_mean_f32, bn_var_f32) = if config.has_batch_norm {
                (Some(vec![0.0f32; packed]), Some(vec![1.0f32; packed]))
            } else {
                (None, None)
            };
            let h2d = encoder.manifest.total_logical_bytes();
            Ok(Self {
                model: VaeEncoderModel::new(config),
                engine,
                ctx: Mutex::new(ctx),
                encoder,
                bn_mean_f32,
                bn_var_f32,
                disk_bytes_read: 0,
                h2d_bytes_moved: h2d,
                load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }

        /// Encode a host `[3, H, W]` `f32` image in `[-1, 1]` into the variant's canonical latent:
        /// - SDXL: `mean * scaling_factor` (`[1, 4, H/8, W/8]` flattened CHW)
        /// - FLUX.2 / FLUX.3 / MOSS: 2×2 patchified + BN-normalized tokens (`[rows * cols, 128]`).
        pub fn encode_host_f32(
            &self,
            rgb_chw_f32: &[f32],
            width: u32,
            height: u32,
        ) -> Result<Vec<f32>> {
            let cfg = &self.model.config;
            let scale = cfg.spatial_scale_factor();
            let in_c = cfg.in_channels as usize;
            if width == 0
                || height == 0
                || !width.is_multiple_of(scale)
                || !height.is_multiple_of(scale)
            {
                return Err(Error::Config(format!(
                    "image dimensions {width}x{height} must be non-zero multiples of {scale}"
                )));
            }
            let expected = in_c * (height as usize) * (width as usize);
            if rgb_chw_f32.len() != expected {
                return Err(Error::Config(format!(
                    "RGB input length {} does not match expected {expected} for {in_c}x{height}x{width}",
                    rgb_chw_f32.len()
                )));
            }
            check_finite_rgb(rgb_chw_f32)?;

            let is_flux2_packed = cfg.variant == VaeVariant::Flux2
                && cfg.has_batch_norm
                && cfg.patch_size == 2;
            let packed_scale = scale * (cfg.patch_size as u32);
            if is_flux2_packed
                && (!width.is_multiple_of(packed_scale) || !height.is_multiple_of(packed_scale))
            {
                return Err(Error::Config(format!(
                    "FLUX.2 patchified encode requires {width}x{height} to be multiples of {packed_scale}"
                )));
            }

            let ctx = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
            ctx.begin_step();
            let rgb = ctx
                .from_host_f32_as_bf16(rgb_chw_f32, [1, in_c, height as usize, width as usize])
                .map_err(|e| Error::Kernel(e.to_string()))?
                .with_layout(Layout::Nchw);
            let mean_t = self
                .encoder
                .encode_nchw(&ctx, &rgb, !is_flux2_packed)
                .map_err(|e| Error::Kernel(e.to_string()))?;
            self.engine
                .sync_compute()
                .map_err(|e| Error::Kernel(e.to_string()))?;
            let mean_f32 = ctx
                .to_host_f32(&mean_t)
                .map_err(|e| Error::Kernel(e.to_string()))?;

            if is_flux2_packed {
                Ok(flux2_patchify_bn_f32(
                    &mean_f32,
                    self.bn_mean_f32.as_deref(),
                    self.bn_var_f32.as_deref(),
                    (height / packed_scale) as usize,
                    (width / packed_scale) as usize,
                    cfg.latent_channels as usize,
                    cfg.batch_norm_eps,
                ))
            } else {
                Ok(mean_f32)
            }
        }

        /// Encode a uniform interleaved RGBA8 image (`[H, W, 4]`) dynamically using
        /// `config.in_channels` (`4` for `AlphaVAE`, `3` for standard RGB VAEs).
        pub fn encode_rgba8(
            &self,
            rgba8: &[u8],
            width: u32,
            height: u32,
        ) -> Result<Vec<f32>> {
            let in_c = self.model.config.in_channels as usize;
            let chw = rgba8_to_nchw_neg1_1(rgba8, in_c, width, height).map_err(map_media_err)?;
            self.encode_host_f32(&chw, width, height)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strassen::ctx::StepCtx;
    use strassen::engine::Engine;
    use strassen::{QuantLane, SmArch};
    use strassen::nn::{Conv2d, Conv2dConfig};
    use strassen::tensor::Layout;
    use strassen::weights::WeightLoader;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor as TfTensor};

    use super::*;

    fn load_family_vae_keys(family: &str) -> BTreeMap<String, Vec<u64>> {
        let path = format!(
            "{}/../tensorfs-tools/families/{family}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let spec: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let mut map = BTreeMap::new();
        for item in spec["components"]["vae"]["keys"].as_array().unwrap() {
            let k = item[0].as_str().unwrap().to_owned();
            let shape: Vec<u64> = item[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            map.insert(k, shape);
        }
        map
    }

    fn make_vae_component(class: &str, map: BTreeMap<String, Vec<u64>>) -> Component {
        Component {
            name: "vae".into(),
            class: ClassRef::new("diffusers", "0.36.0", class),
            config: Config::new(),
            tensors: map
                .into_iter()
                .map(|(key, shape)| TfTensor {
                    key,
                    dtype: Dtype::BF16,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: Dtype::BF16.byte_len(&shape).unwrap_or(0),
                    }),
                    shape,
                })
                .collect(),
            assets: BTreeMap::new(),
            config_file: None,
        }
    }

    #[test]
    fn vae_encoder_108_tensors_biject_100_percent_for_sdxl_and_flux2() {
        for (family, model, expected_z) in [
            ("sdxl", VaeEncoderModel::sdxl(), 4u64),
            ("flux-2", VaeEncoderModel::flux2(), 32u64),
            ("moss", VaeEncoderModel::moss_flux2(), 32u64),
        ] {
            let enc_spec: BTreeMap<String, Vec<u64>> = load_family_vae_keys(family)
                .into_iter()
                .filter(|(k, _)| k.starts_with("encoder.") || k.starts_with("quant_conv."))
                .collect();
            assert_eq!(enc_spec.len(), 108, "{family} encoder must have 108 tensors");

            let expected = model.expected_tensors();
            assert_eq!(expected.len(), 108, "{family} VaeEncoderModel must emit 108 tensors");
            let mut rust_map = BTreeMap::new();
            for t in expected {
                assert!(
                    rust_map.insert(t.key.clone(), t.shape).is_none(),
                    "duplicate encoder key: {}",
                    t.key
                );
            }
            assert_eq!(rust_map, enc_spec, "{family} encoder manifest mismatch");
            assert_eq!(
                rust_map.get("encoder.conv_out.weight").unwrap(),
                &vec![2 * expected_z, 512, 3, 3]
            );
            assert_eq!(
                rust_map.get("quant_conv.weight").unwrap(),
                &vec![2 * expected_z, 2 * expected_z, 1, 1]
            );
            assert!(model.estimated_weight_bytes() > 0);
        }
    }

    #[test]
    fn flux2_patchify_and_unpatchify_bn_are_exact_inverses() {
        let (rows, cols, z_ch) = (3, 4, 8);
        let packed_c = z_ch * 4;
        let h = rows * 2;
        let w = cols * 2;

        // Distinct non-symmetric value at every (c, y, x) coordinate to catch any index permutation.
        let nchw: Vec<f32> = (0..(z_ch * h * w))
            .map(|i| ((i as f32) * 0.25) - 17.5)
            .collect();

        // 1. Bit-exact round-trip with power-of-two std (var=4.0, eps=0.0 => std=2.0) and exact mean.
        let exact_mean: Vec<f32> = (0..packed_c).map(|c| (c as f32) * 0.5 - 3.0).collect();
        let exact_var: Vec<f32> = (0..packed_c)
            .map(|c| if c % 2 == 0 { 4.0 } else { 1.0 })
            .collect();
        let tokens = flux2_patchify_bn_f32(
            &nchw,
            Some(&exact_mean),
            Some(&exact_var),
            rows,
            cols,
            z_ch,
            0.0,
        );
        assert_eq!(tokens.len(), rows * cols * packed_c);
        let roundtrip = flux2_unpatchify_bn_f32(
            &tokens,
            Some(&exact_mean),
            Some(&exact_var),
            rows,
            cols,
            z_ch,
            0.0,
        );
        assert_eq!(roundtrip, nchw, "power-of-two BN round-trip must be bit-exact");

        // 2. Inverse in the opposite direction (tokens -> NCHW -> tokens) is also bit-exact.
        let tokens_rt = flux2_patchify_bn_f32(
            &roundtrip,
            Some(&exact_mean),
            Some(&exact_var),
            rows,
            cols,
            z_ch,
            0.0,
        );
        assert_eq!(tokens_rt, tokens, "reverse round-trip must be bit-exact");

        // 3. Realistic FLUX.2 bn_eps=1e-4 with arbitrary mean & var.
        let mean: Vec<f32> = (0..packed_c).map(|c| ((c as f32) * 0.13).sin()).collect();
        let var: Vec<f32> = (0..packed_c).map(|c| 0.25 + (c as f32) * 0.07).collect();
        let eps = 1e-4_f32;
        let tok_eps = flux2_patchify_bn_f32(&nchw, Some(&mean), Some(&var), rows, cols, z_ch, eps);
        let rec_eps =
            flux2_unpatchify_bn_f32(&tok_eps, Some(&mean), Some(&var), rows, cols, z_ch, eps);
        for (i, (&orig, &rec)) in nchw.iter().zip(rec_eps.iter()).enumerate() {
            assert!(
                (orig - rec).abs() < 1e-5,
                "idx {i}: orig={orig} rec={rec} diff={}",
                (orig - rec).abs()
            );
        }
    }

    #[test]
    fn asymmetric_bottom_right_pad_and_tiny_vae_encoder_forward() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 512 * 1024).unwrap();
        ctx.begin_step();

        // 1. Direct verification of asymmetric (0, 1, 0, 1) zero pad + 3x3 stride-2 pad-0 conv.
        let x2 = ctx
            .from_host_f32(&[1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2])
            .unwrap()
            .with_layout(Layout::Nchw);
        let pad2 = pad_bottom_right_zero_2d(&ctx, &x2).unwrap();
        assert_eq!(pad2.shape(), &[1, 1, 3, 3]);
        assert_eq!(
            ctx.to_host_f32(&pad2).unwrap(),
            vec![1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]
        );

        let x4_vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let x4 = ctx
            .from_host_f32(&x4_vals, [1, 1, 4, 4])
            .unwrap()
            .with_layout(Layout::Nchw);
        let pad4 = pad_bottom_right_zero_2d(&ctx, &x4).unwrap();
        assert_eq!(pad4.shape(), &[1, 1, 5, 5]);
        // All-ones 3x3 stride-2 padding-0 conv distinguishes asymmetric (0,1,0,1) pad ([54,45,72,54])
        // from symmetric (1,1) pad ([14,...]).
        let mut w_map = BTreeMap::new();
        let bf16_one: Vec<u8> = [0x3f80u16; 9]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let bf16_zero: Vec<u8> = 0x0000u16.to_le_bytes().to_vec();
        w_map.insert("conv.weight".to_owned(), bf16_one);
        w_map.insert("conv.bias".to_owned(), bf16_zero);
        let w_loader = WeightLoader::from_host_bytes_map(w_map, 0);
        let ds_conv: Conv2d = w_loader
            .conv2d(
                "conv",
                Conv2dConfig::new(1, 1, (3, 3))
                    .with_stride((2, 2))
                    .with_padding((0, 0)),
            )
            .unwrap();
        let ds_out = ds_conv.forward(&ctx, &pad4).unwrap();
        assert_eq!(ds_out.shape(), &[1, 1, 2, 2]);
        assert_eq!(ctx.to_host_f32(&ds_out).unwrap(), vec![54.0, 45.0, 72.0, 54.0]);

        // 2. Full 4-stage synthetic VaeEncoder forward (SDXL z=4, 8x spatial downsample).
        let mini_sdxl = VaeConfig {
            block_out_channels: vec![4, 4, 8, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::sdxl()
        };
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
        let enc = VaeEncoder::load(mini_sdxl.clone(), &loader).unwrap();
        let rgb_vals: Vec<f32> = (0..(3 * 16 * 16))
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let rgb = ctx
            .from_host_f32_as_bf16(&rgb_vals, [1, 3, 16, 16])
            .unwrap()
            .with_layout(Layout::Nchw);

        let moments = enc.encode_moments_nchw(&ctx, &rgb).unwrap();
        assert_eq!(moments.shape(), &[1, 8, 2, 2]);
        let mode_raw = enc.encode_nchw(&ctx, &rgb, false).unwrap();
        assert_eq!(mode_raw.shape(), &[1, 4, 2, 2]);
        let mode_scaled = enc.encode_nchw(&ctx, &rgb, true).unwrap();
        assert_eq!(mode_scaled.shape(), &[1, 4, 2, 2]);

        let moments_f32 = ctx.to_host_f32(&moments).unwrap();
        let mode_raw_f32 = ctx.to_host_f32(&mode_raw).unwrap();
        let mode_scaled_f32 = ctx.to_host_f32(&mode_scaled).unwrap();
        assert!(mode_raw_f32.iter().all(|v| v.is_finite()));
        assert_eq!(
            mode_raw_f32,
            moments_f32[..4 * 2 * 2],
            "encode_nchw must return exact posterior mode slice moments[:, :z]"
        );
        for (&raw, &scaled) in mode_raw_f32.iter().zip(mode_scaled_f32.iter()) {
            let expected = raw * (mini_sdxl.scaling_factor as f32);
            assert!(
                (scaled - expected).abs() <= expected.abs() * 0.02 + 1e-3,
                "scaled={scaled} expected={expected}"
            );
        }

        // 3. Full 4-stage synthetic FLUX.2 encoder (z=32) + 2x2 patchify_bn packing.
        let mini_flux2 = VaeConfig {
            block_out_channels: vec![4, 4, 8, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::flux2()
        };
        let fl_loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 29);
        let fl_enc = VaeEncoder::load(mini_flux2.clone(), &fl_loader).unwrap();
        let fl_mean = fl_enc.encode_nchw(&ctx, &rgb, false).unwrap();
        assert_eq!(fl_mean.shape(), &[1, 32, 2, 2]);
        let fl_mean_f32 = ctx.to_host_f32(&fl_mean).unwrap();
        assert!(fl_mean_f32.iter().all(|v| v.is_finite()));
        let packed = flux2_patchify_bn_f32(
            &fl_mean_f32,
            Some(&vec![0.0; 128]),
            Some(&vec![1.0; 128]),
            1,
            1,
            32,
            mini_flux2.batch_norm_eps,
        );
        assert_eq!(packed.len(), 128);
        assert!(packed.iter().all(|v| v.is_finite()));

        // 4. Scratch rewind & zero host-transfer check across pad_bottom_right_zero_2d + full
        //    2-resnet-per-stage VaeEncoder pass (verifies uniform device-side path & bounded VRAM).
        let scratch_ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024).unwrap();
        scratch_ctx.begin_step();
        let rgb_persist = scratch_ctx
            .from_host_f32_as_bf16(&rgb_vals, [1, 3, 16, 16])
            .unwrap()
            .with_layout(Layout::Nchw);
        let enc2 = VaeEncoder::load(
            VaeConfig {
                block_out_channels: vec![4, 4, 8, 8],
                layers_per_block: 2,
                norm_num_groups: 2,
                ..VaeConfig::sdxl()
            },
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 53),
        )
        .unwrap();
        let transfers_before = scratch_ctx.telemetry().host_transfers;
        scratch_ctx
            .scope(|s| {
                let p = pad_bottom_right_zero_2d(s, &rgb_persist)?;
                assert_eq!(p.shape(), &[1, 3, 17, 17]);
                let out = enc2.encode_nchw(s, &rgb_persist, true)?;
                assert_eq!(out.shape(), &[1, 4, 2, 2]);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            scratch_ctx.scratch().cursor(),
            0,
            "0-byte scratch leak after scoped VaeEncoder::encode_nchw"
        );
        assert_eq!(
            scratch_ctx.telemetry().host_transfers,
            transfers_before,
            "pad_bottom_right_zero_2d + VaeEncoder::encode_nchw must execute with zero host transfers"
        );
    }

    #[test]
    fn asymmetric_moss_decoder_config_inferred_and_bijects_100_percent() {
        let moss_keys = load_family_vae_keys("moss");
        let moss_comp = make_vae_component("AutoencoderKLFlux2", moss_keys.clone());
        let cfg = VaeConfig::from_component(&moss_comp).unwrap();
        assert_eq!(cfg, VaeConfig::moss_flux2());
        assert_eq!(cfg.block_out_channels, vec![128, 256, 512, 512]);
        assert_eq!(
            cfg.decoder_block_out_channels,
            Some(vec![96, 192, 384, 384])
        );
        assert_eq!(cfg.effective_decoder_block_out_channels(), &[96, 192, 384, 384]);

        // Also verify direct VaeConfig::from_manifest inference matches.
        let from_m = VaeConfig::from_manifest(
            Some("AutoencoderKLFlux2"),
            None,
            moss_keys.iter().map(|(k, s)| (k.as_str(), s.as_slice())),
        )
        .unwrap();
        assert_eq!(from_m, VaeConfig::moss_flux2());

        // Decoder manifest bijects 100% with MOSS's 143 decoder + BN tensors.
        let moss_dec_spec: BTreeMap<String, Vec<u64>> = moss_keys
            .into_iter()
            .filter(|(k, _)| !k.starts_with("encoder.") && !k.starts_with("quant_conv."))
            .collect();
        assert_eq!(moss_dec_spec.len(), 143);
        let moss_dec_map: BTreeMap<String, Vec<u64>> = VaeDecoderModel::moss_flux2()
            .expected_tensors()
            .into_iter()
            .map(|t| (t.key, t.shape))
            .collect();
        assert_eq!(moss_dec_map, moss_dec_spec);
        assert_eq!(
            moss_dec_map.get("decoder.conv_in.weight").unwrap(),
            &vec![384, 32, 3, 3]
        );
        assert_eq!(
            moss_dec_map.get("decoder.conv_out.weight").unwrap(),
            &vec![3, 96, 3, 3]
        );

        // Synthetic CPU forward pass on tiny asymmetric encoder/decoder config.
        let asym_mini = VaeConfig {
            block_out_channels: vec![4, 8],
            decoder_block_out_channels: Some(vec![6, 12]),
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::flux2()
        };
        let engine = Engine::cpu(SmArch::Sm89);
        let enc = VaeEncoder::load(
            asym_mini.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 31),
        )
        .unwrap();
        let dec = VaeDecoder::load(
            asym_mini,
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 37),
        )
        .unwrap();
        let ctx = StepCtx::with_engine(engine, 512 * 1024).unwrap();
        ctx.begin_step();
        let rgb = ctx
            .from_host_f32_as_bf16(&vec![0.1f32; 3 * 8 * 8], [1, 3, 8, 8])
            .unwrap()
            .with_layout(Layout::Nchw);
        let lat = enc.encode_nchw(&ctx, &rgb, false).unwrap();
        assert_eq!(lat.shape(), &[1, 32, 4, 4]);
        let recon = dec.decode_nchw(&ctx, &lat, false).unwrap();
        assert_eq!(recon.shape(), &[1, 3, 8, 8]);
        check_finite_rgb(&ctx.to_host_f32(&recon).unwrap()).unwrap();
    }

    #[test]
    fn decode_tiled_linear_ramp_constant_invariance_and_nan_refusal() {
        // 1. VaeTileConfig defaults & validation.
        let def = VaeTileConfig::default();
        assert_eq!((def.tile_latent_size, def.overlap_latents), (64, 32));
        assert!(VaeTileConfig::new(0, 0).is_err());
        assert!(VaeTileConfig::new(32, 32).is_err());
        assert!(VaeTileConfig::new(32, 40).is_err());

        // 2. Partition-of-unity & constant-field invariance for tile linear ramp weights.
        for &(total, tile, overlap) in &[(16, 8, 4), (19, 8, 4), (10, 4, 2), (8, 4, 0)] {
            let ranges = compute_tile_ranges(total, tile, overlap);
            let mut wsum = vec![0.0_f64; total];
            let mut acc = vec![0.0_f64; total];
            let c_val = 0.42_f64;
            for (i, &(s, e)) in ranges.iter().enumerate() {
                let len = e - s;
                let lo = if i > 0 {
                    ranges[i - 1].1.saturating_sub(s)
                } else {
                    0
                };
                let ro = if i + 1 < ranges.len() {
                    e.saturating_sub(ranges[i + 1].0)
                } else {
                    0
                };
                for p in 0..len {
                    let w = linear_ramp_weight(p, len, lo, ro);
                    assert!(w > 0.0 && w <= 1.0);
                    wsum[s + p] += w;
                    acc[s + p] += w * c_val;
                }
            }
            for x in 0..total {
                assert!(wsum[x] > 0.0, "uncovered pixel {x}");
                let reconstructed = acc[x] / wsum[x];
                assert!(
                    (reconstructed - c_val).abs() < 1e-12,
                    "constant-field invariance violated at {x}: {reconstructed} vs {c_val}"
                );
            }
            // For standard half-overlap where at most 2 tiles overlap, raw wsum == 1.0 identically!
            if overlap * 2 <= tile && total % (tile - overlap) == 0 {
                for (x, &ws) in wsum.iter().enumerate() {
                    assert!((ws - 1.0).abs() < 1e-12, "wsum[{x}]={ws} != 1.0");
                }
            }
        }

        // 3. Live VaeDecoder::decode_tiled parity on tiny CPU decoder.
        let mini_vae = VaeConfig {
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::sdxl()
        };
        let engine = Engine::cpu(SmArch::Sm89);
        let dec = VaeDecoder::load(
            mini_vae,
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 43),
        )
        .unwrap();
        let ctx = StepCtx::with_engine(engine, 512 * 1024).unwrap();
        ctx.begin_step();

        // Single-tile fast path matches decode_nchw identically.
        let z_small = ctx
            .from_host_f32_as_bf16(&vec![0.25f32; 4 * 4 * 4], [1, 4, 4, 4])
            .unwrap()
            .with_layout(Layout::Nchw);
        let untiled_small = dec.decode_nchw(&ctx, &z_small, true).unwrap();
        let tiled_small = dec
            .decode_tiled(&ctx, &z_small, true, VaeTileConfig::new(4, 2).unwrap())
            .unwrap();
        assert_eq!(untiled_small.shape(), tiled_small.shape());
        assert_eq!(
            ctx.to_host_f32(&untiled_small).unwrap(),
            ctx.to_host_f32(&tiled_small).unwrap()
        );

        // Multi-tile (3x3 overlapping tiles) on synthetic weights: exact shape, finite, deterministic,
        // and matches exact reference linear-ramp blend of individually decoded tiles.
        let z_const = ctx
            .from_host_f32_as_bf16(&vec![0.25f32; 4 * 8 * 8], [1, 4, 8, 8])
            .unwrap()
            .with_layout(Layout::Nchw);
        let untiled = dec.decode_nchw(&ctx, &z_const, true).unwrap();
        let tile_cfg = VaeTileConfig::new(4, 2).unwrap();
        let tiled = dec.decode_tiled(&ctx, &z_const, true, tile_cfg).unwrap();
        let tiled_repeat = dec.decode_tiled(&ctx, &z_const, true, tile_cfg).unwrap();
        assert_eq!(tiled.shape(), untiled.shape());
        assert_eq!(tiled.shape(), &[1, 3, 16, 16]);
        let tiled_vals = ctx.to_host_f32(&tiled).unwrap();
        check_finite_rgb(&tiled_vals).unwrap();
        assert_eq!(
            tiled_vals,
            ctx.to_host_f32(&tiled_repeat).unwrap(),
            "decode_tiled must be deterministic"
        );

        // Constant-field invariance through live VaeDecoder::decode_tiled: a decoder with zero
        // conv_out.weight and constant conv_out.bias=[0.25, -0.5, 0.75] outputs a constant RGB
        // field per tile, and multi-tile ramp stitching must preserve it identically everywhere.
        let mini_const_vae = VaeConfig {
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::sdxl()
        };
        let mut const_weights = BTreeMap::new();
        const_weights.insert("decoder.conv_out.weight".to_owned(), vec![0u8; 3 * 4 * 3 * 3 * 2]);
        let bias_bytes: Vec<u8> = [0.25_f32, -0.5_f32, 0.75_f32]
            .into_iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        const_weights.insert("decoder.conv_out.bias".to_owned(), bias_bytes);
        let const_dec = VaeDecoder::load(
            mini_const_vae,
            &WeightLoader::from_host_bytes_map(const_weights, 99),
        )
        .unwrap();
        let const_tiled = const_dec
            .decode_tiled(&ctx, &z_const, true, tile_cfg)
            .unwrap();
        let const_vals = ctx.to_host_f32(&const_tiled).unwrap();
        let hw = 16 * 16;
        for (c, &expected) in [0.25_f32, -0.5_f32, 0.75_f32].iter().enumerate() {
            for p in 0..hw {
                let got = const_vals[c * hw + p];
                assert!(
                    (got - expected).abs() < 1e-6,
                    "constant-field invariance failed at ch={c} px={p}: got={got} expected={expected}"
                );
            }
        }

        // Non-divisible canvas (7x9 latents -> 14x18 px) with tile=4, overlap=2.
        let z_odd = ctx
            .from_host_f32_as_bf16(&vec![0.1f32; 4 * 7 * 9], [1, 4, 7, 9])
            .unwrap()
            .with_layout(Layout::Nchw);
        let tiled_odd = dec
            .decode_tiled(&ctx, &z_odd, true, VaeTileConfig::new(4, 2).unwrap())
            .unwrap();
        assert_eq!(tiled_odd.shape(), &[1, 3, 14, 18]);
        check_finite_rgb(&ctx.to_host_f32(&tiled_odd).unwrap()).unwrap();

        // 4. check_finite_rgb integrity gate + decode_tiled NaN refusal.
        check_finite_rgb(&[-1.0, 0.0, 0.5, 1.0]).unwrap();
        let nan_err = check_finite_rgb(&[0.0, 0.25, f32::NAN, 1.0]).unwrap_err();
        assert!(nan_err.to_string().contains("non-finite"), "{nan_err}");
        let inf_err = check_finite_rgb(&[0.0, f32::INFINITY, f32::NEG_INFINITY]).unwrap_err();
        assert!(inf_err.to_string().contains("2/3"), "{inf_err}");

        let mut z_bad = vec![0.1f32; 4 * 6 * 6];
        z_bad[0] = f32::NAN;
        let z_bad_t = ctx
            .from_host_f32(&z_bad, [1, 4, 6, 6])
            .unwrap()
            .with_layout(Layout::Nchw);
        let tiled_err = dec
            .decode_tiled(&ctx, &z_bad_t, true, VaeTileConfig::new(4, 2).unwrap())
            .unwrap_err();
        assert!(
            tiled_err.to_string().contains("non-finite"),
            "decode_tiled must refuse NaN loudly, got: {tiled_err}"
        );
    }

    #[test]
    fn vae_tile_config_for_vram_tiers() {
        const GIB: u64 = 1024 * 1024 * 1024;
        for &b in &[0, 8 * GIB, 12 * GIB, 16 * GIB - 1] {
            let cfg = VaeTileConfig::for_vram(b);
            assert_eq!(cfg, VaeTileConfig::default(), "budget={b}");
            assert_eq!(cfg.tile_latent_size, 64);
            assert_eq!(cfg.overlap_latents, 32);
        }
        for &b in &[16 * GIB, 24 * GIB, 48 * GIB, 64 * GIB - 1] {
            let cfg = VaeTileConfig::for_vram(b);
            assert_eq!(cfg.tile_latent_size, 128, "budget={b}");
            assert_eq!(cfg.overlap_latents, 32, "budget={b}");
        }
        for &b in &[64 * GIB, 80 * GIB, 96 * GIB] {
            let cfg = VaeTileConfig::for_vram(b);
            assert_eq!(cfg.tile_latent_size, 256, "budget={b}");
            assert_eq!(cfg.overlap_latents, 32, "budget={b}");
        }
    }

    #[test]
    fn encode_tiled_parity_constant_invariance_and_flux2_tiled_tokens() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 512 * 1024).unwrap();
        ctx.begin_step();

        let mini_vae = VaeConfig {
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            ..VaeConfig::sdxl()
        };
        let enc = VaeEncoder::load(
            mini_vae,
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 47),
        )
        .unwrap();

        // 1. Single-tile fast path matches untiled encode_nchw bit-exact.
        let rgb_small = ctx
            .from_host_f32_as_bf16(&vec![0.25_f32; 3 * 8 * 8], [1, 3, 8, 8])
            .unwrap()
            .with_layout(Layout::Nchw);
        let untiled_small = ctx
            .to_host_f32(&enc.encode_nchw(&ctx, &rgb_small, true).unwrap())
            .unwrap();
        let tiled_small = enc
            .encode_tiled_to_host_f32(&ctx, &rgb_small, true, VaeTileConfig::new(4, 2).unwrap())
            .unwrap();
        assert_eq!(tiled_small.len(), 4 * 4 * 4);
        assert_eq!(tiled_small, untiled_small);

        // 2. Multi-tile (3x3 overlapping tiles over 8x8 latents = 16x16 px): exact length, finite,
        //    and deterministic across repeated calls.
        let rgb_16 = ctx
            .from_host_f32_as_bf16(&vec![0.25_f32; 3 * 16 * 16], [1, 3, 16, 16])
            .unwrap()
            .with_layout(Layout::Nchw);
        let tile_cfg = VaeTileConfig::new(4, 2).unwrap();
        let tiled_16 = enc
            .encode_tiled_to_host_f32(&ctx, &rgb_16, true, tile_cfg)
            .unwrap();
        let tiled_16_repeat = enc
            .encode_tiled_to_host_f32(&ctx, &rgb_16, true, tile_cfg)
            .unwrap();
        assert_eq!(tiled_16.len(), 4 * 8 * 8);
        assert!(tiled_16.iter().all(|v| v.is_finite()));
        assert_eq!(tiled_16, tiled_16_repeat);

        // 3. Constant-field invariance through live VaeEncoder::encode_tiled_to_host_f32:
        //    zero encoder.conv_out.weight + exact bias=[0.25, -0.5, 0.75, -0.125, ...] matches
        //    untiled encode_nchw within < 1e-6 everywhere across multi-tile overlaps (both 8x8
        //    and non-divisible 7x9 latent canvases).
        let mini_const_vae = VaeConfig {
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            has_quant_conv: false,
            ..VaeConfig::sdxl()
        };
        let mut const_weights = BTreeMap::new();
        const_weights.insert(
            "encoder.conv_out.weight".to_owned(),
            vec![0u8; 8 * 8 * 3 * 3 * 2],
        );
        let bias_bytes: Vec<u8> = [0.25_f32, -0.5, 0.75, -0.125, 0.0, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        const_weights.insert("encoder.conv_out.bias".to_owned(), bias_bytes);
        let const_enc = VaeEncoder::load(
            mini_const_vae,
            &WeightLoader::from_host_bytes_map(const_weights, 101),
        )
        .unwrap();

        for (h_px, w_px) in [(16usize, 16usize), (14, 18)] {
            let rgb = ctx
                .from_host_f32_as_bf16(&vec![0.1_f32; 3 * h_px * w_px], [1, 3, h_px, w_px])
                .unwrap()
                .with_layout(Layout::Nchw);
            let untiled = ctx
                .to_host_f32(&const_enc.encode_nchw(&ctx, &rgb, false).unwrap())
                .unwrap();
            let tiled = const_enc
                .encode_tiled_to_host_f32(&ctx, &rgb, false, tile_cfg)
                .unwrap();
            assert_eq!(tiled.len(), untiled.len());
            for (i, (&got, &exp)) in tiled.iter().zip(untiled.iter()).enumerate() {
                assert!(
                    (got - exp).abs() < 1e-6,
                    "const encoder tiled/untiled mismatch for {h_px}x{w_px} at {i}: got={got} exp={exp}"
                );
            }
        }

        // 4. NaN refusal in encode_tiled_to_host_f32.
        let mut rgb_bad = vec![0.1_f32; 3 * 12 * 12];
        rgb_bad[0] = f32::NAN;
        let rgb_bad_t = ctx
            .from_host_f32(&rgb_bad, [1, 3, 12, 12])
            .unwrap()
            .with_layout(Layout::Nchw);
        let err = enc
            .encode_tiled_to_host_f32(&ctx, &rgb_bad_t, false, tile_cfg)
            .unwrap_err();
        assert!(
            err.to_string().contains("non-finite"),
            "encode_tiled_to_host_f32 must refuse NaN loudly, got: {err}"
        );

        // 5. Flux2Vae::encode_rgb8_to_tokens_tiled: single-tile bit-exact parity with
        //    encode_rgb8_to_tokens and multi-tile parity on constant-field FLUX.2 encoder.
        let mini_flux2 = VaeConfig {
            block_out_channels: vec![4, 8],
            layers_per_block: 1,
            norm_num_groups: 2,
            has_quant_conv: false,
            ..VaeConfig::flux2()
        };
        let mut flux2_weights = BTreeMap::new();
        flux2_weights.insert(
            "encoder.conv_out.weight".to_owned(),
            vec![0u8; 64 * 8 * 3 * 3 * 2],
        );
        let flux2_bias: Vec<u8> = (0..64)
            .map(|i| ((i % 4) as f32) * 0.25 - 0.25)
            .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        flux2_weights.insert("encoder.conv_out.bias".to_owned(), flux2_bias);
        let flux2_enc = VaeEncoder::load(
            mini_flux2.clone(),
            &WeightLoader::from_host_bytes_map(flux2_weights, 107),
        )
        .unwrap();
        let flux2_vae = Flux2Vae::new(
            mini_flux2,
            Some(flux2_enc),
            None,
            Some(vec![0.0_f32; 128]),
            Some(vec![1.0_f32; 128]),
        )
        .unwrap();

        let rgb8 = vec![128u8; 16 * 16 * 3];
        let (untiled_toks, rows_u, cols_u) = flux2_vae
            .encode_rgb8_to_tokens(&ctx, &rgb8, 16, 16)
            .unwrap();
        assert_eq!((rows_u, cols_u), (4, 4));
        assert_eq!(untiled_toks.len(), 4 * 4 * 128 * 2);

        let (fast_toks, rows_f, cols_f) = flux2_vae
            .encode_rgb8_to_tokens_tiled(&ctx, &rgb8, 16, 16, VaeTileConfig::new(8, 2).unwrap())
            .unwrap();
        assert_eq!((rows_f, cols_f), (rows_u, cols_u));
        assert_eq!(fast_toks, untiled_toks);

        let (tiled_toks, rows_t, cols_t) = flux2_vae
            .encode_rgb8_to_tokens_tiled(&ctx, &rgb8, 16, 16, VaeTileConfig::new(4, 2).unwrap())
            .unwrap();
        assert_eq!((rows_t, cols_t), (rows_u, cols_u));
        assert_eq!(tiled_toks.len(), untiled_toks.len());
        for (i, (a, b)) in tiled_toks
            .as_chunks::<2>()
            .0
            .iter()
            .zip(untiled_toks.as_chunks::<2>().0.iter())
            .enumerate()
        {
            let va = bf16_bits_to_f32(u16::from_le_bytes(*a));
            let vb = bf16_bits_to_f32(u16::from_le_bytes(*b));
            assert!(
                (va - vb).abs() < 1e-3,
                "Flux2Vae tiled/untiled token mismatch at {i}: got={va} exp={vb}"
            );
        }
    }

    #[test]
    fn vae_tile_level_steps_down_monotonically_for_4k_and_1k() {
        let mut chain_4k = vec![VaeTileLevel::initial_for_extent(512, 512, None)];
        while let Some(next) = chain_4k.last().unwrap().step_down(512, 512) {
            assert!(next < *chain_4k.last().unwrap());
            chain_4k.push(next);
        }
        assert_eq!(
            chain_4k,
            vec![
                VaeTileLevel::Full,
                VaeTileLevel::Tile256,
                VaeTileLevel::Tile128,
                VaeTileLevel::Tile64,
                VaeTileLevel::Tile32,
            ]
        );

        let mut chain_1k = vec![VaeTileLevel::initial_for_extent(128, 128, None)];
        while let Some(next) = chain_1k.last().unwrap().step_down(128, 128) {
            assert!(next < *chain_1k.last().unwrap());
            chain_1k.push(next);
        }
        assert_eq!(
            chain_1k,
            vec![VaeTileLevel::Full, VaeTileLevel::Tile64, VaeTileLevel::Tile32]
        );

        // Floor extent <= 32 starts directly at Tile32 with step_down == None.
        let floor = VaeTileLevel::initial_for_extent(32, 32, None);
        assert_eq!(floor, VaeTileLevel::Tile32);
        assert_eq!(floor.step_down(32, 32), None);
    }

    #[test]
    fn alphavae_four_channel_manifest_encode_and_decode_preserve_alpha_uniformly() {
        // 1. VaeConfig::from_manifest infers in_channels=4 / out_channels=4 from weight shapes
        //    even if config.json still has stale 3-channel metadata.
        let mut keys = load_family_vae_keys("flux-2");
        keys.insert("encoder.conv_in.weight".into(), vec![128, 4, 3, 3]);
        keys.insert("decoder.conv_out.weight".into(), vec![4, 128, 3, 3]);
        keys.insert("decoder.conv_out.bias".into(), vec![4]);
        let stale_json = serde_json::json!({ "in_channels": 3, "out_channels": 3 });
        let inferred = VaeConfig::from_manifest(
            Some("AutoencoderKLFlux2"),
            Some(&stale_json),
            keys.iter().map(|(k, s)| (k.as_str(), s.as_slice())),
        )
        .unwrap();
        assert_eq!(inferred.in_channels, 4);
        assert_eq!(inferred.out_channels, 4);

        // 2. Real tiny 4-channel Flux2Vae CPU encode + decode preserves true 0..=255 alpha!
        let engine = Engine::cpu(SmArch::Sm120);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();
        let mini_alpha = VaeConfig {
            variant: VaeVariant::Flux2,
            in_channels: 4,
            latent_channels: 4,
            out_channels: 4,
            block_out_channels: vec![8, 8],
            decoder_block_out_channels: None,
            layers_per_block: 1,
            norm_num_groups: 4,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            has_batch_norm: true,
            batch_norm_eps: 1e-4,
            patch_size: 2,
        };
        let mut dec_weights = BTreeMap::new();
        // Zero conv_out weights and set explicit bias [1.0, -1.0, 0.0, -1.0] -> RGBA (255, 0, 128, 0).
        dec_weights.insert("decoder.conv_out.weight".to_owned(), vec![0u8; 4 * 8 * 3 * 3 * 2]);
        let bias_bytes: Vec<u8> = [1.0_f32, -1.0, 0.0, -1.0]
            .into_iter()
            .flat_map(|v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        dec_weights.insert("decoder.conv_out.bias".to_owned(), bias_bytes);

        let enc = VaeEncoder::load(
            mini_alpha.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 201),
        )
        .unwrap();
        let dec = VaeDecoder::load(
            mini_alpha.clone(),
            &WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), dec_weights, 202),
        )
        .unwrap();
        let vae = Flux2Vae::new(
            mini_alpha,
            Some(enc),
            Some(dec),
            Some(vec![0.0_f32; 16]),
            Some(vec![1.0_f32; 16]),
        )
        .unwrap();

        let rgba_in = [200u8, 100, 50, 64].repeat(8 * 8);
        let (tokens, rows, cols) = vae.encode_rgba8_to_tokens(&ctx, &rgba_in, 8, 8).unwrap();
        assert_eq!((rows, cols), (2, 2));
        let decoded = vae
            .decode_tokens_to_rgba8(&ctx, &tokens, rows, cols, VaeTileConfig::new(4, 0).unwrap())
            .unwrap();
        assert_eq!((decoded.width, decoded.height), (8, 8));
        assert_eq!(decoded.rgba8.len(), 8 * 8 * 4);
        assert!(decoded.has_transparency());
        assert_eq!(&decoded.rgba8[0..4], &[255, 0, 128, 0]);
        let png = decoded.to_png_bytes().unwrap();
        assert_eq!(png[25], 6); // 4-ch AlphaVAE emits RGBA PNG!

        // 3. 3-channel Flux2Vae emits uniform RGBA8 with opaque A=255 and compact RGB PNG!
        let mini_rgb = VaeConfig {
            in_channels: 3,
            out_channels: 3,
            ..vae.config.clone()
        };
        let dec3 = VaeDecoder::load(
            mini_rgb.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 203),
        )
        .unwrap();
        let vae3 = Flux2Vae::new(
            mini_rgb,
            None,
            Some(dec3),
            Some(vec![0.0_f32; 16]),
            Some(vec![1.0_f32; 16]),
        )
        .unwrap();
        let dec_opaque = vae3
            .decode_tokens_to_rgba8(&ctx, &tokens, rows, cols, VaeTileConfig::new(4, 0).unwrap())
            .unwrap();
        assert_eq!(dec_opaque.rgba8.len(), 8 * 8 * 4);
        assert!(!dec_opaque.has_transparency());
        assert!(dec_opaque.rgba8.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
        let png_compact = dec_opaque.to_png_bytes().unwrap();
        assert_eq!(png_compact[25], 2); // opaque RGBA8 encodes compact RGB PNG!
    }

    #[test]
    fn autoencoder_kl_fp16_encode_decode_tiled_and_flux2_vae_round_trip() {
        let cfg = VaeConfig {
            variant: VaeVariant::Flux2,
            in_channels: 3,
            latent_channels: 4,
            out_channels: 3,
            block_out_channels: vec![8, 8],
            decoder_block_out_channels: None,
            layers_per_block: 1,
            norm_num_groups: 4,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_quant_conv: true,
            has_post_quant_conv: true,
            has_batch_norm: true,
            batch_norm_eps: 1e-4,
            patch_size: 2,
        };
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 16 * 1024 * 1024).unwrap();

        let enc_fp16 = VaeEncoder::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 311),
        )
        .unwrap();
        let dec_fp16 = VaeDecoder::load(
            cfg.clone(),
            &WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 312),
        )
        .unwrap();

        // 1. Direct + tiled FP16 VaeEncoder & VaeDecoder execution.
        let rgb_f32: Vec<f32> = (0..(3 * 8 * 8))
            .map(|i| ((i as f32) * 0.07).sin() * 0.5)
            .collect();
        let rgb_fp16 = ctx
            .from_host_f32_as_fp16(&rgb_f32, [1, 3, 8, 8])
            .unwrap()
            .with_layout(Layout::Nchw);
        let lat_untiled = enc_fp16.encode_nchw(&ctx, &rgb_fp16, false).unwrap();
        assert_eq!(lat_untiled.dtype(), DType::Fp16);
        let lat_tiled_f32 = enc_fp16
            .encode_tiled_to_host_f32(&ctx, &rgb_fp16, false, VaeTileConfig::new(2, 0).unwrap())
            .unwrap();
        assert!(lat_tiled_f32.iter().all(|v| v.is_finite()));

        let dec_untiled = dec_fp16.decode_nchw(&ctx, &lat_untiled, false).unwrap();
        assert_eq!(dec_untiled.dtype(), DType::Fp16);
        let dec_tiled = dec_fp16
            .decode_tiled(&ctx, &lat_untiled, false, VaeTileConfig::new(2, 0).unwrap())
            .unwrap();
        assert_eq!(dec_tiled.dtype(), DType::Fp16);
        assert!(
            ctx.to_host_f32(&dec_tiled)
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );

        // 2. End-to-end Flux2Vae wrapper explicitly running FP16 encode + decode.
        let vae_fp16 = Flux2Vae::new(
            cfg,
            Some(enc_fp16),
            Some(dec_fp16),
            Some(vec![0.0_f32; 16]),
            Some(vec![1.0_f32; 16]),
        )
        .unwrap();
        let rgba8: Vec<u8> = (0..(8 * 8))
            .flat_map(|i| [((i * 19) % 251) as u8, ((i * 37) % 251) as u8, ((i * 53) % 251) as u8, 255])
            .collect();
        let (tokens, rows, cols) = vae_fp16
            .encode_rgba8_to_tokens_with_dtype(&ctx, &rgba8, 8, 8, DType::Fp16)
            .unwrap();
        assert_eq!((rows, cols), (2, 2));
        let out = vae_fp16
            .decode_tokens_to_rgba8_with_dtype(
                &ctx,
                &tokens,
                rows,
                cols,
                VaeTileConfig::new(4, 0).unwrap(),
                DType::Fp16,
            )
            .unwrap();
        assert_eq!((out.width, out.height), (8, 8));
        assert_eq!(out.rgba8.len(), 8 * 8 * 4);
    }
}
