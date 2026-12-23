//! LTX-2.5 102-tensor 2D Causal Audio VAE (`AutoencoderKLLTX2Audio`) built cleanly on
//! `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Architecture (exact 102/102 bijection with `crates/tensorfs-tools/vectors/ltx-2.5-headers/lightricks-ltx-2.5-0.1.0-bf16.inspect.json`
//! and Diffusers `AutoencoderKLLTX2Audio`):
//! - **Strict FP32 (`DType::F32`):** all 102 checkpoint tensors are stored and executed in `F32`
//!   natively on both CPU and CUDA (2D causal convolutions map cleanly onto `strassen::v1::nn::Conv3d`
//!   with `[B, C, T=H, 1, W]` and identical contiguous `[C_out, C_in, kH, kW]` weight layout, while
//!   `LTX2AudioPixelNorm` maps onto `RMSNorm::no_affine`).
//! - **Latent statistics (`2` tensors):** `latents_mean [128]`, `latents_std [128]` for patchified
//!   channelwise normalize `(z - mean) / std` and denormalize `z * std + mean` (`128 = 8 * 16`).
//! - **Encoder (`44` tensors):**
//!   - `encoder.conv_in` (`2 -> 128`), 3 down stages (`ch_mult = [1, 2, 4]`, `num_res_blocks = 2`,
//!     2× causal strided `Conv2d` downsamples on stages 0 and 1 -> 4× compression in time & mel),
//!     2 mid resnets (`512`), `PixelNorm(eps=1e-6) -> SiLU -> encoder.conv_out (512 -> 16)`
//!     (`8` mean + `8` logvar -> `Ltx25AudioPosterior`).
//! - **Decoder (`56` tensors):**
//!   - `decoder.conv_in (8 -> 512)` -> 2 mid resnets (`512`) -> 3 up stages in reverse order
//!     (`up.2 [512] + upsample`, `up.1 [256] + upsample`, `up.0 [128]`, each with `num_res_blocks + 1 = 3`
//!     resnets and causal upsample trim `x[:, :, 1:, :]` along height) -> `PixelNorm -> SiLU ->
//!     decoder.conv_out (128 -> 2)` -> target crop/zero-pad to `[B, 2, max(4*T - 3, 1), 64]`.

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    Conv3d, Conv3dConfig, GroupNorm, RMSNorm, add_in_place, cat, contiguous, copy_into, silu,
};
use strassen::tensor::{DType, Tensor};
use strassen::weights::{CausalPad3d, PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use tensorfs::format::Component;

use crate::{LTX25_AUDIO_HOP_LENGTH, LTX25_AUDIO_SAMPLE_RATE, Ltx25Error, Ltx25ExpectedTensor, Result};

pub const LTX25_AUDIO_VAE_TENSOR_COUNT: usize = 102;
pub const LTX25_AUDIO_VAE_ENCODER_TENSOR_COUNT: usize = 44;
pub const LTX25_AUDIO_VAE_DECODER_TENSOR_COUNT: usize = 56;
pub const LTX25_AUDIO_VAE_STATS_TENSOR_COUNT: usize = 2;
pub const LTX25_AUDIO_VAE_LATENT_DOWNSAMPLE_FACTOR: usize = 4;
pub const LTX25_AUDIO_VAE_NORM_EPS: f32 = 1e-6;
pub const LTX25_AUDIO_VAE_GROUP_NORM_GROUPS: usize = 32;

// ============================================================================
// Configuration & Component Inspection
// ============================================================================

/// Causality axis for `LTX2AudioCausalConv2d`, `LTX2AudioDownsample`, and `LTX2AudioUpsample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AudioCausalityAxis {
    None,
    Height,
    Width,
    WidthCompatibility,
}

impl AudioCausalityAxis {
    fn from_str_name(name: &str) -> Result<Self> {
        match name {
            "none" => Ok(Self::None),
            "height" => Ok(Self::Height),
            "width" => Ok(Self::Width),
            "width-compatibility" => Ok(Self::WidthCompatibility),
            other => Err(Ltx25Error::Config(format!(
                "unsupported audio VAE causality_axis {other:?} (expected none, height, width, or width-compatibility)"
            ))),
        }
    }
}

/// Feature normalization type inside `AutoencoderKLLTX2Audio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioNormType {
    Pixel,
    Group,
}

impl AudioNormType {
    fn from_str_name(name: &str) -> Result<Self> {
        match name {
            "pixel" => Ok(Self::Pixel),
            "group" => Ok(Self::Group),
            other => Err(Ltx25Error::Config(format!(
                "unsupported audio VAE norm_type {other:?} (expected pixel or group)"
            ))),
        }
    }
}

/// Complete configuration for LTX-2.5 `AutoencoderKLLTX2Audio`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ltx25AudioVaeConfig {
    pub base_channels: usize,
    pub in_channels: usize,
    pub output_channels: usize,
    pub ch_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub attn_resolutions: Vec<usize>,
    pub resolution: usize,
    pub latent_channels: usize,
    pub norm_type: AudioNormType,
    pub causality_axis: AudioCausalityAxis,
    pub mid_block_add_attention: bool,
    pub sample_rate: u32,
    pub mel_hop_length: u32,
    pub is_causal: bool,
    pub mel_bins: usize,
    pub double_z: bool,
    pub norm_eps: f32,
}

impl Default for Ltx25AudioVaeConfig {
    fn default() -> Self {
        Self::ltx25()
    }
}

impl Ltx25AudioVaeConfig {
    /// Canonical LTX-2.5 102-tensor `AutoencoderKLLTX2Audio` configuration matching
    /// `lightricks-ltx-2.5-0.1.0-bf16.inspect.json` (102/102 F32 tensors).
    pub fn ltx25() -> Self {
        Self {
            base_channels: 128,
            in_channels: 2,
            output_channels: 2,
            ch_mult: vec![1, 2, 4],
            num_res_blocks: 2,
            attn_resolutions: Vec::new(),
            resolution: 256,
            latent_channels: 8,
            norm_type: AudioNormType::Pixel,
            causality_axis: AudioCausalityAxis::Height,
            mid_block_add_attention: false,
            sample_rate: LTX25_AUDIO_SAMPLE_RATE,
            mel_hop_length: LTX25_AUDIO_HOP_LENGTH,
            is_causal: true,
            mel_bins: 64,
            double_z: true,
            norm_eps: LTX25_AUDIO_VAE_NORM_EPS,
        }
    }

    /// Tiny synthetic configuration preserving the exact 3-stage `ch_mult = [1, 2, 4]` causal
    /// topology for fast CPU unit tests.
    pub fn tiny_for_test() -> Self {
        Self {
            base_channels: 8,
            in_channels: 2,
            output_channels: 2,
            ch_mult: vec![1, 2, 4],
            num_res_blocks: 1,
            attn_resolutions: Vec::new(),
            resolution: 32,
            latent_channels: 2,
            norm_type: AudioNormType::Pixel,
            causality_axis: AudioCausalityAxis::Height,
            mid_block_add_attention: false,
            sample_rate: LTX25_AUDIO_SAMPLE_RATE,
            mel_hop_length: LTX25_AUDIO_HOP_LENGTH,
            is_causal: true,
            mel_bins: 16,
            double_z: true,
            norm_eps: LTX25_AUDIO_VAE_NORM_EPS,
        }
    }

    /// Downsampling compression factor along both time and mel axes (`2^(ch_mult.len() - 1)` = 4).
    #[inline]
    pub fn downsample_factor(&self) -> usize {
        1usize << self.ch_mult.len().saturating_sub(1)
    }

    /// Expected number of mel bins in the latent grid (`mel_bins / downsample_factor` = 16).
    #[inline]
    pub fn latent_mel_bins(&self) -> usize {
        self.mel_bins / self.downsample_factor().max(1)
    }

    /// Validate structural invariants loudly.
    pub fn validate(&self) -> Result<()> {
        if self.base_channels == 0
            || self.in_channels == 0
            || self.output_channels == 0
            || self.latent_channels == 0
            || self.mel_bins == 0
            || self.sample_rate == 0
            || self.mel_hop_length == 0
        {
            return Err(Ltx25Error::Config(
                "AutoencoderKLLTX2Audio channel counts, mel_bins, sample_rate, and mel_hop_length must all be > 0"
                    .into(),
            ));
        }
        if self.ch_mult.is_empty() || self.ch_mult.contains(&0) {
            return Err(Ltx25Error::Config(
                "AutoencoderKLLTX2Audio ch_mult must be non-empty with all positive multipliers"
                    .into(),
            ));
        }
        if self.ch_mult.len() > 16 {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio ch_mult length ({}) too large",
                self.ch_mult.len()
            )));
        }
        let factor = self.downsample_factor();
        if !self.mel_bins.is_multiple_of(factor) {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio mel_bins ({}) must be divisible by downsample_factor ({factor})",
                self.mel_bins
            )));
        }
        if self.causality_axis != AudioCausalityAxis::None
            && self.norm_type == AudioNormType::Group
        {
            return Err(Ltx25Error::Config(
                "Causal LTX2AudioResnetBlock with GroupNorm is not supported".into(),
            ));
        }
        for &m in &self.ch_mult {
            let ch = self.base_channels.checked_mul(m).ok_or_else(|| {
                Ltx25Error::Config("AutoencoderKLLTX2Audio stage channel overflow".into())
            })?;
            if self.norm_type == AudioNormType::Group
                && !ch.is_multiple_of(LTX25_AUDIO_VAE_GROUP_NORM_GROUPS)
            {
                return Err(Ltx25Error::Config(format!(
                    "AutoencoderKLLTX2Audio GroupNorm requires stage channels ({ch}) divisible by {}",
                    LTX25_AUDIO_VAE_GROUP_NORM_GROUPS
                )));
            }
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio norm_eps ({}) must be finite and > 0",
                self.norm_eps
            )));
        }
        Ok(())
    }

    /// Infer configuration from a `tensorfs` `audio_vae` [`Component`].
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::ltx25();
        let json: serde_json::Value = component
            .config_as()
            .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));

        let get_usize = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as usize);
        let get_u32 = |k: &str| json.get(k).and_then(serde_json::Value::as_u64).map(|v| v as u32);
        let get_bool = |k: &str| json.get(k).and_then(serde_json::Value::as_bool);
        let get_str = |k: &str| json.get(k).and_then(serde_json::Value::as_str);

        if let Some(v) = get_usize("base_channels") {
            cfg.base_channels = v;
        }
        if let Some(v) = get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("output_channels") {
            cfg.output_channels = v;
        }
        if let Some(arr) = json.get("ch_mult").and_then(serde_json::Value::as_array) {
            let mut mults = Vec::with_capacity(arr.len());
            for item in arr {
                let m = item.as_u64().ok_or_else(|| {
                    Ltx25Error::Config("audio_vae ch_mult entries must be non-negative integers".into())
                })?;
                mults.push(m as usize);
            }
            cfg.ch_mult = mults;
        }
        if let Some(v) = get_usize("num_res_blocks") {
            cfg.num_res_blocks = v;
        }
        if let Some(arr) = json
            .get("attn_resolutions")
            .and_then(serde_json::Value::as_array)
        {
            let mut res = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(v) = item.as_u64() {
                    res.push(v as usize);
                }
            }
            cfg.attn_resolutions = res;
        }
        if let Some(v) = get_usize("resolution") {
            cfg.resolution = v;
        }
        if let Some(v) = get_usize("latent_channels") {
            cfg.latent_channels = v;
        }
        if let Some(s) = get_str("norm_type") {
            cfg.norm_type = AudioNormType::from_str_name(s)?;
        }
        if let Some(s) = get_str("causality_axis") {
            cfg.causality_axis = AudioCausalityAxis::from_str_name(s)?;
        }
        if let Some(v) = get_bool("mid_block_add_attention") {
            cfg.mid_block_add_attention = v;
        }
        if let Some(v) = get_u32("sample_rate") {
            cfg.sample_rate = v;
        }
        if let Some(v) = get_u32("mel_hop_length") {
            cfg.mel_hop_length = v;
        }
        if let Some(v) = get_bool("is_causal") {
            cfg.is_causal = v;
        }
        if let Some(v) = get_usize("mel_bins") {
            cfg.mel_bins = v;
        }
        if let Some(v) = get_bool("double_z") {
            cfg.double_z = v;
        }

        // Cross-check inferred dimensions from tensor shapes if config JSON was empty/partial.
        for t in &component.tensors {
            let key = strassen::weights::canonical_component_tensor_key(component, &t.key);
            if key == "encoder.conv_in.conv.weight" && t.shape.len() == 4 {
                cfg.base_channels = t.shape[0] as usize;
                cfg.in_channels = t.shape[1] as usize;
            } else if key == "decoder.conv_in.conv.weight" && t.shape.len() == 4 {
                cfg.latent_channels = t.shape[1] as usize;
            } else if key == "decoder.conv_out.conv.weight" && t.shape.len() == 4 {
                cfg.output_channels = t.shape[0] as usize;
            }
        }

        cfg.validate()?;
        Ok(cfg)
    }

    /// Dry-run declarative manifest produced by [`AutoencoderKLLTX2Audio::load`].
    pub fn manifest(&self) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        let model = AutoencoderKLLTX2Audio::load(self.clone(), &loader)?;
        Ok(model.manifest)
    }

    /// Expected tensor table derived directly from the single-source-of-truth [`WeightManifest`].
    pub fn expected_tensors(&self) -> Result<Vec<Ltx25ExpectedTensor>> {
        let manifest = self.manifest()?;
        Ok(manifest
            .weights
            .iter()
            .map(|w| Ltx25ExpectedTensor {
                key: w.key.clone(),
                shape: w.shape.to_u64_vec(),
                quantizable: w.quantizable,
                optional: w.optional,
            })
            .collect())
    }
}

/// Returns `true` if `component` looks like an LTX-2.5 `AutoencoderKLLTX2Audio` component.
pub fn looks_like_ltx25_audio_vae_component(component: &Component) -> bool {
    let has = |k: &str| {
        component
            .tensors
            .iter()
            .any(|t| strassen::weights::canonical_component_tensor_key(component, &t.key) == k)
    };
    has("encoder.conv_in.conv.weight")
        && has("decoder.conv_in.conv.weight")
        && has("decoder.conv_out.conv.weight")
        && has("latents_mean")
        && has("latents_std")
}

// ============================================================================
// Strict-F32 2D Audio Primitives (Native CPU + CUDA via `strassen::v1`)
// ============================================================================

fn enforce_strict_f32(t: &Tensor, label: &str) -> Result<()> {
    if t.dtype() != DType::F32 {
        return Err(Ltx25Error::Config(format!(
            "AutoencoderKLLTX2Audio {label} requires strict DType::F32 (got {})",
            t.dtype()
        )));
    }
    Ok(())
}

/// Zero-pad a 4D `[B, C, H, W]` `DType::F32` tensor by `(pad_left, pad_right, pad_top, pad_bottom)`.
fn zero_pad_4d(
    ctx: &StepCtx,
    x: &Tensor,
    pad_left: usize,
    pad_right: usize,
    pad_top: usize,
    pad_bottom: usize,
) -> Result<Tensor> {
    if pad_left == 0 && pad_right == 0 && pad_top == 0 && pad_bottom == 0 {
        return Ok(contiguous(ctx, x)?);
    }
    let (b, c, mut h, mut w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    let mut cur = contiguous(ctx, x)?;

    if pad_top > 0 || pad_bottom > 0 {
        let mut parts: Vec<Tensor> = Vec::with_capacity(3);
        if pad_top > 0 {
            let n = b
                .checked_mul(c)
                .and_then(|v| v.checked_mul(pad_top))
                .and_then(|v| v.checked_mul(w))
                .ok_or_else(|| Ltx25Error::Config("zero_pad_4d top overflow".into()))?;
            parts.push(ctx.from_host_f32(&vec![0.0f32; n], [b, c, pad_top, w])?);
        }
        parts.push(cur);
        if pad_bottom > 0 {
            let n = b
                .checked_mul(c)
                .and_then(|v| v.checked_mul(pad_bottom))
                .and_then(|v| v.checked_mul(w))
                .ok_or_else(|| Ltx25Error::Config("zero_pad_4d bottom overflow".into()))?;
            parts.push(ctx.from_host_f32(&vec![0.0f32; n], [b, c, pad_bottom, w])?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        cur = cat(ctx, &refs, 2)?;
        h = cur.dim(2)?;
    }

    if pad_left > 0 || pad_right > 0 {
        let mut parts: Vec<Tensor> = Vec::with_capacity(3);
        if pad_left > 0 {
            let n = b
                .checked_mul(c)
                .and_then(|v| v.checked_mul(h))
                .and_then(|v| v.checked_mul(pad_left))
                .ok_or_else(|| Ltx25Error::Config("zero_pad_4d left overflow".into()))?;
            parts.push(ctx.from_host_f32(&vec![0.0f32; n], [b, c, h, pad_left])?);
        }
        parts.push(cur);
        if pad_right > 0 {
            let n = b
                .checked_mul(c)
                .and_then(|v| v.checked_mul(h))
                .and_then(|v| v.checked_mul(pad_right))
                .ok_or_else(|| Ltx25Error::Config("zero_pad_4d right overflow".into()))?;
            parts.push(ctx.from_host_f32(&vec![0.0f32; n], [b, c, h, pad_right])?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        cur = cat(ctx, &refs, 3)?;
        w = cur.dim(3)?;
        let _ = w;
    }

    Ok(cur)
}

/// 2× nearest-neighbor 2D upsampling `[B, C, H, W] -> [B, C, 2*H, 2*W]` in strict `DType::F32`
/// natively on both CPU and CUDA using pure rank-5 `view + cat`.
pub fn upsample_nearest_2x_f32(ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
    x.validate_live()?;
    enforce_strict_f32(x, "upsample_nearest_2x_f32")?;
    if x.ndim() != 4 {
        return Err(Ltx25Error::Config(format!(
            "upsample_nearest_2x_f32 expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    let (b, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(Ltx25Error::Config(format!(
            "upsample_nearest_2x_f32 dimensions must all be > 0, got {:?}",
            x.shape()
        )));
    }
    let h2 = h
        .checked_mul(2)
        .ok_or_else(|| Ltx25Error::Config("upsample_nearest_2x_f32 height overflow".into()))?;
    let w2 = w
        .checked_mul(2)
        .ok_or_else(|| Ltx25Error::Config("upsample_nearest_2x_f32 width overflow".into()))?;

    Ok(ctx.scoped_out([b, c, h2, w2], DType::F32, |s, out| {
        let xc = contiguous(s, x)?;
        let xh = xc.view([b, c, h, 1, w])?;
        let up_h = cat(s, &[&xh, &xh], 3)?.view([b, c, h2, w, 1])?;
        let up_hw = cat(s, &[&up_h, &up_h], 4)?.view([b, c, h2, w2])?;
        copy_into(s, &up_hw, out)
    })?)
}

/// Per-pixel RMSNorm (`LTX2AudioPixelNorm`: `x / sqrt(mean(x^2, dim=1) + eps)`) on 4D
/// `[B, C, H, W]` (`DType::F32`) with optional trailing SiLU, native on both CPU and CUDA.
pub fn audio_pixel_norm_2d(
    ctx: &StepCtx,
    x: &Tensor,
    eps: f32,
    apply_silu: bool,
) -> Result<Tensor> {
    x.validate_live()?;
    enforce_strict_f32(x, "audio_pixel_norm_2d")?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Ltx25Error::Config(format!(
            "audio_pixel_norm_2d eps ({eps}) must be finite and > 0"
        )));
    }
    if x.ndim() != 4 {
        return Err(Ltx25Error::Config(format!(
            "audio_pixel_norm_2d expects 4D [B, C, H, W], got {:?}",
            x.shape()
        )));
    }
    let (b, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
    if b == 0 || c == 0 || h == 0 || w == 0 {
        return Err(Ltx25Error::Config(format!(
            "audio_pixel_norm_2d dimensions must all be > 0, got {:?}",
            x.shape()
        )));
    }
    let hw = h
        .checked_mul(w)
        .ok_or_else(|| Ltx25Error::Config("audio_pixel_norm_2d H*W overflow".into()))?;
    let rms = RMSNorm::no_affine(c, eps);
    Ok(ctx.scoped_out([b, c, h, w], DType::F32, |s, out| {
        let xc = contiguous(s, x)?;
        let ch_last = xc
            .view([b, c, hw])?
            .permute(&[0, 2, 1])?
            .contiguous(s)?;
        let normed = rms.forward(s, &ch_last)?;
        let act = if apply_silu {
            silu(s, &normed)?
        } else {
            normed
        };
        let back = act
            .permute(&[0, 2, 1])?
            .contiguous(s)?
            .view([b, c, h, w])?;
        copy_into(s, &back, out)
    })?)
}

/// Patchify 4D audio latents `[B, C, T, M] -> [B, T, C * M]` matching Diffusers
/// `LTX2AudioAudioPatchifier.patchify` and `LTX2Pipeline._pack_audio_latents`.
pub fn patchify_audio_latents(ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> {
    latents.validate_live()?;
    if latents.ndim() != 4 {
        return Err(Ltx25Error::Config(format!(
            "patchify_audio_latents expects 4D [B, C, T, M], got {:?}",
            latents.shape()
        )));
    }
    let (b, c, t, m) = (
        latents.dim(0)?,
        latents.dim(1)?,
        latents.dim(2)?,
        latents.dim(3)?,
    );
    if b == 0 || c == 0 || t == 0 || m == 0 {
        return Err(Ltx25Error::Config(format!(
            "patchify_audio_latents dimensions must all be > 0, got {:?}",
            latents.shape()
        )));
    }
    let cm = c
        .checked_mul(m)
        .ok_or_else(|| Ltx25Error::Config("patchify_audio_latents C*M overflow".into()))?;
    Ok(ctx.scoped_out([b, t, cm], latents.dtype(), |s, out| {
        let packed = contiguous(s, latents)?
            .permute(&[0, 2, 1, 3])?
            .contiguous(s)?
            .view([b, t, cm])?;
        copy_into(s, &packed, out)
    })?)
}

/// Unpatchify packed 3D audio latents `[B, T, C * M] -> [B, C, T, M]` matching Diffusers
/// `LTX2AudioAudioPatchifier.unpatchify` and `LTX2Pipeline._unpack_audio_latents`.
pub fn unpatchify_audio_latents(
    ctx: &StepCtx,
    packed: &Tensor,
    channels: usize,
    mel_bins: usize,
) -> Result<Tensor> {
    packed.validate_live()?;
    if packed.ndim() != 3 {
        return Err(Ltx25Error::Config(format!(
            "unpatchify_audio_latents expects 3D [B, T, C*M], got {:?}",
            packed.shape()
        )));
    }
    let (b, t, cm) = (packed.dim(0)?, packed.dim(1)?, packed.dim(2)?);
    if b == 0 || t == 0 || cm == 0 || channels == 0 || mel_bins == 0 {
        return Err(Ltx25Error::Config(format!(
            "unpatchify_audio_latents dimensions and target (channels={channels}, mel_bins={mel_bins}) must all be > 0, got {:?}",
            packed.shape()
        )));
    }
    let expected = channels
        .checked_mul(mel_bins)
        .ok_or_else(|| Ltx25Error::Config("unpatchify_audio_latents C*M overflow".into()))?;
    if cm != expected {
        return Err(Ltx25Error::Grid(format!(
            "unpatchify_audio_latents last dim ({cm}) != channels ({channels}) * mel_bins ({mel_bins})"
        )));
    }
    Ok(ctx.scoped_out([b, channels, t, mel_bins], packed.dtype(), |s, out| {
        let unpacked = contiguous(s, packed)?
            .view([b, t, channels, mel_bins])?
            .permute(&[0, 2, 1, 3])?
            .contiguous(s)?;
        copy_into(s, &unpacked, out)
    })?)
}

/// Normalize packed 3D audio latents `[B, T, D]`: `(z - latents_mean) / latents_std`.
pub fn normalize_audio_latents_packed(
    ctx: &StepCtx,
    packed: &Tensor,
    mean: &[f32],
    std: &[f32],
) -> Result<Tensor> {
    packed.validate_live()?;
    enforce_strict_f32(packed, "normalize_audio_latents_packed")?;
    if packed.ndim() != 3 {
        return Err(Ltx25Error::Config(format!(
            "normalize_audio_latents_packed expects 3D [B, T, D], got {:?}",
            packed.shape()
        )));
    }
    let (b, t, d) = (packed.dim(0)?, packed.dim(1)?, packed.dim(2)?);
    if b == 0 || t == 0 || d == 0 {
        return Err(Ltx25Error::Config(format!(
            "normalize_audio_latents_packed dimensions must all be > 0, got {:?}",
            packed.shape()
        )));
    }
    if mean.len() != d || std.len() != d {
        return Err(Ltx25Error::Config(format!(
            "audio latent stats len ({}, {}) != packed dim ({d})",
            mean.len(),
            std.len()
        )));
    }
    for (i, &s) in std.iter().enumerate() {
        if !s.is_finite() || s == 0.0 {
            return Err(Ltx25Error::Config(format!(
                "audio latents_std[{i}] must be finite and non-zero (got {s})"
            )));
        }
    }
    let mut vals = ctx.to_host_f32(&contiguous(ctx, packed)?)?;
    for row in vals.chunks_exact_mut(d) {
        for c in 0..d {
            row[c] = (row[c] - mean[c]) / std[c];
        }
    }
    Ok(ctx.from_host_f32(&vals, [b, t, d])?)
}

/// Denormalize packed 3D audio latents `[B, T, D]`: `z * latents_std + latents_mean`.
pub fn denormalize_audio_latents_packed(
    ctx: &StepCtx,
    packed: &Tensor,
    mean: &[f32],
    std: &[f32],
) -> Result<Tensor> {
    packed.validate_live()?;
    enforce_strict_f32(packed, "denormalize_audio_latents_packed")?;
    if packed.ndim() != 3 {
        return Err(Ltx25Error::Config(format!(
            "denormalize_audio_latents_packed expects 3D [B, T, D], got {:?}",
            packed.shape()
        )));
    }
    let (b, t, d) = (packed.dim(0)?, packed.dim(1)?, packed.dim(2)?);
    if b == 0 || t == 0 || d == 0 {
        return Err(Ltx25Error::Config(format!(
            "denormalize_audio_latents_packed dimensions must all be > 0, got {:?}",
            packed.shape()
        )));
    }
    if mean.len() != d || std.len() != d {
        return Err(Ltx25Error::Config(format!(
            "audio latent stats len ({}, {}) != packed dim ({d})",
            mean.len(),
            std.len()
        )));
    }
    let mut vals = ctx.to_host_f32(&contiguous(ctx, packed)?)?;
    for row in vals.chunks_exact_mut(d) {
        for c in 0..d {
            row[c] = row[c] * std[c] + mean[c];
        }
    }
    Ok(ctx.from_host_f32(&vals, [b, t, d])?)
}

// ============================================================================
// Building Blocks (`AudioCausalConv2d`, `AudioResnetBlock`, Down/Up, Attn)
// ============================================================================

/// Helper to build a strict-FP32 2D conv backed by `Conv3d` (`kernel=(kh, 1, kw)`) while declaring
/// the exact 4D `[out_c, in_c, kh, kw]` weight shape in [`WeightManifest`].
fn load_f32_conv2d_as_conv3d(
    w: &WeightLoader,
    name: &str,
    in_channels: usize,
    out_channels: usize,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: CausalPad3d,
) -> strassen::Result<Conv3d> {
    let sub = w.pp(name);
    let weight = sub.tensor_dtype("weight", [out_channels, in_channels, kernel.0, kernel.1], DType::F32)?;
    let bias = Some(sub.tensor_dtype("bias", [out_channels], DType::F32)?);
    let lora_target = weight.key.clone();
    let config = match padding {
        CausalPad3d::Symmetric { pad_t, pad_h, pad_w } => {
            Conv3dConfig::symmetric(in_channels, out_channels, (kernel.0, 1, kernel.1), (pad_t, pad_h, pad_w))
        }
        CausalPad3d::Causal {
            pad_t_left,
            pad_h,
            pad_w,
        } => Conv3dConfig::causal(in_channels, out_channels, (kernel.0, 1, kernel.1), pad_t_left, pad_h, pad_w),
        other => {
            return Err(strassen::Error::Unsupported(format!(
                "unsupported CausalPad3d variant {other:?}"
            )));
        }
    }
    .with_stride((stride.0, 1, stride.1))
    .with_bias(true);
    Ok(Conv3d {
        weight,
        bias,
        config,
        lora_target,
    })
}

/// Exact `LTX2AudioCausalConv2d`: registers `<prefix>.conv.{weight,bias}` (`[out_c, in_c, k, k]`,
/// `DType::F32`) and executes strictly in F32 natively on both CPU and CUDA.
#[derive(Debug, Clone)]
struct AudioCausalConv2d {
    conv: Conv3d,
    extra_pad: (usize, usize, usize, usize), // (left, right, top, bottom) applied before conv
}

impl AudioCausalConv2d {
    fn load(
        w: &WeightLoader,
        name: &str,
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        causality_axis: AudioCausalityAxis,
    ) -> strassen::Result<Self> {
        let pad_h = kernel.saturating_sub(1);
        let pad_w = kernel.saturating_sub(1);
        let (pad_left, pad_right, pad_top, pad_bottom) = match causality_axis {
            AudioCausalityAxis::None => (pad_w / 2, pad_w - pad_w / 2, pad_h / 2, pad_h - pad_h / 2),
            AudioCausalityAxis::Height => (pad_w / 2, pad_w - pad_w / 2, pad_h, 0),
            AudioCausalityAxis::Width | AudioCausalityAxis::WidthCompatibility => {
                (pad_w, 0, pad_h / 2, pad_h - pad_h / 2)
            }
        };

        // Fuse padding directly into `Conv3d` whenever width padding is symmetric and height
        // padding is either symmetric or causal-left-only (zero extra allocation on canonical path).
        let (conv_pad, extra_pad) = if pad_left == pad_right && pad_top == pad_bottom {
            (
                CausalPad3d::Symmetric {
                    pad_t: pad_top,
                    pad_h: 0,
                    pad_w: pad_left,
                },
                (0, 0, 0, 0),
            )
        } else if pad_left == pad_right && pad_bottom == 0 {
            (
                CausalPad3d::Causal {
                    pad_t_left: pad_top,
                    pad_h: 0,
                    pad_w: pad_left,
                },
                (0, 0, 0, 0),
            )
        } else {
            (
                CausalPad3d::Symmetric {
                    pad_t: 0,
                    pad_h: 0,
                    pad_w: 0,
                },
                (pad_left, pad_right, pad_top, pad_bottom),
            )
        };

        let conv = load_f32_conv2d_as_conv3d(
            &w.pp(name),
            "conv",
            in_channels,
            out_channels,
            (kernel, kernel),
            (1, 1),
            conv_pad,
        )?;
        Ok(Self { conv, extra_pad })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (pl, pr, pt, pb) = self.extra_pad;
        let x_padded = if (pl | pr | pt | pb) != 0 {
            zero_pad_4d(ctx, x, pl, pr, pt, pb)?
        } else {
            contiguous(ctx, x)?
        };
        let (b, c, h, w) = (
            x_padded.dim(0)?,
            x_padded.dim(1)?,
            x_padded.dim(2)?,
            x_padded.dim(3)?,
        );
        let x5 = x_padded.view([b, c, h, 1, w])?;
        let y5 = self.conv.forward(ctx, &x5)?;
        let (c_out, h_out, w_out) = (y5.dim(1)?, y5.dim(2)?, y5.dim(4)?);
        Ok(y5.view([b, c_out, h_out, w_out])?)
    }
}

#[derive(Debug, Clone)]
enum AudioNormLayer {
    Pixel { eps: f32 },
    Group(Box<GroupNorm>),
}

impl AudioNormLayer {
    fn load(
        w: &WeightLoader,
        name: &str,
        channels: usize,
        norm_type: AudioNormType,
        eps: f32,
    ) -> strassen::Result<Self> {
        match norm_type {
            AudioNormType::Pixel => Ok(Self::Pixel { eps }),
            AudioNormType::Group => {
                // `strassen::v1::WeightLoader::group_norm` stores BF16 affine parameters (CPU supports
                // F32 inputs; CUDA strict-F32 rejects `Group` loudly in `forward`). Canonical LTX-2.5
                // uses `AudioNormType::Pixel`.
                let gn = w.group_norm(name, LTX25_AUDIO_VAE_GROUP_NORM_GROUPS, channels, eps)?;
                Ok(Self::Group(Box::new(gn)))
            }
        }
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor, apply_silu: bool) -> Result<Tensor> {
        match self {
            Self::Pixel { eps } => audio_pixel_norm_2d(ctx, x, *eps, apply_silu),
            Self::Group(gn) => {
                if !ctx.engine().is_cpu() && x.dtype() == DType::F32 {
                    return Err(Ltx25Error::Config(
                        "AutoencoderKLLTX2Audio AudioNormType::Group is unsupported for strict-F32 CUDA (canonical LTX-2.5 uses AudioNormType::Pixel)"
                            .into(),
                    ));
                }
                if apply_silu {
                    Ok(gn.forward_silu(ctx, x)?)
                } else {
                    Ok(gn.forward(ctx, x)?)
                }
            }
        }
    }
}

/// Optional `LTX2AudioAttnBlock` (only instantiated if `attn_resolutions` or `mid_block_add_attention` is set).
#[derive(Debug, Clone)]
struct AudioAttnBlock {
    norm: AudioNormLayer,
    q: Conv3d,
    k: Conv3d,
    v: Conv3d,
    proj_out: Conv3d,
}

impl AudioAttnBlock {
    fn load(
        w: &WeightLoader,
        channels: usize,
        norm_type: AudioNormType,
        eps: f32,
    ) -> strassen::Result<Self> {
        let zero_pad = CausalPad3d::Symmetric {
            pad_t: 0,
            pad_h: 0,
            pad_w: 0,
        };
        let norm = AudioNormLayer::load(w, "norm", channels, norm_type, eps)?;
        let q = load_f32_conv2d_as_conv3d(w, "q", channels, channels, (1, 1), (1, 1), zero_pad)?;
        let k = load_f32_conv2d_as_conv3d(w, "k", channels, channels, (1, 1), (1, 1), zero_pad)?;
        let v = load_f32_conv2d_as_conv3d(w, "v", channels, channels, (1, 1), (1, 1), zero_pad)?;
        let proj_out =
            load_f32_conv2d_as_conv3d(w, "proj_out", channels, channels, (1, 1), (1, 1), zero_pad)?;
        Ok(Self {
            norm,
            q,
            k,
            v,
            proj_out,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let hw = h * w;
        let h_norm = self.norm.forward(ctx, x, false)?;
        let h5 = h_norm.view([b, c, h, 1, w])?;
        let q = ctx.to_host_f32(&contiguous(ctx, &self.q.forward(ctx, &h5)?)?)?;
        let k = ctx.to_host_f32(&contiguous(ctx, &self.k.forward(ctx, &h5)?)?)?;
        let v = ctx.to_host_f32(&contiguous(ctx, &self.v.forward(ctx, &h5)?)?)?;

        let scale = 1.0f64 / (c as f64).sqrt();
        let mut attn_out = vec![0.0f32; b * c * hw];
        let mut scores = vec![0.0f64; hw];
        for bi in 0..b {
            let base = bi * c * hw;
            for qi in 0..hw {
                let mut max_s = f64::NEG_INFINITY;
                for (ki, slot) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f64;
                    for ci in 0..c {
                        dot += f64::from(q[base + ci * hw + qi]) * f64::from(k[base + ci * hw + ki]);
                    }
                    let s = dot * scale;
                    *slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f64;
                for slot in &mut scores {
                    let e = (*slot - max_s).exp();
                    *slot = e;
                    sum_e += e;
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for ci in 0..c {
                    let mut acc = 0.0f64;
                    for (ki, &w_e) in scores.iter().enumerate() {
                        acc += (w_e * inv) * f64::from(v[base + ci * hw + ki]);
                    }
                    attn_out[base + ci * hw + qi] = acc as f32;
                }
            }
        }
        let attn_5d = ctx.from_host_f32(&attn_out, [b, c, h, 1, w])?;
        let mut projected = self.proj_out.forward(ctx, &attn_5d)?.view([b, c, h, w])?;
        add_in_place(ctx, &mut projected, x)?;
        Ok(projected)
    }
}

/// Exact `LTX2AudioResnetBlock`:
/// `norm1 -> silu -> conv1 -> norm2 -> silu -> conv2 + shortcut(x)`.
#[derive(Debug, Clone)]
struct AudioResnetBlock {
    norm1: AudioNormLayer,
    conv1: AudioCausalConv2d,
    norm2: AudioNormLayer,
    conv2: AudioCausalConv2d,
    nin_shortcut: Option<AudioCausalConv2d>,
}

impl AudioResnetBlock {
    fn load(
        w: &WeightLoader,
        in_channels: usize,
        out_channels: usize,
        norm_type: AudioNormType,
        causality_axis: AudioCausalityAxis,
        eps: f32,
    ) -> strassen::Result<Self> {
        let norm1 = AudioNormLayer::load(w, "norm1", in_channels, norm_type, eps)?;
        let conv1 = AudioCausalConv2d::load(w, "conv1", in_channels, out_channels, 3, causality_axis)?;
        let norm2 = AudioNormLayer::load(w, "norm2", out_channels, norm_type, eps)?;
        let conv2 =
            AudioCausalConv2d::load(w, "conv2", out_channels, out_channels, 3, causality_axis)?;
        let nin_shortcut = if in_channels != out_channels {
            Some(AudioCausalConv2d::load(
                w,
                "nin_shortcut",
                in_channels,
                out_channels,
                1,
                causality_axis,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            nin_shortcut,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, _, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let out_c = self.conv2.conv.config.out_channels;
        ctx.scoped_out([b, out_c, h, w], DType::F32, |s, out| {
            let h1 = self.norm1.forward(s, x, true).map_err(to_strassen_err)?;
            let h1 = self.conv1.forward(s, &h1).map_err(to_strassen_err)?;
            let h2 = self.norm2.forward(s, &h1, true).map_err(to_strassen_err)?;
            let mut h2 = self.conv2.forward(s, &h2).map_err(to_strassen_err)?;
            let residual = match &self.nin_shortcut {
                Some(sc) => sc.forward(s, x).map_err(to_strassen_err)?,
                None => x.clone(),
            };
            add_in_place(s, &mut h2, &residual)?;
            copy_into(s, &h2, out)
        })
        .map_err(Ltx25Error::from)
    }
}

/// Exact `LTX2AudioDownsample`: registers `downsample.conv.{weight,bias}` (`nn.Conv2d(k=3, s=2)`).
#[derive(Debug, Clone)]
struct AudioDownsample {
    conv: Conv3d,
    extra_pad: (usize, usize, usize, usize), // (left, right, top, bottom)
}

impl AudioDownsample {
    fn load(
        w: &WeightLoader,
        channels: usize,
        causality_axis: AudioCausalityAxis,
    ) -> strassen::Result<Self> {
        let (pad_left, pad_right, pad_top, pad_bottom) = match causality_axis {
            AudioCausalityAxis::None => (0, 1, 0, 1),
            AudioCausalityAxis::Width => (2, 0, 0, 1),
            AudioCausalityAxis::Height => (0, 1, 2, 0),
            AudioCausalityAxis::WidthCompatibility => (1, 0, 0, 1),
        };

        // For canonical `Height` (`left=0, right=1, top=2, bottom=0`), fuse `pad_top=2` directly
        // into `Conv3d` via `CausalPad3d::Causal`, leaving only 1 right column pad on W.
        let (conv_pad, extra_pad) = if pad_bottom == 0 && pad_top > 0 {
            (
                CausalPad3d::Causal {
                    pad_t_left: pad_top,
                    pad_h: 0,
                    pad_w: 0,
                },
                (pad_left, pad_right, 0, 0),
            )
        } else {
            (
                CausalPad3d::Symmetric {
                    pad_t: 0,
                    pad_h: 0,
                    pad_w: 0,
                },
                (pad_left, pad_right, pad_top, pad_bottom),
            )
        };

        let conv = load_f32_conv2d_as_conv3d(
            &w.pp("downsample"),
            "conv",
            channels,
            channels,
            (3, 3),
            (2, 2),
            conv_pad,
        )?;
        Ok(Self { conv, extra_pad })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (pl, pr, pt, pb) = self.extra_pad;
        let x_padded = zero_pad_4d(ctx, x, pl, pr, pt, pb)?;
        let (b, c, h, w) = (
            x_padded.dim(0)?,
            x_padded.dim(1)?,
            x_padded.dim(2)?,
            x_padded.dim(3)?,
        );
        let y5 = self.conv.forward(ctx, &x_padded.view([b, c, h, 1, w])?)?;
        let (c_out, h_out, w_out) = (y5.dim(1)?, y5.dim(2)?, y5.dim(4)?);
        Ok(y5.view([b, c_out, h_out, w_out])?)
    }
}

/// Exact `LTX2AudioUpsample`: 2× nearest-neighbor -> `LTX2AudioCausalConv2d` (`upsample.conv.conv`)
/// -> causal trim (`x[:, :, 1:, :]` for `Height`, `x[:, :, :, 1:]` for `Width`).
#[derive(Debug, Clone)]
struct AudioUpsample {
    conv: AudioCausalConv2d,
    causality_axis: AudioCausalityAxis,
}

impl AudioUpsample {
    fn load(
        w: &WeightLoader,
        channels: usize,
        causality_axis: AudioCausalityAxis,
    ) -> strassen::Result<Self> {
        let conv = AudioCausalConv2d::load(
            &w.pp("upsample"),
            "conv",
            channels,
            channels,
            3,
            causality_axis,
        )?;
        Ok(Self {
            conv,
            causality_axis,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, h_in, w_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let h2 = h_in
            .checked_mul(2)
            .ok_or_else(|| Ltx25Error::Config("AudioUpsample height overflow".into()))?;
        let w2 = w_in
            .checked_mul(2)
            .ok_or_else(|| Ltx25Error::Config("AudioUpsample width overflow".into()))?;
        let (h_out, w_out) = match self.causality_axis {
            AudioCausalityAxis::None | AudioCausalityAxis::WidthCompatibility => (h2, w2),
            AudioCausalityAxis::Height => {
                if h2 <= 1 {
                    return Err(Ltx25Error::Grid(format!(
                        "AudioUpsample height trim requires height > 1, got {h2}"
                    )));
                }
                (h2 - 1, w2)
            }
            AudioCausalityAxis::Width => {
                if w2 <= 1 {
                    return Err(Ltx25Error::Grid(format!(
                        "AudioUpsample width trim requires width > 1, got {w2}"
                    )));
                }
                (h2, w2 - 1)
            }
        };

        ctx.scoped_out([b, c, h_out, w_out], DType::F32, |s, out| {
            let up = upsample_nearest_2x_f32(s, x).map_err(to_strassen_err)?;
            let h = self.conv.forward(s, &up).map_err(to_strassen_err)?;
            let trimmed = match self.causality_axis {
                AudioCausalityAxis::None | AudioCausalityAxis::WidthCompatibility => h,
                AudioCausalityAxis::Height => h.narrow(2, 1, h_out)?.contiguous(s)?,
                AudioCausalityAxis::Width => h.narrow(3, 1, w_out)?.contiguous(s)?,
            };
            copy_into(s, &trimmed, out)
        })
        .map_err(Ltx25Error::from)
    }
}

#[derive(Debug, Clone)]
struct AudioDownStage {
    blocks: Vec<AudioResnetBlock>,
    attns: Vec<AudioAttnBlock>,
    downsample: Option<AudioDownsample>,
}

#[derive(Debug, Clone)]
struct AudioUpStage {
    blocks: Vec<AudioResnetBlock>,
    attns: Vec<AudioAttnBlock>,
    upsample: Option<AudioUpsample>,
}

#[derive(Debug)]
struct AudioEncoderInner {
    conv_in: AudioCausalConv2d,
    down: Vec<AudioDownStage>,
    mid_block_1: AudioResnetBlock,
    mid_attn_1: Option<AudioAttnBlock>,
    mid_block_2: AudioResnetBlock,
    norm_out: AudioNormLayer,
    conv_out: AudioCausalConv2d,
}

#[derive(Debug)]
struct AudioDecoderInner {
    conv_in: AudioCausalConv2d,
    mid_block_1: AudioResnetBlock,
    mid_attn_1: Option<AudioAttnBlock>,
    mid_block_2: AudioResnetBlock,
    /// Stored in decoder execution order: `level = num_resolutions - 1` down to `0`.
    up: Vec<AudioUpStage>,
    norm_out: AudioNormLayer,
    conv_out: AudioCausalConv2d,
}

#[derive(Debug)]
struct AudioVaeInner {
    encoder: AudioEncoderInner,
    decoder: AudioDecoderInner,
    latents_mean: WeightTensor,
    latents_std: WeightTensor,
}

fn to_strassen_err(e: Ltx25Error) -> strassen::Error {
    match e {
        Ltx25Error::Dit(se) => se,
        other => strassen::Error::Config(other.to_string()),
    }
}

// ============================================================================
// Posterior & Top-Level `AutoencoderKLLTX2Audio` (102 Tensors)
// ============================================================================

/// Diagonal Gaussian posterior returned by [`AutoencoderKLLTX2Audio::encode`].
#[derive(Debug, Clone)]
pub struct Ltx25AudioPosterior {
    pub mean: Tensor,
    pub logvar: Tensor,
}

impl Ltx25AudioPosterior {
    /// Deterministic posterior mode (`mean`, `[B, latent_channels, T_lat, mel_bins/4]`).
    #[inline]
    pub fn mode(&self) -> &Tensor {
        &self.mean
    }

    /// Reparameterized posterior sample `mean + exp(0.5 * clamp(logvar, -30, 20)) * noise`.
    pub fn sample(&self, ctx: &StepCtx, noise: &Tensor) -> Result<Tensor> {
        noise.validate_live()?;
        enforce_strict_f32(noise, "posterior sample noise")?;
        if noise.shape() != self.mean.shape() {
            return Err(Ltx25Error::Config(format!(
                "posterior sample noise shape {:?} != mean shape {:?}",
                noise.shape(),
                self.mean.shape()
            )));
        }
        let mean_v = ctx.to_host_f32(&contiguous(ctx, &self.mean)?)?;
        let lv_v = ctx.to_host_f32(&contiguous(ctx, &self.logvar)?)?;
        let eps_v = ctx.to_host_f32(&contiguous(ctx, noise)?)?;
        let mut out = Vec::with_capacity(mean_v.len());
        for i in 0..mean_v.len() {
            let std = (0.5 * lv_v[i].clamp(-30.0, 20.0)).exp();
            out.push(mean_v[i] + std * eps_v[i]);
        }
        Ok(ctx.from_host_f32(&out, self.mean.dim_vec())?)
    }
}

/// LTX-2.5 102-tensor strict-FP32 2D Causal Audio VAE (`AutoencoderKLLTX2Audio`) on `strassen::v1`.
#[derive(Debug)]
pub struct AutoencoderKLLTX2Audio {
    config: Ltx25AudioVaeConfig,
    weights: PinnedModule<AudioVaeInner>,
    manifest: WeightManifest,
}

impl AutoencoderKLLTX2Audio {
    /// Load all 102 F32 tensors cleanly via `WeightLoader` (exact bijection with LTX-2.5 checkpoint).
    pub fn load(config: Ltx25AudioVaeConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let num_res = config.ch_mult.len();
        let eps = config.norm_eps;

        let weights = loader.pinned_group("audio_vae", |w| {
            // --- 1. Latent statistics (2 tensors: latents_mean, latents_std) ---
            let latents_mean = w.tensor_dtype("latents_mean", [config.base_channels], DType::F32)?;
            let latents_std = w.tensor_dtype("latents_std", [config.base_channels], DType::F32)?;

            // --- 2. Encoder (44 tensors in canonical config) ---
            let enc_w = w.pp("encoder");
            let enc_conv_in = AudioCausalConv2d::load(
                &enc_w,
                "conv_in",
                config.in_channels,
                config.base_channels,
                3,
                config.causality_axis,
            )?;

            let mut down = Vec::with_capacity(num_res);
            let mut block_in = config.base_channels;
            let mut curr_res = config.resolution;
            for level in 0..num_res {
                let stage_w = enc_w.pp(format!("down.{level}"));
                let block_out = config.base_channels * config.ch_mult[level];
                let mut blocks = Vec::with_capacity(config.num_res_blocks);
                let mut attns = Vec::new();
                for bi in 0..config.num_res_blocks {
                    blocks.push(AudioResnetBlock::load(
                        &stage_w.pp(format!("block.{bi}")),
                        block_in,
                        block_out,
                        config.norm_type,
                        config.causality_axis,
                        eps,
                    )?);
                    block_in = block_out;
                    if config.attn_resolutions.contains(&curr_res) {
                        attns.push(AudioAttnBlock::load(
                            &stage_w.pp(format!("attn.{bi}")),
                            block_in,
                            config.norm_type,
                            eps,
                        )?);
                    }
                }
                let downsample = if level != num_res - 1 {
                    curr_res /= 2;
                    Some(AudioDownsample::load(&stage_w, block_in, config.causality_axis)?)
                } else {
                    None
                };
                down.push(AudioDownStage {
                    blocks,
                    attns,
                    downsample,
                });
            }

            let enc_mid = enc_w.pp("mid");
            let enc_mid_1 = AudioResnetBlock::load(
                &enc_mid.pp("block_1"),
                block_in,
                block_in,
                config.norm_type,
                config.causality_axis,
                eps,
            )?;
            let enc_mid_attn = if config.mid_block_add_attention {
                Some(AudioAttnBlock::load(
                    &enc_mid.pp("attn_1"),
                    block_in,
                    config.norm_type,
                    eps,
                )?)
            } else {
                None
            };
            let enc_mid_2 = AudioResnetBlock::load(
                &enc_mid.pp("block_2"),
                block_in,
                block_in,
                config.norm_type,
                config.causality_axis,
                eps,
            )?;
            let enc_norm_out =
                AudioNormLayer::load(&enc_w, "norm_out", block_in, config.norm_type, eps)?;
            let z_channels = if config.double_z {
                2 * config.latent_channels
            } else {
                config.latent_channels
            };
            let enc_conv_out = AudioCausalConv2d::load(
                &enc_w,
                "conv_out",
                block_in,
                z_channels,
                3,
                config.causality_axis,
            )?;

            let encoder = AudioEncoderInner {
                conv_in: enc_conv_in,
                down,
                mid_block_1: enc_mid_1,
                mid_attn_1: enc_mid_attn,
                mid_block_2: enc_mid_2,
                norm_out: enc_norm_out,
                conv_out: enc_conv_out,
            };

            // --- 3. Decoder (56 tensors in canonical config) ---
            let dec_w = w.pp("decoder");
            let mut dec_block_in = config.base_channels * config.ch_mult[num_res - 1];
            let dec_conv_in = AudioCausalConv2d::load(
                &dec_w,
                "conv_in",
                config.latent_channels,
                dec_block_in,
                3,
                config.causality_axis,
            )?;
            let dec_mid = dec_w.pp("mid");
            let dec_mid_1 = AudioResnetBlock::load(
                &dec_mid.pp("block_1"),
                dec_block_in,
                dec_block_in,
                config.norm_type,
                config.causality_axis,
                eps,
            )?;
            let dec_mid_attn = if config.mid_block_add_attention {
                Some(AudioAttnBlock::load(
                    &dec_mid.pp("attn_1"),
                    dec_block_in,
                    config.norm_type,
                    eps,
                )?)
            } else {
                None
            };
            let dec_mid_2 = AudioResnetBlock::load(
                &dec_mid.pp("block_2"),
                dec_block_in,
                dec_block_in,
                config.norm_type,
                config.causality_axis,
                eps,
            )?;

            let mut up = Vec::with_capacity(num_res);
            let mut dec_curr_res = config.resolution / config.downsample_factor().max(1);
            for level in (0..num_res).rev() {
                let stage_w = dec_w.pp(format!("up.{level}"));
                let block_out = config.base_channels * config.ch_mult[level];
                let mut blocks = Vec::with_capacity(config.num_res_blocks + 1);
                let mut attns = Vec::new();
                for bi in 0..=config.num_res_blocks {
                    blocks.push(AudioResnetBlock::load(
                        &stage_w.pp(format!("block.{bi}")),
                        dec_block_in,
                        block_out,
                        config.norm_type,
                        config.causality_axis,
                        eps,
                    )?);
                    dec_block_in = block_out;
                    if config.attn_resolutions.contains(&dec_curr_res) {
                        attns.push(AudioAttnBlock::load(
                            &stage_w.pp(format!("attn.{bi}")),
                            dec_block_in,
                            config.norm_type,
                            eps,
                        )?);
                    }
                }
                let upsample = if level != 0 {
                    dec_curr_res *= 2;
                    Some(AudioUpsample::load(&stage_w, dec_block_in, config.causality_axis)?)
                } else {
                    None
                };
                up.push(AudioUpStage {
                    blocks,
                    attns,
                    upsample,
                });
            }

            let dec_norm_out =
                AudioNormLayer::load(&dec_w, "norm_out", dec_block_in, config.norm_type, eps)?;
            let dec_conv_out = AudioCausalConv2d::load(
                &dec_w,
                "conv_out",
                dec_block_in,
                config.output_channels,
                3,
                config.causality_axis,
            )?;

            let decoder = AudioDecoderInner {
                conv_in: dec_conv_in,
                mid_block_1: dec_mid_1,
                mid_attn_1: dec_mid_attn,
                mid_block_2: dec_mid_2,
                up,
                norm_out: dec_norm_out,
                conv_out: dec_conv_out,
            };

            Ok(AudioVaeInner {
                encoder,
                decoder,
                latents_mean,
                latents_std,
            })
        })?;

        let manifest = loader.finish_manifest();
        Ok(Self {
            config,
            weights,
            manifest,
        })
    }

    #[inline]
    pub fn config(&self) -> &Ltx25AudioVaeConfig {
        &self.config
    }

    #[inline]
    pub fn manifest(&self) -> &WeightManifest {
        &self.manifest
    }

    /// Read stored per-channel `latents_mean` (`[base_channels]`) as `Vec<f32>`.
    pub fn latents_mean_f32(&self, ctx: &StepCtx) -> Result<Vec<f32>> {
        Ok(self.weights.with_pinned(ctx, |w| {
            ctx.to_host_f32(w.latents_mean.as_tensor())
        })?)
    }

    /// Read stored per-channel `latents_std` (`[base_channels]`) as `Vec<f32>`.
    pub fn latents_std_f32(&self, ctx: &StepCtx) -> Result<Vec<f32>> {
        Ok(self.weights.with_pinned(ctx, |w| {
            ctx.to_host_f32(w.latents_std.as_tensor())
        })?)
    }

    /// Normalize packed audio latents `[B, T, C*M]` using stored `(latents_mean, latents_std)`.
    pub fn normalize_packed(&self, ctx: &StepCtx, packed: &Tensor) -> Result<Tensor> {
        let mean = self.latents_mean_f32(ctx)?;
        let std = self.latents_std_f32(ctx)?;
        normalize_audio_latents_packed(ctx, packed, &mean, &std)
    }

    /// Denormalize packed audio latents `[B, T, C*M]` using stored `(latents_mean, latents_std)`.
    pub fn denormalize_packed(&self, ctx: &StepCtx, packed: &Tensor) -> Result<Tensor> {
        let mean = self.latents_mean_f32(ctx)?;
        let std = self.latents_std_f32(ctx)?;
        denormalize_audio_latents_packed(ctx, packed, &mean, &std)
    }

    /// Encode stereo log-mel spectrogram `[B, in_channels, T_mel, mel_bins]` (`DType::F32`) into
    /// [`Ltx25AudioPosterior`] (`mean` and `logvar`, each `[B, latent_channels, T_lat, mel_bins/4]`).
    pub fn encode(&self, ctx: &StepCtx, mel: &Tensor) -> Result<Ltx25AudioPosterior> {
        mel.validate_live()?;
        enforce_strict_f32(mel, "encode input")?;
        if mel.ndim() != 4 {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio::encode expects 4D [B, C, T, M], got {:?}",
                mel.shape()
            )));
        }
        let (b, c, t, m) = (mel.dim(0)?, mel.dim(1)?, mel.dim(2)?, mel.dim(3)?);
        if b == 0 || t == 0 || m == 0 {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio::encode dimensions must all be > 0, got {:?}",
                mel.shape()
            )));
        }
        if c != self.config.in_channels {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio::encode channels ({c}) != configured in_channels ({})",
                self.config.in_channels
            )));
        }
        let factor = self.config.downsample_factor();
        if m < factor {
            return Err(Ltx25Error::Grid(format!(
                "AutoencoderKLLTX2Audio::encode mel_bins ({m}) must be >= downsample_factor ({factor})"
            )));
        }

        // Compute exact latent spatial dimensions `(t_lat, m_lat)` across all downsample stages
        // so the entire encoder executes inside bounded scratch scopes without leaking 4D intermediates.
        let mut t_lat = t;
        let mut m_lat = m;
        for _ in 0..self.config.ch_mult.len().saturating_sub(1) {
            let (pl, pr, pt, pb) = match self.config.causality_axis {
                AudioCausalityAxis::None => (0usize, 1usize, 0usize, 1usize),
                AudioCausalityAxis::Width => (2, 0, 0, 1),
                AudioCausalityAxis::Height => (0, 1, 2, 0),
                AudioCausalityAxis::WidthCompatibility => (1, 0, 0, 1),
            };
            let h_num = t_lat + pt + pb;
            let w_num = m_lat + pl + pr;
            if h_num < 3 || w_num < 3 {
                return Err(Ltx25Error::Grid(format!(
                    "AutoencoderKLLTX2Audio::encode input ({t}, {m}) too small for {} downsample stages",
                    self.config.ch_mult.len().saturating_sub(1)
                )));
            }
            t_lat = (h_num - 3) / 2 + 1;
            m_lat = (w_num - 3) / 2 + 1;
        }

        let lc = self.config.latent_channels;
        let mut mean = ctx.alloc([b, lc, t_lat, m_lat], DType::F32)?;
        let mut logvar = ctx.alloc([b, lc, t_lat, m_lat], DType::F32)?;

        self.weights.with_pinned(ctx, |w| {
            let enc = &w.encoder;
            ctx.scope(|s| {
                let mut h = enc.conv_in.forward(s, mel).map_err(to_strassen_err)?;
                for stage in &enc.down {
                    for (bi, blk) in stage.blocks.iter().enumerate() {
                        h = blk.forward(s, &h).map_err(to_strassen_err)?;
                        if let Some(attn) = stage.attns.get(bi) {
                            h = attn.forward(s, &h).map_err(to_strassen_err)?;
                        }
                    }
                    if let Some(ref ds) = stage.downsample {
                        h = ds.forward(s, &h).map_err(to_strassen_err)?;
                    }
                }
                h = enc.mid_block_1.forward(s, &h).map_err(to_strassen_err)?;
                if let Some(ref attn) = enc.mid_attn_1 {
                    h = attn.forward(s, &h).map_err(to_strassen_err)?;
                }
                h = enc.mid_block_2.forward(s, &h).map_err(to_strassen_err)?;
                h = enc.norm_out.forward(s, &h, true).map_err(to_strassen_err)?;
                let moments = enc.conv_out.forward(s, &h).map_err(to_strassen_err)?;

                if self.config.double_z {
                    let m_slice = moments.narrow(1, 0, lc)?.contiguous(s)?;
                    let lv_slice = moments.narrow(1, lc, lc)?.contiguous(s)?;
                    copy_into(s, &m_slice, &mut mean)?;
                    copy_into(s, &lv_slice, &mut logvar)?;
                } else {
                    copy_into(s, &moments, &mut mean)?;
                    let zeros = s.from_host_f32(&vec![0.0f32; moments.numel()], moments.dim_vec())?;
                    copy_into(s, &zeros, &mut logvar)?;
                }
                Ok(())
            })
        })?;

        Ok(Ltx25AudioPosterior { mean, logvar })
    }

    /// Encode stereo log-mel `[B, in_channels, T_mel, mel_bins]` -> posterior mode -> patchify ->
    /// normalize via `(latents_mean, latents_std)` -> `[B, T_lat, latent_channels * (mel_bins / 4)]`.
    pub fn encode_mode_normalized(&self, ctx: &StepCtx, mel: &Tensor) -> Result<Tensor> {
        let posterior = self.encode(ctx, mel)?;
        let packed = patchify_audio_latents(ctx, posterior.mode())?;
        self.normalize_packed(ctx, &packed)
    }

    /// Decode **denormalized** 4D audio latents `[B, latent_channels, T_lat, M_lat]` (`DType::F32`)
    /// into stereo log-mel spectrogram `[B, output_channels, target_frames, mel_bins]` (`DType::F32`).
    ///
    /// Matches Diffusers `LTX2AudioDecoder.forward` including exact causal target-frame computation
    /// (`target_frames = max(frames * 4 - 3, 1)`) and final crop/zero-pad alignment.
    pub fn decode(&self, ctx: &StepCtx, latents: &Tensor) -> Result<Tensor> {
        latents.validate_live()?;
        enforce_strict_f32(latents, "decode input")?;
        if latents.ndim() != 4 {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio::decode expects 4D [B, C, T, M], got {:?}",
                latents.shape()
            )));
        }
        let (b, c, frames, mel_lat) = (
            latents.dim(0)?,
            latents.dim(1)?,
            latents.dim(2)?,
            latents.dim(3)?,
        );
        if b == 0 || frames == 0 || mel_lat == 0 {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio::decode dimensions must all be > 0, got {:?}",
                latents.shape()
            )));
        }
        if c != self.config.latent_channels {
            return Err(Ltx25Error::Config(format!(
                "AutoencoderKLLTX2Audio::decode channels ({c}) != configured latent_channels ({})",
                self.config.latent_channels
            )));
        }

        let factor = self.config.downsample_factor();
        let target_frames_raw = frames
            .checked_mul(factor)
            .ok_or_else(|| Ltx25Error::Config("AudioDecoder target_frames overflow".into()))?;
        let target_frames = match self.config.causality_axis {
            AudioCausalityAxis::Height => target_frames_raw.saturating_sub(factor - 1).max(1),
            AudioCausalityAxis::None
            | AudioCausalityAxis::Width
            | AudioCausalityAxis::WidthCompatibility => target_frames_raw,
        };
        let target_channels = self.config.output_channels;
        let target_mel_bins = self.config.mel_bins;

        let decoded = self.weights.with_pinned(ctx, |w| {
            let dec = &w.decoder;
            ctx.scoped_out([b, target_channels, target_frames, target_mel_bins], DType::F32, |s, out| {
                let mut h = dec.conv_in.forward(s, latents).map_err(to_strassen_err)?;
                h = dec.mid_block_1.forward(s, &h).map_err(to_strassen_err)?;
                if let Some(ref attn) = dec.mid_attn_1 {
                    h = attn.forward(s, &h).map_err(to_strassen_err)?;
                }
                h = dec.mid_block_2.forward(s, &h).map_err(to_strassen_err)?;

                for stage in &dec.up {
                    for (bi, blk) in stage.blocks.iter().enumerate() {
                        h = blk.forward(s, &h).map_err(to_strassen_err)?;
                        if let Some(attn) = stage.attns.get(bi) {
                            h = attn.forward(s, &h).map_err(to_strassen_err)?;
                        }
                    }
                    if let Some(ref us) = stage.upsample {
                        h = us.forward(s, &h).map_err(to_strassen_err)?;
                    }
                }

                h = dec.norm_out.forward(s, &h, true).map_err(to_strassen_err)?;
                let raw = dec.conv_out.forward(s, &h).map_err(to_strassen_err)?;

                let cur_t = raw.dim(2)?;
                let cur_f = raw.dim(3)?;
                let crop_t = cur_t.min(target_frames);
                let crop_f = cur_f.min(target_mel_bins);
                let mut cropped = raw
                    .narrow(1, 0, target_channels)?
                    .narrow(2, 0, crop_t)?
                    .narrow(3, 0, crop_f)?
                    .contiguous(s)?;

                let pad_t = target_frames.saturating_sub(crop_t);
                let pad_f = target_mel_bins.saturating_sub(crop_f);
                if pad_t > 0 || pad_f > 0 {
                    cropped = zero_pad_4d(s, &cropped, 0, pad_f, 0, pad_t).map_err(to_strassen_err)?;
                }
                copy_into(s, &cropped, out)
            })
        })?;

        Ok(decoded)
    }

    /// Decode **normalized packed** 3D audio latents `[B, T_lat, latent_channels * latent_mel_bins]`
    /// by denormalizing -> unpatchifying -> [`AutoencoderKLLTX2Audio::decode`].
    pub fn decode_packed_normalized(&self, ctx: &StepCtx, packed: &Tensor) -> Result<Tensor> {
        let denorm = self.denormalize_packed(ctx, packed)?;
        let latents_4d = unpatchify_audio_latents(
            ctx,
            &denorm,
            self.config.latent_channels,
            self.config.latent_mel_bins(),
        )?;
        self.decode(ctx, &latents_4d)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use strassen::{QuantLane, SmArch};
    use strassen::engine::Engine;
    use tensorfs::format::{Body, ClassRef, Config, Dtype as TfsDtype, Location, Tensor as TfsTensor};

    #[test]
    fn canonical_audio_vae_manifest_exact_102_bijection_with_inspect_json() {
        let inspect: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tensorfs-tools/vectors/ltx-2.5-headers/lightricks-ltx-2.5-0.1.0-bf16.inspect.json"
        ))
        .expect("valid lightricks-ltx-2.5-0.1.0-bf16.inspect.json");

        let entry = inspect["components"]
            .as_array()
            .expect("components array")
            .iter()
            .find(|c| c["name"].as_str() == Some("audio_vae"))
            .expect("audio_vae component in inspect.json");

        let config_map: Config =
            serde_json::from_value(entry["config"].clone()).expect("valid audio_vae Config map");
        let tfs_tensors: Vec<TfsTensor> = entry["tensors"]
            .as_array()
            .expect("tensors array")
            .iter()
            .map(|t| {
                let dtype = match t["dtype"].as_str().expect("dtype") {
                    "F32" => TfsDtype::F32,
                    "BF16" => TfsDtype::BF16,
                    "F16" => TfsDtype::F16,
                    other => panic!("unexpected dtype {other}"),
                };
                let shape: Vec<u64> = t["shape"]
                    .as_array()
                    .expect("shape")
                    .iter()
                    .map(|v| v.as_u64().expect("dim"))
                    .collect();
                let length = dtype.byte_len(&shape).unwrap_or(0);
                TfsTensor {
                    key: t["key"].as_str().expect("key").to_string(),
                    dtype,
                    shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length,
                    }),
                }
            })
            .collect();

        assert_eq!(tfs_tensors.len(), LTX25_AUDIO_VAE_TENSOR_COUNT);

        let comp = Component {
            name: "audio_vae".into(),
            class: ClassRef::new("diffusers", "0.40.0.dev0", "AutoencoderKLLTX2Audio"),
            config: config_map,
            tensors: tfs_tensors.clone(),
            assets: BTreeMap::new(),
            config_file: None,
        };
        assert!(looks_like_ltx25_audio_vae_component(&comp));

        let inferred = Ltx25AudioVaeConfig::from_component(&comp).expect("from_component");
        assert_eq!(inferred, Ltx25AudioVaeConfig::ltx25());

        let manifest = inferred.manifest().expect("manifest");
        assert_eq!(manifest.weights.len(), LTX25_AUDIO_VAE_TENSOR_COUNT);

        let enc_count = manifest
            .weights
            .iter()
            .filter(|w| w.key.starts_with("encoder."))
            .count();
        let dec_count = manifest
            .weights
            .iter()
            .filter(|w| w.key.starts_with("decoder."))
            .count();
        let stats_count = manifest
            .weights
            .iter()
            .filter(|w| w.key == "latents_mean" || w.key == "latents_std")
            .count();
        assert_eq!(enc_count, LTX25_AUDIO_VAE_ENCODER_TENSOR_COUNT);
        assert_eq!(dec_count, LTX25_AUDIO_VAE_DECODER_TENSOR_COUNT);
        assert_eq!(stats_count, LTX25_AUDIO_VAE_STATS_TENSOR_COUNT);

        let expected: BTreeMap<String, Vec<u64>> = tfs_tensors
            .iter()
            .map(|t| (t.key.clone(), t.shape.clone()))
            .collect();
        let actual: BTreeMap<String, Vec<u64>> = manifest
            .weights
            .iter()
            .map(|w| {
                assert_eq!(w.dtype, DType::F32, "key {} must be F32", w.key);
                (w.key.clone(), w.shape.to_u64_vec())
            })
            .collect();

        assert_eq!(actual.len(), expected.len());
        for (k, exp_shape) in &expected {
            let act_shape = actual
                .get(k)
                .unwrap_or_else(|| panic!("manifest missing audio_vae key {k:?}"));
            assert_eq!(act_shape, exp_shape, "shape mismatch for key {k:?}");
        }
        for k in actual.keys() {
            assert!(expected.contains_key(k), "unexpected extra audio_vae key {k:?}");
        }

        // Cross-check identical 102/102 bijection against `crates/tensorfs-tools/families/ltx-2-5.json`.
        let family_json: serde_json::Value =
            serde_json::from_str(include_str!("../../../tensorfs-tools/families/ltx-2-5.json"))
                .expect("valid ltx-2-5.json family spec");
        let family_map: BTreeMap<String, Vec<u64>> = family_json["components"]["audio_vae"]["keys"]
            .as_array()
            .expect("audio_vae family keys")
            .iter()
            .map(|entry| {
                let pair = entry.as_array().unwrap();
                let name = pair[0].as_str().unwrap().to_owned();
                let shape: Vec<u64> = pair[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                (name, shape)
            })
            .collect();
        assert_eq!(actual, family_map);
    }

    #[test]
    fn tiny_audio_vae_non_causal_and_width_causal_axes_work() {
        for axis in [
            AudioCausalityAxis::None,
            AudioCausalityAxis::Width,
            AudioCausalityAxis::WidthCompatibility,
        ] {
            let mut cfg = Ltx25AudioVaeConfig::tiny_for_test();
            cfg.causality_axis = axis;
            let engine = Engine::cpu(SmArch::Sm89);
            let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 11);
            let vae = AutoencoderKLLTX2Audio::load(cfg, &loader).expect("load");
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).expect("ctx");
            let mel = ctx.from_host_f32(&vec![0.1f32; 2 * 16 * 16], [1, 2, 16, 16]).unwrap();
            let post = vae.encode(&ctx, &mel).expect("encode");
            assert_eq!(post.mode().dim(2).unwrap(), 4);
            let dec = vae.decode(&ctx, post.mode()).expect("decode");
            assert_eq!(dec.dim(0).unwrap(), 1);
            assert_eq!(dec.dim(1).unwrap(), 2);
            // Non-Height causality does not trim height: target_frames == frames * factor == 16.
            assert_eq!(dec.dim(2).unwrap(), 16);
            assert_eq!(dec.dim(3).unwrap(), 16);
            assert!(ctx.to_host_f32(&dec).unwrap().iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn tiny_audio_vae_encode_decode_and_patchify_roundtrip_cpu() {
        let cfg = Ltx25AudioVaeConfig::tiny_for_test();
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let vae = AutoencoderKLLTX2Audio::load(cfg.clone(), &loader).expect("load tiny audio vae");
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 8 * 1024 * 1024).expect("step ctx");

        // Stereo log-mel input [B=1, C=2, T=17, M=16]:
        // After 2 causal strided-2 downsamples: T: 17 -> 9 -> 5; M: 16 -> 8 -> 4.
        let mel_vals: Vec<f32> = (0..(2 * 17 * 16))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let mel = ctx.from_host_f32(&mel_vals, [1, 2, 17, 16]).expect("mel");

        let cursor_before_encode = ctx.scratch().cursor();
        let posterior = vae.encode(&ctx, &mel).expect("encode");
        let retained_encode_bytes = ctx.scratch().cursor() - cursor_before_encode;
        assert_eq!(posterior.mode().shape(), &[1, 2, 5, 4]);
        assert_eq!(posterior.logvar.shape(), &[1, 2, 5, 4]);
        assert_eq!(posterior.mode().dtype(), DType::F32);
        // Only `mean` and `logvar` (2 * 256B-aligned 160B = 512B) should remain in outer scratch,
        // NOT any intermediate 4D F32 encoder feature maps.
        assert!(
            retained_encode_bytes <= 1024,
            "encode leaked intermediate activations into outer StepCtx: retained {retained_encode_bytes} B"
        );

        let mean_vals = ctx.to_host_f32(posterior.mode()).expect("mean host");
        assert!(mean_vals.iter().all(|v| v.is_finite()));

        // Sample with zero noise equals mode exactly.
        let zeros = ctx.from_host_f32(&vec![0.0f32; mean_vals.len()], [1, 2, 5, 4]).unwrap();
        let sampled_zero = posterior.sample(&ctx, &zeros).expect("sample zero noise");
        assert_eq!(ctx.to_host_f32(&sampled_zero).unwrap(), mean_vals);

        // Patchify -> unpatchify exact bit-for-bit inverse.
        let packed = patchify_audio_latents(&ctx, posterior.mode()).expect("patchify");
        assert_eq!(packed.shape(), &[1, 5, 8]); // 2 * 4 = 8 == base_channels
        let unpacked = unpatchify_audio_latents(&ctx, &packed, 2, 4).expect("unpatchify");
        assert_eq!(ctx.to_host_f32(&unpacked).unwrap(), mean_vals);

        // Normalize -> denormalize exact round-trip.
        let mean_stat = vec![0.25f32; 8];
        let std_stat = vec![1.5f32; 8];
        let norm = normalize_audio_latents_packed(&ctx, &packed, &mean_stat, &std_stat).unwrap();
        let denorm = denormalize_audio_latents_packed(&ctx, &norm, &mean_stat, &std_stat).unwrap();
        for (&a, &b) in ctx
            .to_host_f32(&packed)
            .unwrap()
            .iter()
            .zip(ctx.to_host_f32(&denorm).unwrap().iter())
        {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        // Decode [1, 2, 5, 4] -> target_frames = 5*4 - 3 = 17, mel_bins = 16!
        let recon = vae.decode(&ctx, posterior.mode()).expect("decode");
        assert_eq!(recon.shape(), &[1, 2, 17, 16]);
        assert_eq!(recon.dtype(), DType::F32);
        let recon_vals = ctx.to_host_f32(&recon).expect("recon host");
        assert!(recon_vals.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn audio_vae_rejects_invalid_configs_and_inputs() {
        // Causal + GroupNorm must be rejected loudly.
        let mut bad_gn = Ltx25AudioVaeConfig::tiny_for_test();
        bad_gn.norm_type = AudioNormType::Group;
        bad_gn.causality_axis = AudioCausalityAxis::Height;
        assert!(bad_gn.validate().is_err());

        // Zero channels / non-divisible mel_bins rejected.
        let mut bad_mel = Ltx25AudioVaeConfig::tiny_for_test();
        bad_mel.mel_bins = 15;
        assert!(bad_mel.validate().is_err());

        let mut bad_eps = Ltx25AudioVaeConfig::tiny_for_test();
        bad_eps.norm_eps = 0.0;
        assert!(bad_eps.validate().is_err());

        // Runtime input validation: BF16 input rejected loudly (strict F32), wrong channels rejected.
        let cfg = Ltx25AudioVaeConfig::tiny_for_test();
        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 7);
        let vae = AutoencoderKLLTX2Audio::load(cfg, &loader).expect("load");
        let ctx = StepCtx::with_engine(Arc::clone(&engine), 2 * 1024 * 1024).expect("ctx");

        let bf16_in = ctx.from_host_f32_as_bf16(&vec![0.0; 2 * 8 * 16], [1, 2, 8, 16]).unwrap();
        assert!(vae.encode(&ctx, &bf16_in).is_err());

        let wrong_ch = ctx.from_host_f32(&vec![0.0; 3 * 8 * 16], [1, 3, 8, 16]).unwrap();
        assert!(vae.encode(&ctx, &wrong_ch).is_err());

        let wrong_rank = ctx.from_host_f32(&vec![0.0; 2 * 8 * 16], [2, 8, 16]).unwrap();
        assert!(vae.decode(&ctx, &wrong_rank).is_err());

        // Zero-dim and invalid-eps negative checks on all public 2D/packed helpers.
        let zero_c_4d = ctx.alloc([1, 0, 4, 4], DType::F32).unwrap();
        assert!(audio_pixel_norm_2d(&ctx, &zero_c_4d, 1e-6, false).is_err());
        assert!(upsample_nearest_2x_f32(&ctx, &zero_c_4d).is_err());
        assert!(patchify_audio_latents(&ctx, &zero_c_4d).is_err());

        let valid_4d = ctx.from_host_f32(&[1.0; 2 * 4 * 4], [1, 2, 4, 4]).unwrap();
        assert!(audio_pixel_norm_2d(&ctx, &valid_4d, 0.0, false).is_err());
        assert!(audio_pixel_norm_2d(&ctx, &valid_4d, -1e-6, false).is_err());
        assert!(audio_pixel_norm_2d(&ctx, &valid_4d, f32::NAN, false).is_err());
        assert!(audio_pixel_norm_2d(&ctx, &valid_4d, f32::INFINITY, false).is_err());

        let zero_d_3d = ctx.alloc([1, 4, 0], DType::F32).unwrap();
        assert!(normalize_audio_latents_packed(&ctx, &zero_d_3d, &[], &[]).is_err());
        assert!(denormalize_audio_latents_packed(&ctx, &zero_d_3d, &[], &[]).is_err());
        assert!(unpatchify_audio_latents(&ctx, &zero_d_3d, 0, 4).is_err());
        let zero_t_3d = ctx.alloc([1, 0, 8], DType::F32).unwrap();
        assert!(unpatchify_audio_latents(&ctx, &zero_t_3d, 2, 4).is_err());
    }
}
