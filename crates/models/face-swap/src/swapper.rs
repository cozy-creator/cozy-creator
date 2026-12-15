//! Pluggable competing face-swap backends and explicit commercial-license provenance gating.
//!
//! Enforces Owner Decision (2026-12-12, `cozy-creator#4347`):
//! - Every backend declares an explicit [`WeightLicenseClass`] (`CommercialSafe` vs
//!   `NonCommercialResearch`) carried from its checkpoint metadata.
//! - [`SwapPolicy`] defaults to `require_commercial_safe: true`, loudly refusing any
//!   `NonCommercialResearch` backend (e.g., `InSwapper-128`, `HyperSwap-256`) with
//!   [`FaceSwapError::LicenseRefused`] unless explicitly opted in for local/research runs.
//! - Provides two competing native implementations of [`FaceSwapBackend`]:
//!   1. [`DiffusionFaceSwapBackend`] (`CommercialSafe` by default): wraps any native multi-ref
//!      Strassen diffusion refiner for masked aligned-crop inpainting (photoreal + anime/painterly).
//!   2. [`AdaInLatentSwapper`] (`HyperSwap-256` / `InSwapper-128` class): native Strassen U-Net
//!      encoder + AdaIN residual identity-injection blocks (conditioned on L2-normalized 512-D
//!      identity embedding `W_id(e) -> (gamma, beta)`) + upsampling decoder + `tanh` RGB output.

use std::sync::Arc;

use face_detailer::FeatheredMask;
use serde::{Deserialize, Serialize};
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::nn::{self, Conv2dConfig};
use strassen::v1::tensor::{DType, Layout, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader, WeightManifest};
use strassen_media::{
    RgbImage, RoundingMode, nchw_f32_to_rgb8, resize_bilinear_rgb8, rgb8_to_nchw_neg1_1,
};

use crate::align::AlignTemplate;
use crate::embedder::{l2_normalize_vec, load_conv2d_f32, load_linear_f32};
use crate::occluder::{OccluderMaskConfig, build_landmark_hull_mask};
use crate::{FaceSwapError, Result};

const DEFAULT_SWAPPER_SCRATCH_BYTES: usize = 128 * 1024 * 1024;
const LEAKY_RELU_SLOPE: f32 = 0.1;

// ============================================================================
// Commercial-License Provenance Policy Gate
// ============================================================================

/// Explicit commercial-license provenance classification for face-swap and embedder checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightLicenseClass {
    /// Commercially deployable weights / pipelines (MIT, Apache-2.0, BSD, or Cozy-owned weights).
    CommercialSafe,
    /// Non-commercial / research-only weights (e.g. InsightFace `InSwapper-128`, `HyperSwap-256`).
    /// Refused loudly by [`SwapPolicy::default`] unless explicitly opted in for local/research use.
    NonCommercialResearch,
}

/// Runtime commercial-license provenance gate enforced before executing any face swap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwapPolicy {
    /// When `true` (default), loudly refuses any backend carrying
    /// [`WeightLicenseClass::NonCommercialResearch`] weights with
    /// [`FaceSwapError::LicenseRefused`]. Set to `false` only for explicit local/research opt-in.
    pub require_commercial_safe: bool,
}

impl Default for SwapPolicy {
    fn default() -> Self {
        Self {
            require_commercial_safe: true,
        }
    }
}

impl SwapPolicy {
    /// Strict production policy requiring [`WeightLicenseClass::CommercialSafe`] weights.
    pub const fn commercial_only() -> Self {
        Self {
            require_commercial_safe: true,
        }
    }

    /// Explicit local/research opt-in policy permitting [`WeightLicenseClass::NonCommercialResearch`]
    /// backends for benchmarking and evaluation.
    pub const fn allow_non_commercial_research() -> Self {
        Self {
            require_commercial_safe: false,
        }
    }

    /// Enforce this policy against an explicit `(model_name, license)` pair.
    pub fn check_license(&self, model_name: &str, license: WeightLicenseClass) -> Result<()> {
        if self.require_commercial_safe && license != WeightLicenseClass::CommercialSafe {
            return Err(FaceSwapError::LicenseRefused {
                model: model_name.to_owned(),
                license,
                reason: "SwapPolicy.require_commercial_safe is true; set \
                         SwapPolicy::allow_non_commercial_research() explicitly for local/research use"
                    .to_owned(),
            });
        }
        Ok(())
    }

    /// Enforce this policy against a [`FaceSwapBackend`].
    pub fn check_backend(&self, backend: &dyn FaceSwapBackend) -> Result<()> {
        self.check_license(backend.name(), backend.license_class())
    }
}

// ============================================================================
// Pluggable `FaceSwapBackend` Trait
// ============================================================================

/// Pluggable aligned-face swap backend trait for head-to-head benchmarking of competing pipelines.
pub trait FaceSwapBackend {
    /// Human-readable backend / checkpoint name for provenance logging and error reporting.
    fn name(&self) -> &str;

    /// Commercial license classification of this backend's weights.
    fn license_class(&self) -> WeightLicenseClass;

    /// Canonical 5-point alignment template expected by this backend.
    fn align_template(&self) -> AlignTemplate;

    /// Canonical aligned square crop resolution expected by this backend (e.g. `128`, `256`, `512`).
    fn crop_size(&self) -> usize;

    /// Swap the identity represented by `(source_embedding, source_crop)` onto `target_aligned`,
    /// returning an RGB8 image of the same aligned crop dimensions.
    fn swap_aligned_face(
        &self,
        target_aligned: &RgbImage,
        source_embedding: &[f32],
        source_crop: &RgbImage,
    ) -> Result<RgbImage>;
}

// ============================================================================
// Backend 1: `DiffusionFaceSwapBackend` (Commercially Clean Multi-Ref Diffusion)
// ============================================================================

/// Callback trait implemented by any native multi-ref Strassen diffusion refiner
/// (`Qwen-Image-2.1`, `FLUX.3-Klein`, `Fibo-2`, `MiniMax-H3-Image`, etc.) to run masked zoomed
/// inpainting on an aligned `256–512 px` face crop conditioned on the tight reference face crop.
pub trait AlignedDiffusionRefiner {
    /// Refine / swap identity onto `target_aligned` inside `mask`, conditioned on `source_crop`
    /// and `source_embedding`.
    fn refine_aligned_face(
        &self,
        target_aligned: &RgbImage,
        mask: &FeatheredMask,
        source_crop: &RgbImage,
        source_embedding: &[f32],
    ) -> Result<RgbImage>;
}

/// Closure adapter implementing [`AlignedDiffusionRefiner`].
pub struct FnAlignedDiffusionRefiner<F>(pub F);

impl<F> AlignedDiffusionRefiner for FnAlignedDiffusionRefiner<F>
where
    F: Fn(&RgbImage, &FeatheredMask, &RgbImage, &[f32]) -> Result<RgbImage>,
{
    fn refine_aligned_face(
        &self,
        target_aligned: &RgbImage,
        mask: &FeatheredMask,
        source_crop: &RgbImage,
        source_embedding: &[f32],
    ) -> Result<RgbImage> {
        (self.0)(target_aligned, mask, source_crop, source_embedding)
    }
}

/// Commercially clean diffusion face-swap backend wrapping any [`AlignedDiffusionRefiner`].
///
/// Operates on aligned `256–512 px` face crops with an anatomical landmark-hull inpaint mask
/// conditioned on the tight reference face crop — preserving photoreal, anime, and painterly
/// styles without non-commercial swapper weights.
#[derive(Debug, Clone)]
pub struct DiffusionFaceSwapBackend<R> {
    model_name: String,
    license_class: WeightLicenseClass,
    align_template: AlignTemplate,
    crop_size: usize,
    mask_config: OccluderMaskConfig,
    refiner: R,
}

impl<R: AlignedDiffusionRefiner> DiffusionFaceSwapBackend<R> {
    /// Create a commercially clean [`DiffusionFaceSwapBackend`] at `crop_size` (e.g. `256` or `512`).
    pub fn new(model_name: impl Into<String>, crop_size: usize, refiner: R) -> Result<Self> {
        if crop_size == 0 {
            return Err(FaceSwapError::Config(
                "DiffusionFaceSwapBackend crop_size must be non-zero".into(),
            ));
        }
        Ok(Self {
            model_name: model_name.into(),
            license_class: WeightLicenseClass::CommercialSafe,
            align_template: AlignTemplate::HyperSwap256,
            crop_size,
            mask_config: OccluderMaskConfig::default(),
            refiner,
        })
    }

    /// Override the alignment template (defaults to [`AlignTemplate::HyperSwap256`]).
    pub fn with_align_template(mut self, template: AlignTemplate) -> Self {
        self.align_template = template;
        self
    }

    /// Override the inpaint hull mask configuration.
    pub fn with_mask_config(mut self, mask_config: OccluderMaskConfig) -> Result<Self> {
        mask_config.validate()?;
        self.mask_config = mask_config;
        Ok(self)
    }

    /// Override the checkpoint license classification (defaults to [`WeightLicenseClass::CommercialSafe`]).
    pub fn with_license_class(mut self, license_class: WeightLicenseClass) -> Self {
        self.license_class = license_class;
        self
    }
}

impl<R: AlignedDiffusionRefiner> FaceSwapBackend for DiffusionFaceSwapBackend<R> {
    fn name(&self) -> &str {
        &self.model_name
    }

    fn license_class(&self) -> WeightLicenseClass {
        self.license_class
    }

    fn align_template(&self) -> AlignTemplate {
        self.align_template
    }

    fn crop_size(&self) -> usize {
        self.crop_size
    }

    fn swap_aligned_face(
        &self,
        target_aligned: &RgbImage,
        source_embedding: &[f32],
        source_crop: &RgbImage,
    ) -> Result<RgbImage> {
        if target_aligned.width == 0 || target_aligned.height == 0 {
            return Err(FaceSwapError::Geometry(
                "DiffusionFaceSwapBackend received empty target_aligned image".into(),
            ));
        }
        if source_crop.width == 0 || source_crop.height == 0 {
            return Err(FaceSwapError::Geometry(
                "DiffusionFaceSwapBackend received empty source_crop image".into(),
            ));
        }
        let work_target = if target_aligned.width == self.crop_size
            && target_aligned.height == self.crop_size
        {
            target_aligned.clone()
        } else {
            let data = resize_bilinear_rgb8(
                &target_aligned.data,
                target_aligned.width,
                target_aligned.height,
                self.crop_size,
                self.crop_size,
                RoundingMode::HalfAwayFromZero,
            )?;
            RgbImage::new(self.crop_size, self.crop_size, data)?
        };

        let dst_lm = self.align_template.landmarks_for_size(self.crop_size)?;
        let mask =
            build_landmark_hull_mask(self.crop_size, self.crop_size, &dst_lm, &self.mask_config)?;
        let swapped = self
            .refiner
            .refine_aligned_face(&work_target, &mask, source_crop, source_embedding)?;

        if swapped.width == 0 || swapped.height == 0 {
            return Err(FaceSwapError::Backend(format!(
                "DiffusionFaceSwapBackend '{}' returned an empty image",
                self.model_name
            )));
        }
        if swapped.width == target_aligned.width && swapped.height == target_aligned.height {
            Ok(swapped)
        } else {
            let data = resize_bilinear_rgb8(
                &swapped.data,
                swapped.width,
                swapped.height,
                target_aligned.width,
                target_aligned.height,
                RoundingMode::HalfAwayFromZero,
            )?;
            Ok(RgbImage::new(
                target_aligned.width,
                target_aligned.height,
                data,
            )?)
        }
    }
}

// ============================================================================
// Backend 2: Native Strassen `AdaInLatentSwapper` (`HyperSwap-256` / `InSwapper-128` Class)
// ============================================================================

/// Checkpoint configuration for the native Strassen [`AdaInLatentSwapper`].
///
/// Explicitly carries [`WeightLicenseClass`] provenance metadata loaded from the checkpoint config
/// so [`SwapPolicy`] enforces commercial safety at runtime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaInSwapperConfig {
    /// Checkpoint identifier (e.g. `"hyperswap-256"`, `"inswapper-128"`, `"cozy-adain-swap-256"`).
    pub model_name: String,
    /// Explicit license class of the checkpoint weights.
    pub license_class: WeightLicenseClass,
    /// Aligned square input/output resolution (`128` for InSwapper, `256` for HyperSwap).
    pub input_size: usize,
    /// Canonical 5-point alignment template expected by this checkpoint.
    pub align_template: AlignTemplate,
    /// Input L2-normalized face identity embedding dimension (standard `512`).
    pub embedding_dim: usize,
    /// Base channel count after the encoder stem (doubles per downsample up to `max_channels`).
    pub base_channels: usize,
    /// Maximum bottleneck channel cap (e.g. `512` for full, `32` for tiny tests).
    pub max_channels: usize,
    /// Number of stride-2 encoder downsampling (and matching U-Net decoder upsampling) stages.
    pub num_downsamples: usize,
    /// Number of AdaIN residual identity-injection blocks at the bottleneck.
    pub num_adain_blocks: usize,
    /// Numerical epsilon for 2D InstanceNorm inside AdaIN (default `1e-5`).
    pub adain_eps: f32,
}

impl AdaInSwapperConfig {
    /// `HyperSwap-256` class architecture (`256×256`, `512-D` identity, 6 AdaIN blocks).
    /// Marked [`WeightLicenseClass::NonCommercialResearch`] so commercial deployments refuse it
    /// unless explicitly opted in.
    pub fn hyperswap_256() -> Self {
        Self {
            model_name: "hyperswap-256".to_owned(),
            license_class: WeightLicenseClass::NonCommercialResearch,
            input_size: 256,
            align_template: AlignTemplate::HyperSwap256,
            embedding_dim: 512,
            base_channels: 64,
            max_channels: 512,
            num_downsamples: 3,
            num_adain_blocks: 6,
            adain_eps: 1e-5,
        }
    }

    /// `InSwapper-128` class architecture (`128×128`, `512-D` identity, 6 AdaIN blocks).
    /// Marked [`WeightLicenseClass::NonCommercialResearch`].
    pub fn inswapper_128() -> Self {
        Self {
            model_name: "inswapper-128".to_owned(),
            license_class: WeightLicenseClass::NonCommercialResearch,
            input_size: 128,
            align_template: AlignTemplate::InSwapper128,
            embedding_dim: 512,
            base_channels: 64,
            max_channels: 512,
            num_downsamples: 3,
            num_adain_blocks: 6,
            adain_eps: 1e-5,
        }
    }

    /// Clean-room commercially trained `256×256` AdaIN latent swapper config
    /// ([`WeightLicenseClass::CommercialSafe`]).
    pub fn commercial_256(model_name: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
            license_class: WeightLicenseClass::CommercialSafe,
            ..Self::hyperswap_256()
        }
    }

    /// Compact `64×64` test configuration with configurable [`WeightLicenseClass`] for fast CPU
    /// unit tests and license-gate verification.
    pub fn tiny(model_name: impl Into<String>, license_class: WeightLicenseClass) -> Self {
        Self {
            model_name: model_name.into(),
            license_class,
            input_size: 64,
            align_template: AlignTemplate::HyperSwap256,
            embedding_dim: 512,
            base_channels: 8,
            max_channels: 32,
            num_downsamples: 2,
            num_adain_blocks: 2,
            adain_eps: 1e-5,
        }
    }

    /// Required input spatial divisibility (`2^num_downsamples`).
    #[inline]
    pub fn spatial_divisor(&self) -> usize {
        1usize.checked_shl(self.num_downsamples as u32).unwrap_or(1)
    }

    /// Channel progression across the encoder (`[stem_c, stage0_c, ..., bottleneck_c]`).
    pub fn encoder_channels(&self) -> Vec<usize> {
        let mut chs = Vec::with_capacity(self.num_downsamples + 1);
        let mut c = self.base_channels;
        chs.push(c);
        for _ in 0..self.num_downsamples {
            c = (c * 2).min(self.max_channels);
            chs.push(c);
        }
        chs
    }

    /// Validate structural invariants of this [`AdaInSwapperConfig`].
    pub fn validate(&self) -> Result<()> {
        if self.model_name.trim().is_empty() {
            return Err(FaceSwapError::Config(
                "AdaInSwapperConfig model_name must be non-empty".into(),
            ));
        }
        if self.num_downsamples == 0 || self.num_downsamples > 6 {
            return Err(FaceSwapError::Config(format!(
                "AdaInSwapperConfig num_downsamples must be in 1..=6, got {}",
                self.num_downsamples
            )));
        }
        let div = self.spatial_divisor();
        if self.input_size < div || !self.input_size.is_multiple_of(div) {
            return Err(FaceSwapError::Config(format!(
                "AdaInSwapperConfig input_size ({}) must be a positive multiple of {div}",
                self.input_size
            )));
        }
        if self.embedding_dim == 0
            || self.base_channels == 0
            || self.max_channels < self.base_channels
            || self.num_adain_blocks == 0
        {
            return Err(FaceSwapError::Config(
                "AdaInSwapperConfig channels, embedding_dim, and num_adain_blocks must be positive"
                    .into(),
            ));
        }
        if !self.adain_eps.is_finite() || self.adain_eps <= 0.0 {
            return Err(FaceSwapError::Config(format!(
                "AdaInSwapperConfig adain_eps must be finite and > 0, got {}",
                self.adain_eps
            )));
        }
        Ok(())
    }

    /// Build the canonical dry-run [`WeightManifest`] for this configuration.
    pub fn canonical_manifest(&self) -> Result<WeightManifest> {
        self.validate()?;
        let wl = WeightLoader::manifest();
        let _ = AdaInSwapperNet::from_loader(&wl, self.clone())?;
        Ok(wl.finish_manifest())
    }
}

/// Apply 2D per-instance channel normalization + Adaptive Instance Normalization (AdaIN):
/// `out[b, c, h, w] = (1 + gamma[b, c]) * ((x[b, c, h, w] - mean[b, c]) / sqrt(var[b, c] + eps)) + beta[b, c]`
/// where `style_gamma_beta` has shape `[B, 2 * C]` (`[gamma | beta]`).
fn adain_2d_nchw(
    ctx: &StepCtx,
    x: &Tensor,
    style_gamma_beta: &Tensor,
    eps: f32,
) -> strassen::Result<Tensor> {
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    if style_gamma_beta.ndim() != 2
        || style_gamma_beta.dim(0)? != b
        || style_gamma_beta.dim(1)? != 2 * c
    {
        return Err(strassen::Error::Config(format!(
            "adain_2d_nchw style shape {:?} != expected [{b}, {}]",
            style_gamma_beta.shape(),
            2 * c
        )));
    }
    let hw = h * w;
    if b == 0 || c == 0 || hw == 0 {
        return Ok(nn::contiguous(ctx, x)?.with_layout(Layout::Nchw));
    }
    Ok(ctx
        .scoped_out([b, c, h, w], x.dtype(), |s, dst| {
            let x_c = nn::contiguous(s, x)?;
            let s_c = nn::contiguous(s, style_gamma_beta)?;
            let bc = b * c;
            // InstanceNorm2d on NCHW [B, C, H, W] == non-affine LayerNorm over [B * C, H * W].
            let normed = nn::LayerNorm::no_affine(hw, eps).forward(s, &x_c.view([bc, hw])?)?;
            let normed_4d = normed.view([bc, hw, 1, 1])?;
            let gamma_4d = nn::contiguous(s, &s_c.narrow(1, 0, c)?)?.view([bc, 1, 1, 1])?;
            // (1 + gamma) * normed = normed + gamma * normed.
            let mut modulated = nn::mul_spatial_gate_nchw(s, &normed_4d, &gamma_4d)?;
            nn::add_in_place(s, &mut modulated, &normed_4d)?;
            let mut out_nchw = modulated.view([b, c, h, w])?.with_layout(Layout::Nchw);
            let beta = nn::contiguous(s, &s_c.narrow(1, c, c)?)?;
            nn::broadcast_channel_add_in_place(s, &mut out_nchw, &beta)?;
            nn::copy_into(s, &out_nchw, dst)
        })?
        .with_layout(Layout::Nchw))
}

/// Elementwise exact `tanh(x)` mapping raw decoder logits to RGB `[-1.0, 1.0]`.
fn tanh_nchw(ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
    let [b, c, h, w] = [x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?];
    let numel = x.numel();
    if numel == 0 {
        return Ok(nn::contiguous(ctx, x)?.with_layout(Layout::Nchw));
    }
    Ok(ctx
        .scoped_out([b, c, h, w], x.dtype(), |s, dst| {
            // Exact identity: tanh(x) = 2 * sigmoid(2 * x) - 1.
            let mut two_x = s.alloc_like(x)?;
            nn::copy_into(s, x, &mut two_x)?;
            nn::scale_in_place(s, &mut two_x, 2.0)?;
            let two_sig = nn::unary(s, &two_x, nn::UnaryOp::TwoSigmoid)?;
            let mut flat = two_sig.view([1, 1, numel, 1])?.with_layout(Layout::Nhwc);
            let neg_one = s.from_host_f32(&[-1.0_f32], [1, 1])?;
            let neg_one = nn::to_dtype(s, &neg_one, x.dtype())?;
            nn::broadcast_channel_add_in_place(s, &mut flat, &neg_one)?;
            let out = flat.view([b, c, h, w])?.with_layout(Layout::Nchw);
            nn::copy_into(s, &out, dst)
        })?
        .with_layout(Layout::Nchw))
}

/// AdaIN-modulated residual identity-injection block (`W_id(e) -> (gamma, beta)`):
/// `AdaIN(x, e) -> LeakyReLU -> Conv3x3 -> AdaIN(., e) -> LeakyReLU -> Conv3x3 + x`.
#[derive(Debug, Clone)]
pub struct AdaInResBlock {
    pub style1: nn::Linear,
    pub conv1: nn::Conv2d,
    pub style2: nn::Linear,
    pub conv2: nn::Conv2d,
    pub eps: f32,
}

impl AdaInResBlock {
    pub fn from_loader(
        wl: &WeightLoader,
        channels: usize,
        embedding_dim: usize,
        eps: f32,
    ) -> strassen::Result<Self> {
        let style1 = load_linear_f32(wl, "style1", embedding_dim, 2 * channels, true)?;
        let conv1 = load_conv2d_f32(
            wl,
            "conv1",
            Conv2dConfig::new(channels, channels, (3, 3)).with_padding((1, 1)),
        )?;
        let style2 = load_linear_f32(wl, "style2", embedding_dim, 2 * channels, true)?;
        let conv2 = load_conv2d_f32(
            wl,
            "conv2",
            Conv2dConfig::new(channels, channels, (3, 3)).with_padding((1, 1)),
        )?;
        Ok(Self {
            style1,
            conv1,
            style2,
            conv2,
            eps,
        })
    }

    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, id_emb: &Tensor) -> strassen::Result<Tensor> {
        let s1 = self.style1.forward(ctx, id_emb)?;
        let mut h = adain_2d_nchw(ctx, x, &s1, self.eps)?;
        h = nn::unary(ctx, &h, nn::UnaryOp::LeakyRelu(LEAKY_RELU_SLOPE))?;
        h = self.conv1.forward(ctx, &h)?;

        let s2 = self.style2.forward(ctx, id_emb)?;
        h = adain_2d_nchw(ctx, &h, &s2, self.eps)?;
        h = nn::unary(ctx, &h, nn::UnaryOp::LeakyRelu(LEAKY_RELU_SLOPE))?;
        h = self.conv2.forward(ctx, &h)?;

        nn::add_in_place(ctx, &mut h, x)?;
        Ok(h)
    }
}

#[derive(Debug, Clone)]
struct AdaInSwapperInner {
    enc_stem: nn::Conv2d,
    enc_downs: Vec<nn::Conv2d>,
    adain_blocks: Vec<AdaInResBlock>,
    dec_ups: Vec<nn::Conv2d>,
    out_conv: nn::Conv2d,
}

/// Complete native Strassen U-Net + AdaIN latent face-swapper network.
#[derive(Debug, Clone)]
pub struct AdaInSwapperNet {
    pub config: AdaInSwapperConfig,
    inner: PinnedModule<Box<AdaInSwapperInner>>,
}

impl AdaInSwapperNet {
    /// Load all weights from a `strassen::v1::weights::WeightLoader`.
    pub fn from_loader(wl: &WeightLoader, config: AdaInSwapperConfig) -> Result<Self> {
        config.validate()?;
        let enc_chs = config.encoder_channels();
        let bottleneck_c = *enc_chs.last().unwrap_or(&config.base_channels);

        let inner = wl.pinned_group("adain_swapper", |g| {
            let enc_stem = load_conv2d_f32(
                g,
                "encoder.stem",
                Conv2dConfig::new(3, enc_chs[0], (3, 3)).with_padding((1, 1)),
            )?;
            let mut enc_downs = Vec::with_capacity(config.num_downsamples);
            for i in 0..config.num_downsamples {
                enc_downs.push(load_conv2d_f32(
                    &g.pp("encoder.down"),
                    &i.to_string(),
                    Conv2dConfig::new(enc_chs[i], enc_chs[i + 1], (3, 3))
                        .with_stride((2, 2))
                        .with_padding((1, 1)),
                )?);
            }

            let mut adain_blocks = Vec::with_capacity(config.num_adain_blocks);
            for i in 0..config.num_adain_blocks {
                adain_blocks.push(AdaInResBlock::from_loader(
                    &g.pp("bottleneck").pp(i.to_string()),
                    bottleneck_c,
                    config.embedding_dim,
                    config.adain_eps,
                )?);
            }

            let mut dec_ups = Vec::with_capacity(config.num_downsamples);
            for rev_idx in 0..config.num_downsamples {
                let stage = config.num_downsamples - 1 - rev_idx;
                let in_c = enc_chs[stage + 1] + enc_chs[stage];
                let out_c = enc_chs[stage];
                dec_ups.push(load_conv2d_f32(
                    &g.pp("decoder.up"),
                    &rev_idx.to_string(),
                    Conv2dConfig::new(in_c, out_c, (3, 3)).with_padding((1, 1)),
                )?);
            }

            let out_conv = load_conv2d_f32(
                g,
                "decoder.out_conv",
                Conv2dConfig::new(enc_chs[0], 3, (3, 3)).with_padding((1, 1)),
            )?;

            Ok(Box::new(AdaInSwapperInner {
                enc_stem,
                enc_downs,
                adain_blocks,
                dec_ups,
                out_conv,
            }))
        })?;
        Ok(Self { config, inner })
    }

    /// Execute the full U-Net + AdaIN forward pass:
    /// `target_nchw: [B, 3, S, S]` in `[-1, 1]`, `id_emb: [B, embedding_dim]` L2-normalized
    /// -> swapped RGB `[B, 3, S, S]` in `[-1, 1]` (`tanh`).
    pub fn forward(&self, ctx: &StepCtx, target_nchw: &Tensor, id_emb: &Tensor) -> Result<Tensor> {
        if target_nchw.ndim() != 4 {
            return Err(FaceSwapError::Geometry(format!(
                "AdaInSwapperNet expects 4D NCHW input, got {:?}",
                target_nchw.shape()
            )));
        }
        let [b, c, h, w] = [
            target_nchw.dim(0)?,
            target_nchw.dim(1)?,
            target_nchw.dim(2)?,
            target_nchw.dim(3)?,
        ];
        if c != 3 || h != self.config.input_size || w != self.config.input_size {
            return Err(FaceSwapError::Geometry(format!(
                "AdaInSwapperNet expects [B, 3, {s}, {s}], got [{b}, {c}, {h}, {w}]",
                s = self.config.input_size
            )));
        }
        if id_emb.ndim() != 2 || id_emb.dim(0)? != b || id_emb.dim(1)? != self.config.embedding_dim
        {
            return Err(FaceSwapError::Geometry(format!(
                "AdaInSwapperNet expects id_emb [{b}, {}], got {:?}",
                self.config.embedding_dim,
                id_emb.shape()
            )));
        }

        let x_f32 = if target_nchw.dtype() == DType::F32 {
            target_nchw.clone()
        } else {
            nn::to_dtype(ctx, target_nchw, DType::F32)?
        };
        let e_f32 = if id_emb.dtype() == DType::F32 {
            id_emb.clone()
        } else {
            nn::to_dtype(ctx, id_emb, DType::F32)?
        };

        let out = self.inner.with_pinned(ctx, |m| {
            let mut h = m.enc_stem.forward(ctx, &x_f32)?;
            h = nn::unary(ctx, &h, nn::UnaryOp::LeakyRelu(LEAKY_RELU_SLOPE))?;

            let mut skips = Vec::with_capacity(m.enc_downs.len());
            for down in &m.enc_downs {
                skips.push(h.clone());
                h = down.forward(ctx, &h)?;
                h = nn::unary(ctx, &h, nn::UnaryOp::LeakyRelu(LEAKY_RELU_SLOPE))?;
            }

            for blk in &m.adain_blocks {
                h = blk.forward(ctx, &h, &e_f32)?;
            }

            for (up_conv, skip) in m.dec_ups.iter().zip(skips.iter().rev()) {
                let target_h = skip.dim(2)?;
                let target_w = skip.dim(3)?;
                let up = nn::interpolate_2d_bilinear(ctx, &h, target_h, target_w, false)?;
                let cat = nn::cat(ctx, &[&up, skip], 1)?;
                h = up_conv.forward(ctx, &cat)?;
                h = nn::unary(ctx, &h, nn::UnaryOp::LeakyRelu(LEAKY_RELU_SLOPE))?;
            }

            let rgb_logits = m.out_conv.forward(ctx, &h)?;
            tanh_nchw(ctx, &rgb_logits)
        })?;
        Ok(out)
    }

    /// Run an aligned RGB face swap with a caller-owned [`StepCtx`].
    pub fn swap_with_ctx(
        &self,
        ctx: &StepCtx,
        target_aligned: &RgbImage,
        source_embedding: &[f32],
    ) -> Result<RgbImage> {
        if target_aligned.width == 0 || target_aligned.height == 0 {
            return Err(FaceSwapError::Geometry(
                "AdaInSwapperNet received empty target_aligned image".into(),
            ));
        }
        if source_embedding.len() != self.config.embedding_dim {
            return Err(FaceSwapError::Config(format!(
                "AdaInSwapperNet '{}' expects {}-D source embedding, got {}-D",
                self.config.model_name,
                self.config.embedding_dim,
                source_embedding.len()
            )));
        }
        let unit_emb = l2_normalize_vec(source_embedding)?;
        let s = self.config.input_size;
        let s_u32 = u32::try_from(s).map_err(|_| {
            FaceSwapError::Geometry(format!("AdaInSwapperNet input_size {s} exceeds u32::MAX"))
        })?;
        let work_nchw = if target_aligned.width == s && target_aligned.height == s {
            rgb8_to_nchw_neg1_1(&target_aligned.data, s_u32, s_u32)?
        } else {
            let resized = resize_bilinear_rgb8(
                &target_aligned.data,
                target_aligned.width,
                target_aligned.height,
                s,
                s,
                RoundingMode::HalfAwayFromZero,
            )?;
            rgb8_to_nchw_neg1_1(&resized, s_u32, s_u32)?
        };

        let out_nchw = ctx.scope(|sc| {
            let x = sc
                .from_host_f32(&work_nchw, [1, 3, s, s])?
                .with_layout(Layout::Nchw);
            let e = sc.from_host_f32(&unit_emb, [1, self.config.embedding_dim])?;
            let y = self.forward(sc, &x, &e).map_err(|err| match err {
                FaceSwapError::Strassen(se) => se,
                other => strassen::Error::Config(other.to_string()),
            })?;
            sc.to_host_f32(&nn::contiguous(sc, &y)?)
        })?;

        let rgb_bytes = nchw_neg1_1_to_rgb8(&out_nchw, s, s)?;
        if target_aligned.width == s && target_aligned.height == s {
            Ok(RgbImage::new(s, s, rgb_bytes)?)
        } else {
            let back = resize_bilinear_rgb8(
                &rgb_bytes,
                s,
                s,
                target_aligned.width,
                target_aligned.height,
                RoundingMode::HalfAwayFromZero,
            )?;
            Ok(RgbImage::new(
                target_aligned.width,
                target_aligned.height,
                back,
            )?)
        }
    }
}

/// Rescale NCHW `[-1.0, 1.0]` `tanh` decoder output into `[0.0, 1.0]` and convert to packed RGB8
/// (`-1.0 -> 0`, `0.0 -> 128`, `+1.0 -> 255`).
pub(crate) fn nchw_neg1_1_to_rgb8(nchw: &[f32], width: usize, height: usize) -> Result<Vec<u8>> {
    let scaled: Vec<f32> = nchw
        .iter()
        .map(|&v| v.clamp(-1.0, 1.0) * 0.5 + 0.5)
        .collect();
    Ok(nchw_f32_to_rgb8(&scaled, width, height)?)
}

/// Ready-to-use [`FaceSwapBackend`] wrapping a native Strassen [`AdaInSwapperNet`] and [`Engine`].
#[derive(Debug, Clone)]
pub struct AdaInLatentSwapper {
    model: AdaInSwapperNet,
    engine: Arc<Engine>,
    scratch_bytes: usize,
}

impl AdaInLatentSwapper {
    /// Wrap an [`AdaInSwapperNet`] and [`Engine`] with default scratch budget (`128 MiB`).
    pub fn new(model: AdaInSwapperNet, engine: Arc<Engine>) -> Self {
        Self {
            model,
            engine,
            scratch_bytes: DEFAULT_SWAPPER_SCRATCH_BYTES,
        }
    }

    /// Override the scratch arena size used per swap call.
    pub fn with_scratch_bytes(mut self, scratch_bytes: usize) -> Self {
        self.scratch_bytes = scratch_bytes;
        self
    }

    /// Borrow the underlying [`AdaInSwapperNet`].
    pub fn model(&self) -> &AdaInSwapperNet {
        &self.model
    }
}

impl FaceSwapBackend for AdaInLatentSwapper {
    fn name(&self) -> &str {
        &self.model.config.model_name
    }

    fn license_class(&self) -> WeightLicenseClass {
        self.model.config.license_class
    }

    fn align_template(&self) -> AlignTemplate {
        self.model.config.align_template
    }

    fn crop_size(&self) -> usize {
        self.model.config.input_size
    }

    fn swap_aligned_face(
        &self,
        target_aligned: &RgbImage,
        source_embedding: &[f32],
        _source_crop: &RgbImage,
    ) -> Result<RgbImage> {
        let ctx = StepCtx::with_engine(self.engine.clone(), self.scratch_bytes)?;
        self.model.swap_with_ctx(&ctx, target_aligned, source_embedding)
    }
}

#[cfg(test)]
mod unit_tests {
    use strassen::kernels::SmArch;

    use super::*;

    #[test]
    fn adain_2d_nchw_and_tanh_nchw_match_scalar_reference() {
        let engine = Engine::cpu(SmArch::Sm89);
        let ctx = StepCtx::with_engine(engine, 4 * 1024 * 1024).unwrap();
        let (b, c, h, w) = (2usize, 3usize, 2usize, 3usize);
        let hw = h * w;
        let eps = 1e-5_f32;

        let x_vals: Vec<f32> = (0..(b * c * hw))
            .map(|i| ((i as f32) * 0.37 - 5.0) * 0.5)
            .collect();
        let style_vals: Vec<f32> = (0..(b * 2 * c))
            .map(|i| ((i as f32) * 0.21).sin() * 0.4)
            .collect();

        let x_t = ctx.from_host_f32(&x_vals, [b, c, h, w]).unwrap().with_layout(Layout::Nchw);
        let s_t = ctx.from_host_f32(&style_vals, [b, 2 * c]).unwrap();

        let adain_out = ctx.to_host_f32(&adain_2d_nchw(&ctx, &x_t, &s_t, eps).unwrap()).unwrap();
        for bi in 0..b {
            let srow = &style_vals[bi * 2 * c..(bi + 1) * 2 * c];
            for ci in 0..c {
                let base = (bi * c + ci) * hw;
                let plane = &x_vals[base..base + hw];
                let mean = plane.iter().map(|&v| f64::from(v)).sum::<f64>() / (hw as f64);
                let var = plane
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (hw as f64);
                let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
                let gamma = 1.0 + f64::from(srow[ci]);
                let beta = f64::from(srow[c + ci]);
                for i in 0..hw {
                    let expected = (gamma * (f64::from(plane[i]) - mean) * inv_std + beta) as f32;
                    assert!(
                        (adain_out[base + i] - expected).abs() <= 1e-5,
                        "adain mismatch at ({bi},{ci},{i}): got {} vs {expected}",
                        adain_out[base + i]
                    );
                }
            }
        }

        let tanh_out = ctx.to_host_f32(&tanh_nchw(&ctx, &x_t).unwrap()).unwrap();
        for (i, (&got, &x)) in tanh_out.iter().zip(x_vals.iter()).enumerate() {
            let expected = x.tanh();
            assert!(
                (got - expected).abs() <= 1e-6,
                "tanh_nchw mismatch at {i}: got {got} vs {expected}"
            );
        }
    }
}
