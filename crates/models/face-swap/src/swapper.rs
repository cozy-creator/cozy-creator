//! Pluggable competing face-swap backends.
//!
//! Provides two competing native implementations of [`FaceSwapBackend`]:
//! 1. [`DiffusionFaceSwapBackend`]: wraps any native multi-ref Strassen diffusion refiner for
//!    masked aligned-crop inpainting (photoreal + anime/painterly).
//! 2. [`AdaInLatentSwapper`] (`HyperSwap-256` / `InSwapper-128` class): pure
//!    `strassen::author::Net` U-Net encoder + AdaIN residual identity-injection blocks
//!    (conditioned on L2-normalized 512-D identity embedding `W_id(e) -> (gamma, beta)`) +
//!    upsampling decoder + `tanh` RGB output, backed by `LocalComputeHost<CudaExecBackend>` +
//!    `OomStepDownRunner`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};

use face_detailer::FeatheredMask;
use serde::{Deserialize, Serialize};
use strassen::author::pipeline::Request;
use strassen::author::{
    AuthorError, AuthorResult, BiasMode, ComputeOutcome, LocalComputeHost, MemoryWeightResolver,
    Net, OperationId, RequestSpec, Value, WeightSlot, compile_plan_for, decode_f32_slice,
    encode_f32_slice,
};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, LiveBackendStats, LiveExecBackend, OomStepDownRunner, TensorDesc,
    WeightByteSource,
};
use strassen::{DType, Layout};
use strassen::manifest::WeightManifest;
use strassen::weights::WeightLoader;
use strassen_media::{
    RgbImage, RoundingMode, nchw_f32_to_rgb8, resize_bilinear_rgb8, rgb8_to_nchw_neg1_1,
};
use tensorfs::store::Checkpoint;

use crate::align::AlignTemplate;
use crate::embedder::{
    CheckpointF32WeightSource, ManifestProbeResolver, MapWeightSource, deterministic_f32_bytes,
    extract_graph_weight_specs, hardware_budget_for_engine, l2_normalize_vec, map_author_err,
};
use crate::occluder::{OccluderMaskConfig, build_landmark_hull_mask};
use crate::{FaceSwapError, Result};

const LEAKY_RELU_SLOPE: f32 = 0.1;

// ============================================================================
// Pluggable `FaceSwapBackend` Trait
// ============================================================================

/// Pluggable aligned-face swap backend trait for head-to-head benchmarking of competing pipelines.
pub trait FaceSwapBackend {
    /// Human-readable backend / checkpoint name for logging and error reporting.
    fn name(&self) -> &str;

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
// Backend 1: `DiffusionFaceSwapBackend` (Multi-Ref Diffusion)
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

/// Diffusion face-swap backend wrapping any [`AlignedDiffusionRefiner`].
///
/// Operates on aligned `256–512 px` face crops with an anatomical landmark-hull inpaint mask
/// conditioned on the tight reference face crop — preserving photoreal, anime, and painterly
/// styles.
#[derive(Debug, Clone)]
pub struct DiffusionFaceSwapBackend<R> {
    model_name: String,
    align_template: AlignTemplate,
    crop_size: usize,
    mask_config: OccluderMaskConfig,
    refiner: R,
}

impl<R: AlignedDiffusionRefiner> DiffusionFaceSwapBackend<R> {
    /// Create a [`DiffusionFaceSwapBackend`] at `crop_size` (e.g. `256` or `512`).
    pub fn new(model_name: impl Into<String>, crop_size: usize, refiner: R) -> Result<Self> {
        if crop_size == 0 {
            return Err(FaceSwapError::Config(
                "DiffusionFaceSwapBackend crop_size must be non-zero".into(),
            ));
        }
        Ok(Self {
            model_name: model_name.into(),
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
}

impl<R: AlignedDiffusionRefiner> FaceSwapBackend for DiffusionFaceSwapBackend<R> {
    fn name(&self) -> &str {
        &self.model_name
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdaInSwapperConfig {
    /// Checkpoint identifier (e.g. `"hyperswap-256"`, `"inswapper-128"`, `"cozy-adain-swap-256"`).
    pub model_name: String,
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
    /// Compact `64×64` test configuration for fast CPU unit tests.
    pub fn tiny(model_name: impl Into<String>) -> Self {
        Self {
            model_name: model_name.into(),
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

    /// Derive every `(key, shape)` FP32 weight specification from ONE recording of
    /// [`adain_swapper_forward`].
    pub fn weight_specs(&self) -> Result<Vec<(String, Vec<usize>)>> {
        self.validate()?;
        let img_desc = TensorDesc::new(
            vec![1, 3, self.input_size, self.input_size],
            DType::F32,
            Layout::Nchw,
        );
        let emb_desc = TensorDesc::contiguous(vec![1, self.embedding_dim], DType::F32);
        let graph = Net::record(
            &[("target", img_desc), ("id_emb", emb_desc)],
            &ManifestProbeResolver,
            |net, ins| adain_swapper_forward(net, ins[0], ins[1], self),
        )
        .map_err(map_author_err)?;
        Ok(extract_graph_weight_specs(&graph))
    }

    /// Build the canonical [`WeightManifest`] for this configuration directly from
    /// [`adain_swapper_forward`].
    pub fn canonical_manifest(&self) -> Result<WeightManifest> {
        let specs = self.weight_specs()?;
        let wl = WeightLoader::manifest();
        wl.pinned_group("adain_swapper", |g| {
            for (key, shape) in &specs {
                let _ = g.tensor_dtype(key, shape.as_slice(), DType::F32)?;
            }
            Ok(())
        })?;
        Ok(wl.finish_manifest())
    }
}

// ============================================================================
// Pure `strassen::author::Net` AdaIN + Swapper U-Net Graph
// ============================================================================

/// Replicate a `[R, 1]` column `count` times along axis 1 via `O(log2(count))` `concat` so every
/// elementwise op operates on exact matching `[R, count]` operands on both CPU and CUDA.
fn broadcast_cols<'p>(net: &Net<'p>, col: Value<'p>, count: usize) -> AuthorResult<Value<'p>> {
    if count <= 1 {
        return Ok(col);
    }
    let (mut parts, mut cur, mut rem) = (Vec::new(), col, count);
    while rem > 0 {
        if rem & 1 == 1 {
            parts.push(cur);
        }
        rem >>= 1;
        if rem > 0 {
            cur = net.concat(&[cur, cur], 1)?;
        }
    }
    if parts.len() == 1 {
        Ok(parts[0])
    } else {
        net.concat(&parts, 1)
    }
}

/// Apply 2D per-instance channel normalization + Adaptive Instance Normalization (AdaIN):
/// `out[b, c, h, w] = (1 + gamma[b, c]) * ((x[b, c, h, w] - mean[b, c]) / sqrt(var[b, c] + eps)) + beta[b, c]`
/// where `style_gamma_beta` has shape `[B, 2 * C]` (`[gamma | beta]`).
pub fn adain_2d_nchw<'p>(
    net: &Net<'p>,
    x: Value<'p>,
    style_gamma_beta: Value<'p>,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let xs = net.shape(x)?;
    if xs.len() != 4 {
        return Err(AuthorError::InvalidShape {
            op: "adain_2d_nchw".to_owned(),
            detail: format!("expected 4D NCHW tensor, got {xs:?}"),
        });
    }
    let [b, c, h, w] = [xs[0], xs[1], xs[2], xs[3]];
    let ss = net.shape(style_gamma_beta)?;
    if ss.len() != 2 || ss[0] != b || ss[1] != 2 * c {
        return Err(AuthorError::InvalidShape {
            op: "adain_2d_nchw".to_owned(),
            detail: format!("style shape {ss:?} != expected [{b}, {}]", 2 * c),
        });
    }
    let hw = h * w;
    let bc = b * c;
    // InstanceNorm2d on NCHW [B, C, H, W] == non-affine LayerNorm over [B * C, H * W].
    let x_2d = net.reshape(x, [bc, hw])?;
    let normed = net.layer_norm("in", x_2d, eps, false)?;
    let normed_4d = net.reshape(normed, [bc, hw, 1, 1])?;

    let gamma = net.slice(style_gamma_beta, 1, 0, c)?;
    let gamma_4d = net.reshape(gamma, [bc, 1, 1, 1])?;
    let scaled_4d = net.mul_spatial_gate(normed_4d, gamma_4d)?;
    let mod_2d = net.reshape(net.add(normed_4d, scaled_4d)?, [bc, hw])?;

    let beta = net.slice(style_gamma_beta, 1, c, c)?;
    let beta_bc = broadcast_cols(net, net.reshape(beta, [bc, 1])?, hw)?;
    let out_2d = net.add(mod_2d, beta_bc)?;
    net.reshape(out_2d, [b, c, h, w])
}

/// Elementwise exact `tanh(x) = 2 * sigmoid(2 * x) - 1` mapping raw decoder logits to `[-1, 1]`.
pub fn tanh_nchw<'p>(net: &Net<'p>, x: Value<'p>) -> AuthorResult<Value<'p>> {
    let two_sig = net.two_sigmoid(net.scale(x, 2.0)?)?;
    // `2 * sigmoid(0) == 1.0` identically across every element with exact matching shape.
    let ones = net.two_sigmoid(net.scale(x, 0.0)?)?;
    net.subtract(two_sig, ones)
}

fn adain_res_block_forward<'p>(
    blk: &Net<'p>,
    x: Value<'p>,
    id_emb: Value<'p>,
    channels: usize,
    eps: f32,
) -> AuthorResult<Value<'p>> {
    let s1 = blk.linear_bias("style1", id_emb, 2 * channels)?;
    let mut h = adain_2d_nchw(blk, x, s1, eps)?;
    h = blk.leaky_relu(h, LEAKY_RELU_SLOPE)?;
    h = blk.conv2d_grouped(
        "conv1",
        h,
        channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;

    let s2 = blk.linear_bias("style2", id_emb, 2 * channels)?;
    h = adain_2d_nchw(blk, h, s2, eps)?;
    h = blk.leaky_relu(h, LEAKY_RELU_SLOPE)?;
    h = blk.conv2d_grouped(
        "conv2",
        h,
        channels,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;

    blk.add(h, x)
}

/// Complete pure-math U-Net + AdaIN latent face-swapper forward pass on `strassen::author::Net`:
/// `target_nchw: [B, 3, S, S]` in `[-1, 1]`, `id_emb: [B, embedding_dim]` L2-normalized ->
/// swapped RGB `[B, 3, S, S]` in `[-1, 1]` (`tanh`).
pub fn adain_swapper_forward<'p>(
    net: &Net<'p>,
    target_nchw: Value<'p>,
    id_emb: Value<'p>,
    cfg: &AdaInSwapperConfig,
) -> AuthorResult<Value<'p>> {
    let xs = net.shape(target_nchw)?;
    if xs.len() != 4 || xs[1] != 3 || xs[2] != cfg.input_size || xs[3] != cfg.input_size {
        return Err(AuthorError::InvalidShape {
            op: "AdaInSwapperNet".to_owned(),
            detail: format!(
                "expected [B, 3, {s}, {s}], got {xs:?}",
                s = cfg.input_size
            ),
        });
    }
    let b = xs[0];
    let es = net.shape(id_emb)?;
    if es.len() != 2 || es[0] != b || es[1] != cfg.embedding_dim {
        return Err(AuthorError::InvalidShape {
            op: "AdaInSwapperNet".to_owned(),
            detail: format!(
                "expected id_emb [{b}, {}], got {es:?}",
                cfg.embedding_dim
            ),
        });
    }

    let x_f32 = if net.dtype(target_nchw)? == DType::F32 {
        target_nchw
    } else {
        net.cast(target_nchw, DType::F32)?
    };
    let e_f32 = if net.dtype(id_emb)? == DType::F32 {
        id_emb
    } else {
        net.cast(id_emb, DType::F32)?
    };

    let enc_chs = cfg.encoder_channels();
    let bottleneck_c = *enc_chs.last().unwrap_or(&cfg.base_channels);

    let enc = net.sub("encoder");
    let mut h = enc.conv2d_grouped(
        "stem",
        x_f32,
        enc_chs[0],
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;
    h = enc.leaky_relu(h, LEAKY_RELU_SLOPE)?;

    let down_net = enc.sub("down");
    let mut skips = Vec::with_capacity(cfg.num_downsamples);
    for i in 0..cfg.num_downsamples {
        skips.push(h);
        h = down_net.conv2d_grouped(
            &i.to_string(),
            h,
            enc_chs[i + 1],
            [3, 3],
            [2, 2],
            [1, 1],
            1,
            BiasMode::Required,
        )?;
        h = down_net.leaky_relu(h, LEAKY_RELU_SLOPE)?;
    }

    for i in 0..cfg.num_adain_blocks {
        let blk_x = h;
        h = net.block(i, "bottleneck", |blk| {
            adain_res_block_forward(blk, blk_x, e_f32, bottleneck_c, cfg.adain_eps)
        })?;
    }

    let dec = net.sub("decoder");
    let up_net = dec.sub("up");
    for (rev_idx, &skip) in skips.iter().rev().enumerate() {
        let stage = cfg.num_downsamples - 1 - rev_idx;
        let skip_shape = dec.shape(skip)?;
        let up = dec.interpolate_2d_bilinear(h, skip_shape[2], skip_shape[3], false)?;
        let cat = dec.concat(&[up, skip], 1)?;
        h = up_net.conv2d_grouped(
            &rev_idx.to_string(),
            cat,
            enc_chs[stage],
            [3, 3],
            [1, 1],
            [1, 1],
            1,
            BiasMode::Required,
        )?;
        h = up_net.leaky_relu(h, LEAKY_RELU_SLOPE)?;
    }

    let rgb_logits = dec.conv2d_grouped(
        "out_conv",
        h,
        3,
        [3, 3],
        [1, 1],
        [1, 1],
        1,
        BiasMode::Required,
    )?;
    tanh_nchw(net, rgb_logits)
}

// ============================================================================
// Complete Native Strassen `AdaInSwapperNet` & `AdaInLatentSwapper`
// ============================================================================

/// Complete native Strassen U-Net + AdaIN latent face-swapper network on
/// `strassen::author` + `LocalComputeHost<CudaExecBackend>` + `OomStepDownRunner`.
#[derive(Clone)]
pub struct AdaInSwapperNet {
    pub config: AdaInSwapperConfig,
    resolver: MemoryWeightResolver,
    source: Arc<dyn WeightByteSource>,
    host: Arc<Mutex<LocalComputeHost<CudaExecBackend>>>,
}

impl fmt::Debug for AdaInSwapperNet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdaInSwapperNet")
            .field("config", &self.config)
            .finish()
    }
}

impl AdaInSwapperNet {
    /// Load a live TensorFS `cozytensors/1` AdaIN swapper checkpoint onto `engine` (CPU or CUDA).
    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        component: &str,
        key_prefix: &str,
        config: AdaInSwapperConfig,
    ) -> Result<Self> {
        let specs = config.weight_specs()?;
        let mut resolver = MemoryWeightResolver::new();
        for (key, shape) in specs {
            resolver
                .insert_f32(WeightSlot::DEFAULT, &key, shape)
                .map_err(map_author_err)?;
        }
        let source: Arc<dyn WeightByteSource> = Arc::new(CheckpointF32WeightSource::new(
            checkpoint,
            component,
            key_prefix,
        )?);
        Self::from_source(engine, config, resolver, source)
    }

    /// Construct a deterministic synthetic [`AdaInSwapperNet`] on `engine` for fast offline tests.
    pub fn synthetic(engine: Arc<Engine>, config: AdaInSwapperConfig, seed: u64) -> Result<Self> {
        let specs = config.weight_specs()?;
        let mut resolver = MemoryWeightResolver::new();
        let mut weights = BTreeMap::new();
        for (key, shape) in specs {
            let bytes = deterministic_f32_bytes(&key, &shape, seed);
            resolver
                .insert_f32(WeightSlot::DEFAULT, &key, shape)
                .map_err(map_author_err)?;
            weights.insert(key, bytes);
        }
        let source: Arc<dyn WeightByteSource> = Arc::new(MapWeightSource::new(weights));
        Self::from_source(engine, config, resolver, source)
    }

    /// Construct from an explicit [`MemoryWeightResolver`] and [`WeightByteSource`].
    pub fn from_source(
        engine: Arc<Engine>,
        config: AdaInSwapperConfig,
        resolver: MemoryWeightResolver,
        source: Arc<dyn WeightByteSource>,
    ) -> Result<Self> {
        config.validate()?;
        let mut backend = LiveExecBackend::new(Arc::clone(&engine));
        backend.bind_weight_source(Arc::clone(&source));
        let budget = hardware_budget_for_engine(&engine, None);
        let spec = RequestSpec::new(1, OperationId::new("face_swap", "adain_swapper"), budget);
        let host = LocalComputeHost::new(spec, backend);
        Ok(Self {
            config,
            resolver,
            source,
            host: Arc::new(Mutex::new(host)),
        })
    }

    /// Load all weights from a [`WeightLoader`] (manifest, synthetic, host-bytes, or checkpoint).
    pub fn from_loader(wl: &WeightLoader, config: AdaInSwapperConfig) -> Result<Self> {
        let specs = config.weight_specs()?;
        let mut resolver = MemoryWeightResolver::new();
        let mut loaded_map = BTreeMap::new();

        wl.pinned_group("adain_swapper", |g| {
            for (key, shape) in &specs {
                let wt = g.tensor_dtype(key, shape.as_slice(), DType::F32)?;
                if let Some(vals) = g.read_weight_f32(&wt) {
                    let mut bytes = Vec::with_capacity(vals.len() * 4);
                    for v in vals {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    loaded_map.insert(key.clone(), bytes);
                }
            }
            Ok(())
        })?;

        let synth_seed = wl.synthetic_seed();
        for (key, shape) in &specs {
            resolver
                .insert_f32(WeightSlot::DEFAULT, key, shape.clone())
                .map_err(map_author_err)?;
            if !loaded_map.contains_key(key)
                && let Some(seed) = synth_seed
            {
                loaded_map.insert(key.clone(), deterministic_f32_bytes(key, shape, seed));
            }
        }

        let engine = Engine::cpu(wl.target_arch());
        let source: Arc<dyn WeightByteSource> = Arc::new(MapWeightSource::new(loaded_map));
        Self::from_source(engine, config, resolver, source)
    }

    /// Rebind this model onto `engine` (no-op clone if already bound to `engine`).
    pub fn with_engine(&self, engine: Arc<Engine>) -> Self {
        let same_engine = {
            let guard = self.host.lock().unwrap_or_else(|e| e.into_inner());
            Arc::ptr_eq(guard.backend().engine(), &engine)
        };
        if same_engine {
            return self.clone();
        }
        let mut backend = LiveExecBackend::new(Arc::clone(&engine));
        backend.bind_weight_source(Arc::clone(&self.source));
        let budget = hardware_budget_for_engine(&engine, None);
        let spec = RequestSpec::new(1, OperationId::new("face_swap", "adain_swapper"), budget);
        let host = LocalComputeHost::new(spec, backend);
        Self {
            config: self.config.clone(),
            resolver: self.resolver.clone(),
            source: Arc::clone(&self.source),
            host: Arc::new(Mutex::new(host)),
        }
    }

    /// Borrow the [`MemoryWeightResolver`] for direct graph recording/fingerprinting.
    #[inline]
    pub fn resolver(&self) -> &MemoryWeightResolver {
        &self.resolver
    }

    /// Snapshot live backend residency / warm-cache telemetry.
    pub fn backend_stats(&self) -> LiveBackendStats {
        let guard = self.host.lock().unwrap_or_else(|e| e.into_inner());
        guard.backend().stats().clone()
    }

    /// Release ephemeral arena/staging buffers via `ExecBackend::drain_and_release_ephemeral`.
    pub fn drain_ephemeral(&self) {
        let mut guard = self.host.lock().unwrap_or_else(|e| e.into_inner());
        guard.backend_mut().drain_and_release_ephemeral();
    }

    /// Execute the full U-Net + AdaIN forward pass on NCHW `[batch, 3, S, S]` and
    /// `id_emb: [batch, embedding_dim]`, returning swapped NCHW `[-1, 1]` FP32 + telemetry.
    pub fn forward_nchw(
        &self,
        target_nchw: &[f32],
        id_emb: &[f32],
        batch: usize,
        vram_cap: Option<u64>,
    ) -> Result<(Vec<f32>, ComputeOutcome)> {
        let s = self.config.input_size;
        let expected_x = batch.saturating_mul(3 * s * s);
        let expected_e = batch.saturating_mul(self.config.embedding_dim);
        if batch == 0 || target_nchw.len() != expected_x {
            return Err(FaceSwapError::Geometry(format!(
                "AdaInSwapperNet expects [{batch}, 3, {s}, {s}] ({expected_x} elems), got len {}",
                target_nchw.len()
            )));
        }
        if id_emb.len() != expected_e {
            return Err(FaceSwapError::Geometry(format!(
                "AdaInSwapperNet expects id_emb [{batch}, {}] ({expected_e} elems), got len {}",
                self.config.embedding_dim,
                id_emb.len()
            )));
        }

        let x_desc = TensorDesc::new(vec![batch, 3, s, s], DType::F32, Layout::Nchw);
        let e_desc = TensorDesc::contiguous(vec![batch, self.config.embedding_dim], DType::F32);
        let x_bytes = encode_f32_slice(target_nchw, DType::F32).map_err(map_author_err)?;
        let e_bytes = encode_f32_slice(id_emb, DType::F32).map_err(map_author_err)?;
        let cfg = &self.config;

        let mut guard = self.host.lock().unwrap_or_else(|e| e.into_inner());
        let outcome = if vram_cap.is_none() {
            let mut req = Request::new(&mut *guard);
            req.compute(
                &[("target", x_desc), ("id_emb", e_desc)],
                &[x_bytes, e_bytes],
                &self.resolver,
                |net, ins| adain_swapper_forward(net, ins[0], ins[1], cfg),
            )
            .map_err(map_author_err)?
        } else {
            let graph = Net::record(
                &[("target", x_desc), ("id_emb", e_desc)],
                &self.resolver,
                |net, ins| adain_swapper_forward(net, ins[0], ins[1], cfg),
            )
            .map_err(map_author_err)?;
            let budget = hardware_budget_for_engine(guard.backend().engine(), vram_cap);
            let ladder = compile_plan_for(&graph, guard.backend(), &budget)
                .map_err(|e| FaceSwapError::Backend(e.to_string()))?;
            let mut map = BTreeMap::new();
            map.insert(graph.inputs[0], x_bytes);
            map.insert(graph.inputs[1], e_bytes);
            let (exec, step_down) =
                OomStepDownRunner::run(&graph, &ladder, guard.backend_mut(), &map)
                    .map_err(|e| FaceSwapError::Backend(e.to_string()))?;
            ComputeOutcome {
                exec,
                step_down,
                graph_fingerprint: graph.fingerprint,
                cache_hit: false,
            }
        };

        let out_bytes = outcome
            .exec
            .outputs
            .values()
            .next()
            .ok_or_else(|| FaceSwapError::Backend("AdaInSwapperNet graph returned no output".into()))?;
        let vals = decode_f32_slice(out_bytes, DType::F32).map_err(map_author_err)?;
        Ok((vals, outcome))
    }

    /// Run an aligned RGB face swap directly on this model's `strassen::author` backend.
    pub fn swap_aligned(
        &self,
        target_aligned: &RgbImage,
        source_embedding: &[f32],
    ) -> Result<RgbImage> {
        self.swap_aligned_with_vram_cap(target_aligned, source_embedding, None)
    }

    /// Run an aligned RGB face swap with an optional software VRAM cap.
    pub fn swap_aligned_with_vram_cap(
        &self,
        target_aligned: &RgbImage,
        source_embedding: &[f32],
        vram_cap: Option<u64>,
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

        let (out_nchw, _) = self.forward_nchw(&work_nchw, &unit_emb, 1, vram_cap)?;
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

/// Ready-to-use [`FaceSwapBackend`] wrapping a native Strassen [`AdaInSwapperNet`] on an [`Engine`].
#[derive(Debug, Clone)]
pub struct AdaInLatentSwapper {
    model: AdaInSwapperNet,
    vram_cap: Option<u64>,
}

impl AdaInLatentSwapper {
    /// Wrap an [`AdaInSwapperNet`] bound onto `engine`.
    pub fn new(model: AdaInSwapperNet, engine: Arc<Engine>) -> Self {
        Self {
            model: model.with_engine(engine),
            vram_cap: None,
        }
    }

    /// Configure an optional software VRAM cap forwarded to `OomStepDownRunner`.
    pub fn with_vram_cap(mut self, vram_cap: Option<u64>) -> Self {
        self.vram_cap = vram_cap;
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
        self.model
            .swap_aligned_with_vram_cap(target_aligned, source_embedding, self.vram_cap)
    }
}

#[cfg(test)]
mod unit_tests {
    use strassen::SmArch;

    use super::*;

    #[test]
    fn adain_2d_nchw_and_tanh_nchw_match_scalar_reference() {
        let engine = Engine::cpu(SmArch::Sm89);
        let (b, c, h, w) = (2usize, 3usize, 2usize, 3usize);
        let hw = h * w;
        let eps = 1e-5_f32;

        let x_vals: Vec<f32> = (0..(b * c * hw))
            .map(|i| ((i as f32) * 0.37 - 5.0) * 0.5)
            .collect();
        let style_vals: Vec<f32> = (0..(b * 2 * c))
            .map(|i| ((i as f32) * 0.21).sin() * 0.4)
            .collect();

        let x_bytes = encode_f32_slice(&x_vals, DType::F32).unwrap();
        let s_bytes = encode_f32_slice(&style_vals, DType::F32).unwrap();
        let x_desc = TensorDesc::new(vec![b, c, h, w], DType::F32, Layout::Nchw);
        let s_desc = TensorDesc::contiguous(vec![b, 2 * c], DType::F32);
        let resolver = MemoryWeightResolver::new();
        let budget = hardware_budget_for_engine(&engine, None);

        let mut host = LocalComputeHost::new(
            RequestSpec::new(1, OperationId::new("face_swap", "adain_test"), budget),
            LiveExecBackend::new(Arc::clone(&engine)),
        );
        let mut req = Request::new(&mut host);
        let adain_res = req
            .compute(
                &[("x", x_desc.clone()), ("style", s_desc)],
                &[x_bytes.clone(), s_bytes],
                &resolver,
                |net, ins| adain_2d_nchw(net, ins[0], ins[1], eps),
            )
            .unwrap();
        let adain_out =
            decode_f32_slice(adain_res.exec.outputs.values().next().unwrap(), DType::F32).unwrap();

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

        let tanh_res = req
            .compute(&[("x", x_desc)], &[x_bytes], &resolver, |net, ins| {
                tanh_nchw(net, ins[0])
            })
            .unwrap();
        let tanh_out =
            decode_f32_slice(tanh_res.exec.outputs.values().next().unwrap(), DType::F32).unwrap();
        for (i, (&got, &x)) in tanh_out.iter().zip(x_vals.iter()).enumerate() {
            let expected = x.tanh();
            assert!(
                (got - expected).abs() <= 1e-6,
                "tanh_nchw mismatch at {i}: got {got} vs {expected}"
            );
        }
    }
}
