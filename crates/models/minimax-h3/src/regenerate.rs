//! Open-H3-Regenerate-2K (`efficient-large-model/open-h3-regenerate-2k@0.1.0`) and
//! 345M `LatentResizer3D` (`lbh-123-ai/h3-latent-upscaler@0.1.2`, `xs-238` Track B).
//!
//! Exact port of `packages/minimax-h3/minimax_h3/latent_upscaler/architecture.py`,
//! `config.json`, `regenerate.py`, and `preparation/regenerate.py` built directly on
//! `strassen::v1::nn` (`Conv3d`, `Conv1d`, `GroupNorm`, `Linear`, `silu`, `affine_modulate`,
//! `add_in_place`) with `#![forbid(unsafe_code)]`:
//! - **`LatentResizer3D`:** `conv_in(24 -> 512)` -> `12` `ResBlockEmb3D` + `6` `TemporalConv`
//!   (`in_blocks`, 18 entries) -> trilinear spatial upsample (`align_corners = false`, `T` preserved)
//!   -> `12` `ResBlockEmb3D` + `6` `TemporalConv` (`out_blocks`, 18 entries) -> `norm_out` -> `silu`
//!   -> `conv_out(512 -> 24)` (`345,280,216` parameters exact!).
//! - **`Regenerate2kPlan` & `blend_temporal_windows`:**
//!   - `WINDOW_ROWS = 133_200` (`37 * 3600`), `OVERLAP = 7` latents, `ALIGN = 5` (`LATENTS_PER_CHUNK`)
//!     chunk-aligned equal-length windows so every window preserves H3's `(1, 4, 4, 4, 4)` rotary phase.
//!   - 2–3 shifted Euler refine steps (`shift = 6.0`, `RELEASE = (0.909375, 0.8571428571428571, 0.6666666666666666)`),
//!     rank-576 merged LoRA + rank-64 baked AdaLN curve config.
//!   - Normalized linear ramp temporal blending across overlapping windows (`blend_temporal_windows`).

use serde::{Deserialize, Serialize};
use strassen::ctx::StepCtx;
use strassen::nn::{
    Conv1d, Conv1dConfig, Conv3d, Conv3dConfig, GroupNorm, Linear, add_in_place, affine_modulate,
    contiguous, copy_into, silu, to_dtype,
};
use strassen::v1::tensor::{DType, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};
use tensorfs::format::Component;

use crate::pdd::AdalnTableLayout;
use crate::{
    H3_CANVAS_MULTIPLE, H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH, H3_LATENTS_PER_CHUNK,
    H3_PATCH_SIZE, H3_VAE_SPATIAL_COMPRESSION, MinimaxH3Error, MinimaxH3Variant, Result,
};

/// Default Hub model ref for the 345M 3D latent spatial upscaler (`LatentResizer3D`).
pub const H3_LATENT_UPSCALER_DEFAULT_REF: &str = "lbh-123-ai/h3-latent-upscaler@0.1.2";
/// Default Hub model ref for NVIDIA's Open-H3-Regenerate-2K refine LoRA + AdaLN curve overlay.
pub const H3_REGENERATE_2K_DEFAULT_REF: &str = "efficient-large-model/open-h3-regenerate-2k@0.1.0";
/// Exact parameter count of canonical `LatentResizer3D` (`latent_upscaler/config.json`).
pub const H3_LATENT_UPSCALER_PARAM_COUNT: u64 = 345_280_216;
/// Maximum single-pass spatial scale factor trained for `LatentResizer3D`
/// (`latent_upscaler/config.json::scale_range = [1.0, 4.0]`). Exceeding 4.0x in a single pass
/// feeds an out-of-distribution `scale_emb` into AdaGN and causes severe latent-grid striping.
pub const H3_LATENT_UPSCALER_MAX_SCALE: f32 = 4.0;
/// Merged Regenerate-2K LoRA rank (`preparation/regenerate.py::RANK = 576`).
pub const H3_REGENERATE_LORA_RANK: usize = 576;
/// LMS Sharp AdaLN curve rank (`preparation/regenerate.py::CURVE_RANK = 64`).
pub const H3_REGENERATE_CURVE_RANK: usize = 64;
/// Regenerate-2K shifted Euler sigma shift (`preparation/regenerate.py::SHIFT = 6.0`).
pub const H3_REGENERATE_SHIFT: f64 = 6.0;
/// NVlabs release 3-step refine sigma grid (`preparation/regenerate.py::RELEASE`).
pub const H3_REGENERATE_RELEASE_SIGMAS: [f64; 3] =
    [0.909_375, 0.857_142_857_142_857_1, 0.666_666_666_666_666_6];
/// Supported start noise strengths (`preparation/regenerate.py::STARTS`).
pub const H3_REGENERATE_STARTS: [f64; 3] = [0.7, 0.8, 0.909_375];
/// Maximum video rows per refine window (`37 * 3600 = 133_200`, one 1440p 5 s clip).
pub const H3_REGENERATE_WINDOW_ROWS: usize = 133_200;
/// Minimum latent frames shared by adjacent overlapping refine windows (`regenerate.py::OVERLAP = 7`).
pub const H3_REGENERATE_OVERLAP: usize = 7;
/// Temporal window start alignment matching the video VAE's latent chunk stride (`5`).
pub const H3_REGENERATE_ALIGN: usize = H3_LATENTS_PER_CHUNK as usize;

/// Exact 24-channel MiniMax-H3 video VAE latent normalization mean (`latent_upscaler/config.json`).
pub const H3_VIDEO_LATENT_MEAN: [f32; 24] = [
    0.858_090_34,
    -0.960_659_15,
    1.066_164,
    -0.509_032_55,
    -0.272_758_2,
    -1.367_541_4,
    -0.255_325_5,
    -0.269_075_54,
    -0.537_684_1,
    -0.046_409_73,
    0.665_737_03,
    0.196_901_28,
    -0.546_060_8,
    -0.403_534_2,
    -0.236_830_24,
    0.259_284_53,
    -0.301_339_45,
    0.211_341_99,
    -1.120_684_9,
    0.358_193_34,
    -0.042_251_438,
    0.260_483,
    0.228_640_93,
    0.705_603_2,
];

/// Exact 24-channel MiniMax-H3 video VAE latent normalization std (`latent_upscaler/config.json`).
pub const H3_VIDEO_LATENT_STD: [f32; 24] = [
    1.222_377_4,
    1.276_726_4,
    1.683_177_5,
    1.754_945_5,
    1.563_621_6,
    2.194_143_5,
    0.965_313_8,
    1.056_988_6,
    0.841_948_9,
    0.772_995_3,
    1.895_593_8,
    0.946_841_84,
    0.799_680_95,
    0.449_889,
    0.719_74,
    0.693_629_3,
    2.961_095,
    2.769_42,
    3.049_618_5,
    2.108_805_4,
    3.276_226_3,
    3.162_735_7,
    2.281_681_3,
    2.612_784_4,
];

// ============================================================================
// `LatentResizer3D` Architecture on `strassen::v1::nn` (345M)
// ============================================================================

/// Exact structural hyperparameters of `LatentResizer3D` (`latent_upscaler/config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentResizer3DConfig {
    pub in_channels: usize,
    pub channels: usize,
    pub in_blocks: usize,
    pub out_blocks: usize,
    pub embed_dim: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub temporal_every: usize,
    pub temporal_kernel: usize,
}

impl LatentResizer3DConfig {
    /// Canonical 345M `lbh-123-ai/h3-latent-upscaler@0.1.2` configuration
    /// (24 `ResBlockEmb3D` + 12 `TemporalConv` = 345,280,216 parameters).
    pub fn canonical() -> Self {
        Self {
            in_channels: 24,
            channels: 512,
            in_blocks: 12,
            out_blocks: 12,
            embed_dim: 64,
            norm_num_groups: 32,
            norm_eps: 1e-5,
            temporal_every: 2,
            temporal_kernel: 5,
        }
    }

    /// Number of `ResBlockEmb3D` modules (`in_blocks + out_blocks`, `24` for canonical).
    #[inline]
    pub fn total_res_blocks(&self) -> usize {
        self.in_blocks + self.out_blocks
    }

    /// Number of `TemporalConv` modules (`12` for canonical: 6 in `in_blocks`, 6 in `out_blocks`).
    #[inline]
    pub fn total_temporal_blocks(&self) -> usize {
        let count_half = |n: usize| -> usize {
            if self.temporal_every == 0 {
                0
            } else {
                (0..n).filter(|b| b % self.temporal_every == 0).count()
            }
        };
        count_half(self.in_blocks) + count_half(self.out_blocks)
    }

    /// Validate structural invariants (divisibility by `norm_num_groups`, odd `temporal_kernel`).
    pub fn validate(&self) -> Result<()> {
        if self.in_channels == 0
            || self.channels == 0
            || self.embed_dim == 0
            || self.norm_num_groups == 0
            || !self.channels.is_multiple_of(self.norm_num_groups)
        {
            return Err(MinimaxH3Error::Config(format!(
                "invalid LatentResizer3DConfig channels={} groups={} embed_dim={}",
                self.channels, self.norm_num_groups, self.embed_dim
            )));
        }
        if self.temporal_every > 0
            && (self.temporal_kernel == 0 || self.temporal_kernel.is_multiple_of(2))
        {
            return Err(MinimaxH3Error::Config(format!(
                "LatentResizer3D temporal_kernel must be odd and positive, got {}",
                self.temporal_kernel
            )));
        }
        Ok(())
    }

    /// Infer `LatentResizer3DConfig` from a `cozytensors/1` `"upscaler"` component (reading
    /// embedded JSON config first and falling back to tensor key/shape inspection).
    pub fn from_component(component: &Component) -> Result<Self> {
        let mut cfg = Self::canonical();
        let json: serde_json::Value =
            serde_json::from_slice(&tensorfs::format::config_json(&component.config))
                .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
        let get_usize = |k: &str| {
            json.get(k)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
        };
        if let Some(v) = get_usize("in_channels") {
            cfg.in_channels = v;
        }
        if let Some(v) = get_usize("channels") {
            cfg.channels = v;
        }
        if let Some(v) = get_usize("in_blocks") {
            cfg.in_blocks = v;
        }
        if let Some(v) = get_usize("out_blocks") {
            cfg.out_blocks = v;
        }
        if let Some(v) = get_usize("embed_dim") {
            cfg.embed_dim = v;
        }
        if let Some(v) = get_usize("norm_num_groups") {
            cfg.norm_num_groups = v;
        }
        if let Some(v) = get_usize("temporal_every") {
            cfg.temporal_every = v;
        }
        if let Some(v) = get_usize("temporal_kernel") {
            cfg.temporal_kernel = v;
        }
        if let Some(eps) = json.get("norm_eps").and_then(serde_json::Value::as_f64) {
            cfg.norm_eps = eps as f32;
        }
        for t in &component.tensors {
            match t.key.as_str() {
                "conv_in.weight" if t.shape.len() == 5 => {
                    cfg.channels = t.shape[0] as usize;
                    cfg.in_channels = t.shape[1] as usize;
                }
                "embed.0.weight" if t.shape.len() == 2 => {
                    cfg.embed_dim = t.shape[0] as usize;
                }
                k if k.ends_with(".dwconv.weight") && t.shape.len() == 5 => {
                    cfg.temporal_kernel = t.shape[2] as usize;
                }
                _ => {}
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Exact total scalar parameter count matching `latent_upscaler/config.json["param_count"]`.
    pub fn exact_param_count(&self) -> u64 {
        let manifest = LatentResizer3D::manifest(self)
            .expect("LatentResizer3D manifest dry-run must succeed for valid config");
        manifest
            .weights
            .iter()
            .map(|w| w.shape.as_slice().iter().map(|&d| d as u64).product::<u64>())
            .sum()
    }
}

/// 3D residual block with scale-embedding AdaGN conditioning (`architecture.py::ResBlockEmb3D`):
/// `h = Conv3d(SiLU(GroupNorm(x)))` -> `scale, shift = chunk(Linear(SiLU(emb)), 2)` ->
/// `h = OutNorm(h) * (1 + scale) + shift` -> `Conv3d(SiLU(h))` -> `x + h`.
#[derive(Debug, Clone)]
pub struct ResBlockEmb3D {
    pub in_norm: GroupNorm,
    pub in_conv: Conv3d,
    pub emb_proj: Linear,
    pub out_norm: GroupNorm,
    pub out_conv: Conv3d,
    pub skip: Option<Conv3d>,
    pub out_channels: usize,
}

impl ResBlockEmb3D {
    pub fn load(
        channels: usize,
        out_channels: usize,
        embed_dim: usize,
        norm_groups: usize,
        norm_eps: f32,
        loader: &WeightLoader,
    ) -> Result<Self> {
        let in_norm = loader.group_norm("in_layers.0", norm_groups, channels, norm_eps)?;
        let in_conv = loader.conv3d(
            "in_layers.2",
            Conv3dConfig::symmetric(channels, out_channels, (3, 3, 3), (1, 1, 1)),
        )?;
        let emb_proj = loader.linear_bias_no_quant("emb_layers.1", embed_dim, 2 * out_channels)?;
        let out_norm = loader.group_norm("out_norm", norm_groups, out_channels, norm_eps)?;
        let out_conv = loader.conv3d(
            "out_layers.2",
            Conv3dConfig::symmetric(out_channels, out_channels, (3, 3, 3), (1, 1, 1)),
        )?;
        let skip = if out_channels != channels {
            Some(loader.conv3d(
                "skip",
                Conv3dConfig::symmetric(channels, out_channels, (1, 1, 1), (0, 0, 0)),
            )?)
        } else {
            None
        };
        Ok(Self {
            in_norm,
            in_conv,
            emb_proj,
            out_norm,
            out_conv,
            skip,
            out_channels,
        })
    }

    /// Execute `ResBlockEmb3D` on `[B, C, T, H, W]` with scale embedding `emb` `[B, embed_dim]`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor, emb: &Tensor) -> Result<Tensor> {
        let (b, t, h_dim, w_dim) = (x.dim(0)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let c_out = self.out_channels;

        let h = self.in_norm.forward_silu(ctx, x)?;
        let h = self.in_conv.forward(ctx, &h)?;

        // `emb_layers = Sequential(SiLU(), Linear(embed_dim, 2 * out_channels))`
        let emb_act = silu(ctx, emb)?;
        let emb_out = self.emb_proj.forward(ctx, &emb_act)?; // [B, 2 * c_out]
        // Upstream order: `scale, shift = torch.chunk(emb_out, 2, dim=1)`
        let scale = contiguous(ctx, &emb_out.narrow(1, 0, c_out)?)?;
        let shift = contiguous(ctx, &emb_out.narrow(1, c_out, c_out)?)?;

        // `out_norm(h) * (1 + scale) + shift`: permute to [B, T, H, W, C] so `nn::affine_modulate`
        // broadcasts [B, C] cleanly over `T * H * W` voxels per batch item!
        let h_norm = self.out_norm.forward(ctx, &h)?;
        let h_ndhwc = contiguous(ctx, &h_norm.permute(&[0, 2, 3, 4, 1])?)?;
        let h_mod_ndhwc = affine_modulate(ctx, &h_ndhwc, &shift, &scale)?;
        let h_mod = contiguous(ctx, &h_mod_ndhwc.permute(&[0, 4, 1, 2, 3])?)?;

        let h_act = silu(ctx, &h_mod)?;
        let h_out = self.out_conv.forward(ctx, &h_act)?;

        let mut skipped = match &self.skip {
            Some(conv) => conv.forward(ctx, x)?,
            None => contiguous(ctx, x)?,
        };
        add_in_place(ctx, &mut skipped, &h_out)?;
        // Shape assertion guard for debug clarity: [B, c_out, T, H, W]
        debug_assert_eq!(skipped.shape(), &[b, c_out, t, h_dim, w_dim]);
        Ok(skipped)
    }
}

/// Depthwise temporal convolution + pointwise projection residual block (`architecture.py::TemporalConv`):
/// `x + pwconv(dwconv(SiLU(GroupNorm(x))))`.
///
/// Exact safetensors weight keys:
/// - `norm.{weight,bias}` `[C]`
/// - `dwconv.weight` `[C, 1, kernel_size, 1, 1]` + `dwconv.bias` `[C]`
/// - `pwconv.weight` `[C, C, 1, 1, 1]` + `pwconv.bias` `[C]`
#[derive(Debug, Clone)]
pub struct TemporalConv {
    pub norm: GroupNorm,
    pub dwconv_weight: WeightTensor,
    pub dwconv_bias: WeightTensor,
    pub pwconv: Conv3d,
    pub channels: usize,
    pub kernel_size: usize,
}

impl TemporalConv {
    pub fn load(
        channels: usize,
        kernel_size: usize,
        norm_groups: usize,
        norm_eps: f32,
        loader: &WeightLoader,
    ) -> Result<Self> {
        let norm = loader.group_norm("norm", norm_groups, channels, norm_eps)?;
        // Declare exact 5D depthwise Conv3d safetensors shapes `[C, 1, k, 1, 1]` and `[C]`.
        let dwconv_weight = loader.tensor("dwconv.weight", [channels, 1, kernel_size, 1, 1])?;
        let dwconv_bias = loader.tensor("dwconv.bias", [channels])?;
        let pwconv = loader.conv3d(
            "pwconv",
            Conv3dConfig::symmetric(channels, channels, (1, 1, 1), (0, 0, 0)),
        )?;
        Ok(Self {
            norm,
            dwconv_weight,
            dwconv_bias,
            pwconv,
            channels,
            kernel_size,
        })
    }

    /// Execute `TemporalConv` on `[B, C, T, H, W]`.
    ///
    /// Executes the depthwise `(k, 1, 1)` temporal conv cleanly via `strassen::nn::Conv1d`
    /// (`groups = C`, `padding = k / 2`) over `[B * H * W, C, T]` without leaving `strassen::v1`.
    pub fn forward(&self, ctx: &StepCtx, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h_dim, w_dim) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        let h = self.norm.forward_silu(ctx, x)?;

        // Permute [B, C, T, H, W] -> [B, H, W, C, T] -> view [B * H * W, C, T]
        let bhwct = contiguous(ctx, &h.permute(&[0, 3, 4, 1, 2])?)?;
        let folded = bhwct.view([b * h_dim * w_dim, c, t])?;
        let dw = Conv1d {
            weight: self.dwconv_weight.clone(),
            bias: Some(self.dwconv_bias.clone()),
            config: Conv1dConfig::new(c, c, self.kernel_size)
                .with_padding(self.kernel_size / 2)
                .with_groups(c)
                .with_dtype(folded.dtype()),
            lora_target: self.dwconv_weight.key.clone(),
        };
        let dw_out = dw.forward(ctx, &folded)?;
        // Restore [B * H * W, C, T] -> [B, H, W, C, T] -> [B, C, T, H, W]
        let dw_5d = contiguous(
            ctx,
            &dw_out.view([b, h_dim, w_dim, c, t])?.permute(&[0, 3, 4, 1, 2])?,
        )?;

        let pw_out = self.pwconv.forward(ctx, &dw_5d)?;
        let mut out = contiguous(ctx, x)?;
        add_in_place(ctx, &mut out, &pw_out)?;
        Ok(out)
    }
}

/// One interleaved module entry in `LatentResizer3D`'s `in_blocks` or `out_blocks`.
#[derive(Debug, Clone)]
pub enum ResizerBlock {
    Res(Box<ResBlockEmb3D>),
    Temporal(Box<TemporalConv>),
}

/// Inner pinned modules of [`LatentResizer3D`].
#[derive(Debug, Clone)]
struct LatentResizer3DInner {
    conv_in: Conv3d,
    embed_0: Linear,
    embed_2: Linear,
    in_blocks: Vec<ResizerBlock>,
    out_blocks: Vec<ResizerBlock>,
    norm_out: GroupNorm,
    conv_out: Conv3d,
}

/// Complete 345M `LatentResizer3D` (`lbh-123-ai/h3-latent-upscaler@0.1.2`) on `strassen::v1::nn`.
#[derive(Debug)]
pub struct LatentResizer3D {
    pub config: LatentResizer3DConfig,
    weights: PinnedModule<LatentResizer3DInner>,
    pub manifest: WeightManifest,
}

impl LatentResizer3D {
    /// Declare and bind every safetensors weight of `LatentResizer3D` via [`WeightLoader`].
    pub fn load(config: &LatentResizer3DConfig, loader: &WeightLoader) -> Result<Self> {
        config.validate()?;
        let c = config.channels;
        let weights = loader.pinned_group("latent_resizer_3d", |w| {
            let conv_in = w.conv3d(
                "conv_in",
                Conv3dConfig::symmetric(config.in_channels, c, (3, 3, 3), (1, 1, 1)),
            )?;
            let embed_0 = w.linear_bias_no_quant("embed.0", 1, config.embed_dim)?;
            let embed_2 = w.linear_bias_no_quant("embed.2", config.embed_dim, config.embed_dim)?;

            let load_half = |stage_name: &str, count: usize| -> strassen::Result<Vec<ResizerBlock>> {
                let mut blocks = Vec::new();
                let mut list_idx = 0usize;
                for b in 0..count {
                    let res_loader = w.pp(format!("{stage_name}.{list_idx}"));
                    blocks.push(ResizerBlock::Res(Box::new(
                        ResBlockEmb3D::load(
                            c,
                            c,
                            config.embed_dim,
                            config.norm_num_groups,
                            config.norm_eps,
                            &res_loader,
                        )
                        .map_err(|e| strassen::Error::Config(e.to_string()))?,
                    )));
                    list_idx += 1;
                    if config.temporal_every > 0 && b % config.temporal_every == 0 {
                        let tmp_loader = w.pp(format!("{stage_name}.{list_idx}"));
                        blocks.push(ResizerBlock::Temporal(Box::new(
                            TemporalConv::load(
                                c,
                                config.temporal_kernel,
                                config.norm_num_groups,
                                config.norm_eps,
                                &tmp_loader,
                            )
                            .map_err(|e| strassen::Error::Config(e.to_string()))?,
                        )));
                        list_idx += 1;
                    }
                }
                Ok(blocks)
            };

            let in_blocks = load_half("in_blocks", config.in_blocks)?;
            let out_blocks = load_half("out_blocks", config.out_blocks)?;
            let norm_out = w.group_norm("norm_out", config.norm_num_groups, c, config.norm_eps)?;
            let conv_out = w.conv3d(
                "conv_out",
                Conv3dConfig::symmetric(c, config.in_channels, (3, 3, 3), (1, 1, 1)),
            )?;

            Ok(LatentResizer3DInner {
                conv_in,
                embed_0,
                embed_2,
                in_blocks,
                out_blocks,
                norm_out,
                conv_out,
            })
        })?;
        let manifest = loader.finish_manifest();

        Ok(Self {
            config: config.clone(),
            weights,
            manifest,
        })
    }

    /// Build the authoritative safetensors [`WeightManifest`] via `WeightLoader::manifest()` dry-run
    /// (single source of truth matching `lbh-123-ai/h3-latent-upscaler@0.1.2`).
    pub fn manifest(config: &LatentResizer3DConfig) -> Result<WeightManifest> {
        let loader = WeightLoader::manifest();
        let _ = Self::load(config, &loader)?;
        Ok(loader.finish_manifest())
    }

    /// Forward pass matching `architecture.py::LatentResizer3D.forward`:
    /// `conv_in -> in_blocks -> interpolate(trilinear, align_corners=False) -> out_blocks -> norm_out -> silu -> conv_out`.
    ///
    /// Accepts `[B, C, T, H, W]` latents and either an explicit `target_size = Some((t_out, h_out, w_out))`
    /// or `scale = Some(s)` (rounding `(T, H, W)` by `s`, or keeping `T` unchanged when `target_size`
    /// preserves `T`). Returns `x` unchanged if neither resizes the tensor. Runs natively on both
    /// CPU and CUDA (`conv3d_bf16`/`conv3d_f32` + grouped `conv1d_f32`) with bounded O(1)-block scratch.
    pub fn forward(
        &self,
        ctx: &StepCtx,
        x: &Tensor,
        scale: Option<f32>,
        target_size: Option<(usize, usize, usize)>,
    ) -> Result<Tensor> {
        x.validate_live()?;
        if !matches!(x.dtype(), DType::Bf16 | DType::F32) {
            return Err(strassen::Error::Unsupported(format!(
                "LatentResizer3D::forward supports BF16 and F32 inputs only, got {}",
                x.dtype()
            ))
            .into());
        }
        if x.ndim() != 5 {
            return Err(MinimaxH3Error::Geometry(format!(
                "LatentResizer3D expects 5D [B, C, T, H, W], got {:?}",
                x.shape()
            )));
        }
        let (b, c, t_in, h_in, w_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
        if c != self.config.in_channels {
            return Err(MinimaxH3Error::Geometry(format!(
                "LatentResizer3D input channels {c} != configured {}",
                self.config.in_channels
            )));
        }
        const SCALE_TOL: f32 = 1e-4;
        let effective_scale = match scale {
            Some(s) => {
                if !s.is_finite() || s <= 0.0 || s > H3_LATENT_UPSCALER_MAX_SCALE + SCALE_TOL {
                    return Err(MinimaxH3Error::Geometry(format!(
                        "LatentResizer3D scale must be finite in (0, {}], got {s}",
                        H3_LATENT_UPSCALER_MAX_SCALE
                    )));
                }
                Some(s.min(H3_LATENT_UPSCALER_MAX_SCALE))
            }
            None => None,
        };
        let target = match (target_size, effective_scale) {
            (Some(sz), _) => sz,
            (None, Some(s)) => (
                ((t_in as f32) * s).round().max(1.0) as usize,
                ((h_in as f32) * s).round().max(1.0) as usize,
                ((w_in as f32) * s).round().max(1.0) as usize,
            ),
            (None, None) => return Ok(contiguous(ctx, x)?),
        };
        if target == (t_in, h_in, w_in) {
            return Ok(contiguous(ctx, x)?);
        }

        let (t_out, h_out, w_out) = target;
        if t_out == 0 || h_out == 0 || w_out == 0 {
            return Err(MinimaxH3Error::Geometry(format!(
                "LatentResizer3D target dimensions must be positive, got ({t_out}, {h_out}, {w_out})"
            )));
        }
        let h_ratio = (h_out as f32) / (h_in as f32);
        let w_ratio = (w_out as f32) / (w_in as f32);
        if h_ratio > H3_LATENT_UPSCALER_MAX_SCALE + SCALE_TOL
            || w_ratio > H3_LATENT_UPSCALER_MAX_SCALE + SCALE_TOL
        {
            return Err(MinimaxH3Error::Geometry(format!(
                "LatentResizer3D supports single-pass spatial upscaling up to {}x \
                 (got ({h_in}, {w_in}) -> ({h_out}, {w_out})); upsample draft to 768p or split into multiple passes",
                H3_LATENT_UPSCALER_MAX_SCALE
            )));
        }
        let out_dtype = x.dtype();
        let ch = self.config.channels;

        let res = ctx.scoped_out([b, c, t_out, h_out, w_out], out_dtype, |s, out| {
            self.weights.with_pinned(s, |inner| {
                // Match activation dtype to `conv_in` weights (BF16 on live CUDA checkpoints,
                // F32/BF16 on CPU tests) and convert output back to `out_dtype`.
                let work_dtype = match inner.conv_in.weight.dtype {
                    DType::Bf16 | DType::F32 if s.engine().is_cuda() => inner.conv_in.weight.dtype,
                    _ => out_dtype,
                };
                let x_work = if x.dtype() == work_dtype {
                    contiguous(s, x)?
                } else {
                    to_dtype(s, x, work_dtype)?
                };

                // `scale_emb = full((B, 1), scale - 1.0)` matching `architecture.py::_forward_seg`
                let offset = effective_scale.map_or(0.0_f32, |sc| sc - 1.0);
                let emb_in_vals = vec![offset; b];
                let emb_in = match work_dtype {
                    DType::Bf16 => s.from_host_f32_as_bf16(&emb_in_vals, [b, 1])?,
                    DType::F32 => s.from_host_f32(&emb_in_vals, [b, 1])?,
                    other => {
                        return Err(strassen::Error::Unsupported(format!(
                            "LatentResizer3D::forward supports BF16 and F32 inputs only, got {other}"
                        )));
                    }
                };
                let emb = inner.embed_0.forward(s, &emb_in)?;
                let emb = silu(s, &emb)?;
                let emb = inner.embed_2.forward(s, &emb)?;

                // Stage 1: `conv_in` + `in_blocks` in ping-pong buffers so 18 blocks use O(1) scratch.
                let up_init = s.scoped_out([b, ch, t_out, h_out, w_out], work_dtype, |s1, up_out| {
                    let mut cur = s1.alloc([b, ch, t_in, h_in, w_in], work_dtype)?;
                    let mut next = s1.alloc([b, ch, t_in, h_in, w_in], work_dtype)?;
                    s1.scope(|cs| {
                        let init = inner.conv_in.forward(cs, &x_work)?;
                        copy_into(cs, &init, &mut cur)
                    })?;
                    for blk in &inner.in_blocks {
                        s1.scope(|bs| {
                            let y = match blk {
                                ResizerBlock::Res(r) => r
                                    .forward(bs, &cur, &emb)
                                    .map_err(|e| strassen::Error::Kernel(e.to_string()))?,
                                ResizerBlock::Temporal(tc) => tc
                                    .forward(bs, &cur)
                                    .map_err(|e| strassen::Error::Kernel(e.to_string()))?,
                            };
                            copy_into(bs, &y, &mut next)
                        })?;
                        std::mem::swap(&mut cur, &mut next);
                    }
                    s1.scope(|is| {
                        let up = interpolate_trilinear_5d(is, &cur, target)
                            .map_err(|e| strassen::Error::Kernel(e.to_string()))?;
                        copy_into(is, &up, up_out)
                    })
                })?;

                // Stage 2: `out_blocks` in ping-pong buffers + `norm_out -> silu -> conv_out`.
                let mut cur = up_init;
                let mut next = s.alloc([b, ch, t_out, h_out, w_out], work_dtype)?;
                for blk in &inner.out_blocks {
                    s.scope(|bs| {
                        let y = match blk {
                            ResizerBlock::Res(r) => r
                                .forward(bs, &cur, &emb)
                                .map_err(|e| strassen::Error::Kernel(e.to_string()))?,
                            ResizerBlock::Temporal(tc) => tc
                                .forward(bs, &cur)
                                .map_err(|e| strassen::Error::Kernel(e.to_string()))?,
                        };
                        copy_into(bs, &y, &mut next)
                    })?;
                    std::mem::swap(&mut cur, &mut next);
                }

                s.scope(|fs| {
                    let h = inner.norm_out.forward_silu(fs, &cur)?;
                    let y = inner.conv_out.forward(fs, &h)?;
                    if y.dtype() == out_dtype {
                        copy_into(fs, &y, out)
                    } else {
                        let cast = to_dtype(fs, &y, out_dtype)?;
                        copy_into(fs, &cast, out)
                    }
                })
            })
        })?;
        Ok(res)
    }
}

/// Exact PyTorch `F.interpolate(x, size=(t_out, h_out, w_out), mode="trilinear", align_corners=False)`
/// on 5D `[B, C, T, H, W]` tensors (collapses seamlessly to bilinear when `t_out == t_in`).
///
/// Note: executes via host FP32 round-trip (`to_host_f32` + `from_host_f32`), so this helper is
/// not valid inside an active CUDA graph capture region (call outside `StepGraph` capture or inside
/// `StepCtx::no_graph`). Supports `DType::Bf16` and `DType::F32` only.
pub fn interpolate_trilinear_5d(
    ctx: &StepCtx,
    x: &Tensor,
    target_size: (usize, usize, usize),
) -> Result<Tensor> {
    x.validate_live()?;
    if !matches!(x.dtype(), DType::Bf16 | DType::F32) {
        return Err(strassen::Error::Unsupported(format!(
            "interpolate_trilinear_5d supports BF16 and F32 inputs only, got {}",
            x.dtype()
        ))
        .into());
    }
    if x.ndim() != 5 {
        return Err(MinimaxH3Error::Geometry(format!(
            "interpolate_trilinear_5d expects 5D [B, C, T, H, W], got {:?}",
            x.shape()
        )));
    }
    let (b, c, t_in, h_in, w_in) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?, x.dim(4)?);
    let (t_out, h_out, w_out) = target_size;
    if t_in == 0 || h_in == 0 || w_in == 0 || t_out == 0 || h_out == 0 || w_out == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "interpolate_trilinear_5d requires positive dims, got in=({t_in},{h_in},{w_in}) out=({t_out},{h_out},{w_out})"
        )));
    }
    if target_size == (t_in, h_in, w_in) {
        return Ok(contiguous(ctx, x)?);
    }

    let x_c = contiguous(ctx, x)?;
    let src = ctx.to_host_f32(&x_c)?;
    let dst = interpolate_trilinear_f32(&src, b, c, (t_in, h_in, w_in), target_size)?;
    let out = match x.dtype() {
        DType::Bf16 => ctx.from_host_f32_as_bf16(&dst, [b, c, t_out, h_out, w_out])?,
        DType::F32 => ctx.from_host_f32(&dst, [b, c, t_out, h_out, w_out])?,
        other => {
            return Err(strassen::Error::Unsupported(format!(
                "interpolate_trilinear_5d supports BF16 and F32 inputs only, got {other}"
            ))
            .into());
        }
    };
    Ok(out)
}

fn interp_axis_plan(in_len: usize, out_len: usize) -> Vec<(usize, usize, f64)> {
    (0..out_len)
        .map(|i| {
            if in_len == out_len {
                (i, i, 0.0)
            } else {
                let raw = ((i as f64) + 0.5) * (in_len as f64) / (out_len as f64) - 0.5;
                let clamped = raw.clamp(0.0, (in_len - 1) as f64);
                let i0 = clamped.floor() as usize;
                let i1 = (i0 + 1).min(in_len - 1);
                (i0, i1, clamped - (i0 as f64))
            }
        })
        .collect()
}

/// Pure FP64-accumulated trilinear interpolation matching `F.interpolate(..., mode="trilinear", align_corners=False)`.
pub fn interpolate_trilinear_f32(
    src: &[f32],
    batch: usize,
    channels: usize,
    in_size: (usize, usize, usize),
    out_size: (usize, usize, usize),
) -> Result<Vec<f32>> {
    let (t_in, h_in, w_in) = in_size;
    let (t_out, h_out, w_out) = out_size;
    if batch == 0
        || channels == 0
        || t_in == 0
        || h_in == 0
        || w_in == 0
        || t_out == 0
        || h_out == 0
        || w_out == 0
    {
        return Err(MinimaxH3Error::Geometry(format!(
            "interpolate_trilinear_f32 requires positive dims, got b={batch} c={channels} in={in_size:?} out={out_size:?}"
        )));
    }
    let bc_total = batch.checked_mul(channels).ok_or_else(|| {
        MinimaxH3Error::Geometry("interpolate_trilinear_f32 batch * channels overflows usize".into())
    })?;
    let in_plane = t_in
        .checked_mul(h_in)
        .and_then(|v| v.checked_mul(w_in))
        .ok_or_else(|| {
            MinimaxH3Error::Geometry("interpolate_trilinear_f32 input volume overflows usize".into())
        })?;
    let expected_in = bc_total.checked_mul(in_plane).ok_or_else(|| {
        MinimaxH3Error::Geometry("interpolate_trilinear_f32 input len overflows usize".into())
    })?;
    if src.len() != expected_in {
        return Err(MinimaxH3Error::Geometry(format!(
            "interpolate_trilinear_f32 src len {} != [{batch}, {channels}, {t_in}, {h_in}, {w_in}] ({expected_in})",
            src.len()
        )));
    }
    let out_plane = t_out
        .checked_mul(h_out)
        .and_then(|v| v.checked_mul(w_out))
        .ok_or_else(|| {
            MinimaxH3Error::Geometry("interpolate_trilinear_f32 output volume overflows usize".into())
        })?;
    let expected_out = bc_total.checked_mul(out_plane).ok_or_else(|| {
        MinimaxH3Error::Geometry("interpolate_trilinear_f32 output len overflows usize".into())
    })?;

    let t_plan = interp_axis_plan(t_in, t_out);
    let h_plan = interp_axis_plan(h_in, h_out);
    let w_plan = interp_axis_plan(w_in, w_out);

    let mut out = vec![0.0_f32; expected_out];

    for bc in 0..bc_total {
        let s_base = bc * in_plane;
        let d_base = bc * out_plane;
        for (ot, &(t0, t1, wt)) in t_plan.iter().enumerate() {
            let wt0 = 1.0 - wt;
            for (oh, &(y0, y1, wy)) in h_plan.iter().enumerate() {
                let wy0 = 1.0 - wy;
                let dst_row = d_base + (ot * h_out + oh) * w_out;
                let s00 = s_base + (t0 * h_in + y0) * w_in;
                let s01 = s_base + (t0 * h_in + y1) * w_in;
                let s10 = s_base + (t1 * h_in + y0) * w_in;
                let s11 = s_base + (t1 * h_in + y1) * w_in;
                for (ow, &(x0, x1, wx)) in w_plan.iter().enumerate() {
                    let wx0 = 1.0 - wx;
                    let v00 = f64::from(src[s00 + x0]) * wx0 + f64::from(src[s00 + x1]) * wx;
                    let v01 = f64::from(src[s01 + x0]) * wx0 + f64::from(src[s01 + x1]) * wx;
                    let v10 = f64::from(src[s10 + x0]) * wx0 + f64::from(src[s10 + x1]) * wx;
                    let v11 = f64::from(src[s11 + x0]) * wx0 + f64::from(src[s11 + x1]) * wx;
                    let v0 = v00 * wy0 + v01 * wy;
                    let v1 = v10 * wy0 + v11 * wy;
                    out[dst_row + ow] = (v0 * wt0 + v1 * wt) as f32;
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Regenerate-2K Target Resolution, Shifted Schedule, & Overlapping Temporal Planner
// ============================================================================

/// Target output resolution tier for Regenerate-2K (`regenerate.py::TARGETS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RegenerateResolution {
    R768p,
    R1080p,
    R1440p,
    R2160p,
}

impl RegenerateResolution {
    /// Canonical `(computed_height, computed_width, kept_height)` for 16:9 (`regenerate.py::TARGETS`).
    #[inline]
    pub const fn canonical_16_9(self) -> (u32, u32, u32) {
        match self {
            Self::R768p => (768, 1344, 768),
            Self::R1080p => (1088, 1920, 1080),
            Self::R1440p => (1440, 2560, 1440),
            Self::R2160p => (2176, 3840, 2160),
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "768p" => Ok(Self::R768p),
            "1080p" => Ok(Self::R1080p),
            "1440p" | "2k" => Ok(Self::R1440p),
            "2160p" | "4k" => Ok(Self::R2160p),
            other => Err(MinimaxH3Error::Config(format!(
                "unknown Regenerate-2K resolution {other:?}; expected 768p|1080p|1440p|2160p"
            ))),
        }
    }
}

/// Sparse-attention refine preset (`regenerate.py::PRESETS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegeneratePreset {
    /// All refine steps run dense (`tau = 1.0`).
    Full,
    /// First step dense, remaining sparse (`tau = 1.0`, NVIDIA `sol_engine`).
    Standard,
    /// All steps sparse (`tau = 1.75`, NVIDIA `sol_engine_fast`).
    Draft,
}

impl RegeneratePreset {
    /// Parse a Regenerate-2K quality preset (`"full" | "standard" | "draft"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "standard" | "" => Ok(Self::Standard),
            "draft" | "fast" => Ok(Self::Draft),
            other => Err(MinimaxH3Error::Config(format!(
                "unknown Regenerate-2K preset {other:?}; expected full|standard|draft"
            ))),
        }
    }

    /// `(dense_steps_opt, tau)`: `None` means every step runs dense.
    #[inline]
    pub const fn dense_and_tau(self) -> (Option<usize>, f32) {
        match self {
            Self::Full => (None, 1.0),
            Self::Standard => (Some(1), 1.0),
            Self::Draft => (Some(0), 1.75),
        }
    }
}

/// Compute `(computed_hw, kept_hw)` for `resolution` given a `draft_hw = (H, W)` canvas,
/// matching `regenerate.py::target`. Refuses zero draft dimensions loudly.
pub fn target_canvas(
    resolution: RegenerateResolution,
    draft_hw: (u32, u32),
) -> Result<((u32, u32), (u32, u32))> {
    if draft_hw.0 == 0 || draft_hw.1 == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "Regenerate-2K draft canvas dimensions must be positive, got {draft_hw:?}"
        )));
    }
    let (height, width, keep) = resolution.canonical_16_9();
    if resolution == RegenerateResolution::R768p {
        return Ok((draft_hw, draft_hw));
    }
    if draft_hw == (H3_DEFAULT_HEIGHT, H3_DEFAULT_WIDTH) {
        return Ok(((height, width), (keep, width)));
    }
    if draft_hw == (H3_DEFAULT_WIDTH, H3_DEFAULT_HEIGHT) {
        return Ok(((width, height), (width, keep)));
    }
    let mut scale = (f64::from(keep) / f64::from(draft_hw.0.min(draft_hw.1)))
        .min((f64::from(height) * f64::from(width) / (f64::from(draft_hw.0) * f64::from(draft_hw.1))).sqrt());
    let grid = H3_CANVAS_MULTIPLE;
    loop {
        let kept_h = 2 * ((f64::from(draft_hw.0) * scale / 2.0).round() as u32).max(1);
        let kept_w = 2 * ((f64::from(draft_hw.1) * scale / 2.0).round() as u32).max(1);
        let comp_h = kept_h.div_ceil(grid) * grid;
        let comp_w = kept_w.div_ceil(grid) * grid;
        if u64::from(comp_h) * u64::from(comp_w) <= u64::from(height) * u64::from(width) {
            return Ok(((comp_h, comp_w), (kept_h, kept_w)));
        }
        scale *= 0.995;
    }
}

/// Ordered latent spatial sizes `(H_lat, W_lat)` the upscaler produces (`regenerate.py::upscale_passes`).
/// `2160p` passes through the `1440p` upscaler ceiling first, then upscales to `2160p`.
/// If any hop would exceed `LatentResizer3D`'s trained `4.0x` single-pass ceiling (for example,
/// when precomputed latents smaller than 768p are supplied directly), that hop is split into
/// geometrically spaced even-aligned intermediate passes so every pass stays strictly `<= 4.0x`.
pub fn upscale_passes(
    resolution: RegenerateResolution,
    draft_hw: (u32, u32),
) -> Result<Vec<(usize, usize)>> {
    if draft_hw.0 == 0 || draft_hw.1 == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "Regenerate-2K draft canvas dimensions must be positive, got {draft_hw:?}"
        )));
    }
    if resolution == RegenerateResolution::R768p {
        return Ok(Vec::new());
    }
    let (ch, cw) = target_canvas(RegenerateResolution::R1440p, draft_hw)?.0;
    let (wh, ww) = target_canvas(resolution, draft_hw)?.0;
    let r = H3_VAE_SPATIAL_COMPRESSION as usize;
    let ceiling = ((ch as usize) / r, (cw as usize) / r);
    let wanted = ((wh as usize) / r, (ww as usize) / r);
    let raw_targets = if wanted.0 * wanted.1 > ceiling.0 * ceiling.1 {
        vec![ceiling, wanted]
    } else {
        vec![wanted]
    };

    let max_factor = H3_LATENT_UPSCALER_MAX_SCALE as usize;
    let align = (H3_PATCH_SIZE[1] as usize).max(1);
    let snap_even = |val: f64, lo: usize, hi: usize| -> usize {
        let rounded = ((val / (align as f64)).round().max(1.0) as usize) * align;
        rounded.clamp(lo, hi)
    };

    let mut cur = (((draft_hw.0 as usize) / r).max(1), ((draft_hw.1 as usize) / r).max(1));
    let mut passes = Vec::with_capacity(raw_targets.len());
    for dst in raw_targets {
        while dst.0 > cur.0.saturating_mul(max_factor) || dst.1 > cur.1.saturating_mul(max_factor) {
            let max_ratio = ((dst.0 as f64) / (cur.0 as f64)).max((dst.1 as f64) / (cur.1 as f64));
            let remaining_hops = max_ratio.log(f64::from(H3_LATENT_UPSCALER_MAX_SCALE)).ceil().max(2.0);
            let step_h = ((dst.0 as f64) / (cur.0 as f64)).powf(1.0 / remaining_hops);
            let step_w = ((dst.1 as f64) / (cur.1 as f64)).powf(1.0 / remaining_hops);
            let next_even_h = ((cur.0 / align) + 1) * align;
            let next_even_w = ((cur.1 / align) + 1) * align;
            let mid_h = snap_even(
                (cur.0 as f64) * step_h,
                next_even_h.min(dst.0),
                dst.0.min(cur.0.saturating_mul(max_factor)),
            );
            let mid_w = snap_even(
                (cur.1 as f64) * step_w,
                next_even_w.min(dst.1),
                dst.1.min(cur.1.saturating_mul(max_factor)),
            );
            let next = (mid_h.max(next_even_h).min(dst.0), mid_w.max(next_even_w).min(dst.1));
            if next == cur || next == dst {
                break;
            }
            passes.push(next);
            cur = next;
        }
        passes.push(dst);
        cur = dst;
    }
    Ok(passes)
}

/// Exact shifted refine sigma grid without terminal zero (`preparation/regenerate.py::shifted_grid`):
/// even steps in unshifted sigma from `start`, then `s * x / (1 + (s - 1) * x)`.
pub fn regenerate_shifted_grid(start: f64, steps: usize, shift: f64) -> Result<Vec<f64>> {
    if !start.is_finite() || start <= 0.0 || start >= 1.0 {
        return Err(MinimaxH3Error::Schedule(format!(
            "Regenerate-2K start sigma must be in (0, 1), got {start}"
        )));
    }
    if steps == 0 {
        return Err(MinimaxH3Error::Schedule(
            "Regenerate-2K steps must be >= 1".into(),
        ));
    }
    if !shift.is_finite() || shift <= 0.0 {
        return Err(MinimaxH3Error::Schedule(format!(
            "Regenerate-2K shift must be finite and positive, got {shift}"
        )));
    }
    let raw = start / (shift - (shift - 1.0) * start);
    let mut sigmas = Vec::with_capacity(steps);
    sigmas.push(start);
    for i in 1..steps {
        let x = raw * (1.0 - (i as f64) / (steps as f64));
        sigmas.push(shift * x / (1.0 + (shift - 1.0) * x));
    }
    Ok(sigmas)
}

/// Exact refine sigma grid for `start` (`preparation/regenerate.py::refine_sigmas`):
/// - `start == 0.909375` -> exact 3-step `H3_REGENERATE_RELEASE_SIGMAS`
/// - `start == 0.7` -> 2 shifted steps (`shift = 6.0`)
/// - `start == 0.8` -> 2 shifted steps (`shift = 6.0`)
pub fn regenerate_sigmas(start: f64) -> Result<Vec<f64>> {
    if (start - H3_REGENERATE_RELEASE_SIGMAS[0]).abs() == 0.0 {
        return Ok(H3_REGENERATE_RELEASE_SIGMAS.to_vec());
    }
    if !start.is_finite() || start <= 0.0 || start >= 1.0 {
        return Err(MinimaxH3Error::Schedule(format!(
            "Regenerate-2K start sigma must be in (0, 1), got {start}"
        )));
    }
    let unshifted = |v: f64| v / (H3_REGENERATE_SHIFT - (H3_REGENERATE_SHIFT - 1.0) * v);
    let steps = (3.0 * unshifted(start) / unshifted(H3_REGENERATE_RELEASE_SIGMAS[0]) - 1e-9)
        .ceil()
        .max(1.0) as usize;
    regenerate_shifted_grid(start, steps, H3_REGENERATE_SHIFT)
}

/// One equal-length, align-5 temporal refine window over `[0..latent_frames)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalWindow {
    pub index: usize,
    pub start_frame: usize,
    pub num_frames: usize,
    pub start_row: usize,
    pub num_rows: usize,
}

impl TemporalWindow {
    #[inline]
    pub fn end_frame(&self) -> usize {
        self.start_frame + self.num_frames
    }
}

/// Plan the fewest equal-length overlapping temporal windows covering `latent_frames` such that:
/// - Every window has `num_frames * rows_per_frame <= window_rows` (`WINDOW_ROWS = 133_200`).
/// - Every window starts on a multiple of `align` (`5`, preserving H3's `1/4/4/4/4` VAE phase).
/// - The last window terminates cleanly at `latent_frames` (`start + num_frames == latent_frames`),
///   so when `latent_frames = 5n + 2`, every window is also a valid `5k + 2` clip!
/// - Every adjacent pair shares at least `overlap` (`7`) latent frames.
pub fn plan_temporal_windows(
    latent_frames: usize,
    latent_height: usize,
    latent_width: usize,
    window_rows: usize,
    overlap: usize,
    align: usize,
) -> Result<Vec<TemporalWindow>> {
    if latent_frames == 0 || latent_height == 0 || latent_width == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "Regenerate-2K latent dims must be positive, got ({latent_frames}, {latent_height}, {latent_width})"
        )));
    }
    let ph = H3_PATCH_SIZE[1] as usize;
    let pw = H3_PATCH_SIZE[2] as usize;
    if !latent_height.is_multiple_of(ph) || !latent_width.is_multiple_of(pw) {
        return Err(MinimaxH3Error::Geometry(format!(
            "Regenerate-2K latent spatial dims ({latent_height}, {latent_width}) must be even for (1,2,2) patches"
        )));
    }
    if align == 0 || window_rows == 0 {
        return Err(MinimaxH3Error::Config(
            "Regenerate-2K align and window_rows must be >= 1".into(),
        ));
    }

    let rows_per_frame = (latent_height / ph) * (latent_width / pw);
    if latent_frames * rows_per_frame <= window_rows {
        return Ok(vec![TemporalWindow {
            index: 0,
            start_frame: 0,
            num_frames: latent_frames,
            start_row: 0,
            num_rows: latent_frames * rows_per_frame,
        }]);
    }

    let max_frames = window_rows / rows_per_frame;
    // Choose largest window length `len <= max_frames` such that `(latent_frames - len) % align == 0`
    // (guarantees final window starts on a multiple of `align` AND preserves `5k + 2` clip length!).
    let rem = latent_frames % align;
    let mut len = max_frames;
    while len > 0 && len % align != rem {
        len -= 1;
    }
    if len <= overlap {
        return Err(MinimaxH3Error::Geometry(format!(
            "Regenerate-2K window budget ({window_rows} rows, {rows_per_frame} rows/frame -> len={len}) cannot fit overlap={overlap}"
        )));
    }

    // Maximum aligned stride between consecutive windows so overlap >= `overlap`.
    let max_stride = ((len - overlap) / align) * align;
    if max_stride == 0 {
        return Err(MinimaxH3Error::Geometry(format!(
            "Regenerate-2K aligned stride is 0 for len={len}, overlap={overlap}, align={align}"
        )));
    }

    let span = latent_frames - len; // divisible by `align`
    let span_units = span / align;
    let max_stride_units = max_stride / align;
    let num_steps = span_units.div_ceil(max_stride_units);
    let num_windows = num_steps + 1;

    // Distribute `span_units` evenly across `num_steps` aligned steps (each step <= max_stride_units).
    let base_step = span_units / num_steps;
    let extra_steps = span_units % num_steps;

    let mut windows = Vec::with_capacity(num_windows);
    let mut cursor_units = 0usize;
    for i in 0..num_windows {
        let start_frame = cursor_units * align;
        windows.push(TemporalWindow {
            index: i,
            start_frame,
            num_frames: len,
            start_row: start_frame * rows_per_frame,
            num_rows: len * rows_per_frame,
        });
        if i < num_steps {
            cursor_units += base_step + usize::from(i < extra_steps);
        }
    }
    debug_assert_eq!(windows.last().map(TemporalWindow::end_frame), Some(latent_frames));
    Ok(windows)
}

/// Compute per-window normalized linear ramp weights (`Vec<Vec<f32>>`, one weight per frame in
/// each window) summing to exactly `1.0` at every frame `0..latent_frames` (`regenerate.py::blend`).
pub fn temporal_blend_weights(
    windows: &[TemporalWindow],
    latent_frames: usize,
) -> Result<Vec<Vec<f32>>> {
    let spans: Vec<(usize, usize)> = windows
        .iter()
        .map(|w| (w.start_frame, w.num_frames))
        .collect();
    Ok(strassen_media::tiling::temporal_blend_weights(
        &spans,
        latent_frames,
    )?)
}

/// Blend per-window refined frame buffers into one contiguous `[latent_frames * frame_stride]`
/// output using normalized linear ramp weights (`regenerate.py::blend` + `denoise_refine`).
pub fn blend_temporal_windows(
    windows: &[TemporalWindow],
    window_outputs: &[&[f32]],
    latent_frames: usize,
    frame_stride: usize,
) -> Result<Vec<f32>> {
    let spans: Vec<(usize, usize)> = windows
        .iter()
        .map(|w| (w.start_frame, w.num_frames))
        .collect();
    Ok(strassen_media::tiling::blend_temporal_windows(
        &spans,
        window_outputs,
        latent_frames,
        frame_stride,
    )?)
}

/// Complete execution plan for Open-H3-Regenerate-2K (`LatentResizer3D` + overlapping FL2VA refine).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Regenerate2kPlan {
    pub trunk: MinimaxH3Variant,
    pub upscaler_ref: String,
    pub regenerate_lora_ref: String,
    pub lora_rank: usize,
    pub adaln_curve_rank: usize,
    pub shift: f64,
    pub start_sigma: f64,
    /// Video refine sigmas including terminal `0.0` (`len = num_steps + 1`).
    pub sigmas: Vec<f32>,
    /// Video refine timesteps `t = 1 - sigma` (`len = num_steps`, 2 or 3 steps).
    pub video_timesteps: Vec<f32>,
    /// Clean conditioning audio timestep (`1.0` at every step).
    pub audio_timesteps: Vec<f32>,
    pub resolution: RegenerateResolution,
    pub computed_hw: (u32, u32),
    pub kept_hw: (u32, u32),
    pub upscale_passes_latent_hw: Vec<(usize, usize)>,
    pub window_rows_limit: usize,
    pub overlap_frames: usize,
    pub align_frames: usize,
    pub windows: Vec<TemporalWindow>,
    pub dense_steps: usize,
    pub sol_tau: f32,
    pub adaln_layout: AdalnTableLayout,
}

impl Regenerate2kPlan {
    /// Build a complete Regenerate-2K plan for `latent_frames`, `draft_hw`, target `resolution`,
    /// `start_sigma` (e.g. `0.7`, `0.8`, or `0.909375`), and sparse-attention `preset`.
    pub fn build(
        latent_frames: usize,
        draft_hw: (u32, u32),
        resolution: RegenerateResolution,
        start_sigma: f64,
        preset: RegeneratePreset,
    ) -> Result<Self> {
        let (computed_hw, kept_hw) = target_canvas(resolution, draft_hw)?;
        let passes = upscale_passes(resolution, draft_hw)?;
        let r = H3_VAE_SPATIAL_COMPRESSION as usize;
        let target_lat_h = (computed_hw.0 as usize) / r;
        let target_lat_w = (computed_hw.1 as usize) / r;

        let active_sigmas = regenerate_sigmas(start_sigma)?;
        let mut sigmas: Vec<f32> = active_sigmas.iter().map(|&s| s as f32).collect();
        let video_timesteps: Vec<f32> = sigmas.iter().map(|&s| 1.0_f32 - s).collect();
        sigmas.push(0.0_f32);
        let audio_timesteps = vec![1.0_f32; video_timesteps.len()];

        let windows = plan_temporal_windows(
            latent_frames,
            target_lat_h,
            target_lat_w,
            H3_REGENERATE_WINDOW_ROWS,
            H3_REGENERATE_OVERLAP,
            H3_REGENERATE_ALIGN,
        )?;
        let (dense_opt, sol_tau) = preset.dense_and_tau();
        let dense_steps = dense_opt.unwrap_or(video_timesteps.len());
        let adaln_layout =
            AdalnTableLayout::from_schedule(&video_timesteps, &audio_timesteps, true, true)?;

        Ok(Self {
            trunk: MinimaxH3Variant::Fl2va,
            upscaler_ref: H3_LATENT_UPSCALER_DEFAULT_REF.to_owned(),
            regenerate_lora_ref: H3_REGENERATE_2K_DEFAULT_REF.to_owned(),
            lora_rank: H3_REGENERATE_LORA_RANK,
            adaln_curve_rank: H3_REGENERATE_CURVE_RANK,
            shift: H3_REGENERATE_SHIFT,
            start_sigma,
            sigmas,
            video_timesteps,
            audio_timesteps,
            resolution,
            computed_hw,
            kept_hw,
            upscale_passes_latent_hw: passes,
            window_rows_limit: H3_REGENERATE_WINDOW_ROWS,
            overlap_frames: H3_REGENERATE_OVERLAP,
            align_frames: H3_REGENERATE_ALIGN,
            windows,
            dense_steps,
            sol_tau,
            adaln_layout,
        })
    }

    #[inline]
    pub fn num_steps(&self) -> usize {
        self.video_timesteps.len()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use strassen::engine::Engine;
    use strassen::kernels::{QuantLane, SmArch};

    use super::*;

    #[test]
    fn canonical_latent_resizer_3d_manifest_matches_exact_345m_checkpoint() {
        let cfg = LatentResizer3DConfig::canonical();
        assert_eq!(cfg.total_res_blocks(), 24);
        assert_eq!(cfg.total_temporal_blocks(), 12);

        let manifest = LatentResizer3D::manifest(&cfg).unwrap();
        let param_count = cfg.exact_param_count();
        assert_eq!(
            param_count, H3_LATENT_UPSCALER_PARAM_COUNT,
            "canonical LatentResizer3D param count must match config.json exactly (345,280,216)"
        );

        // Verify exact safetensors keys for ResBlockEmb3D and TemporalConv layout.
        let keys: Vec<&str> = manifest.weights.iter().map(|w| w.key.as_str()).collect();
        assert!(keys.contains(&"conv_in.weight"));
        assert!(keys.contains(&"embed.0.weight"));
        assert!(keys.contains(&"embed.2.bias"));
        // Index 0 = ResBlockEmb3D, index 1 = TemporalConv, index 2 = ResBlockEmb3D, index 3 = ResBlockEmb3D, index 4 = TemporalConv
        assert!(keys.contains(&"in_blocks.0.in_layers.0.weight"));
        assert!(keys.contains(&"in_blocks.0.emb_layers.1.weight"));
        assert!(keys.contains(&"in_blocks.1.dwconv.weight"));
        assert!(keys.contains(&"in_blocks.1.pwconv.weight"));
        assert!(keys.contains(&"in_blocks.2.in_layers.2.weight"));
        assert!(keys.contains(&"in_blocks.3.out_layers.2.weight"));
        assert!(keys.contains(&"in_blocks.4.dwconv.weight"));
        assert!(keys.contains(&"out_blocks.17.out_layers.2.bias"));
        assert!(keys.contains(&"norm_out.weight"));
        assert!(keys.contains(&"conv_out.bias"));
        // Verify dwconv weight shape is exact 5D [512, 1, 5, 1, 1]
        let dw = manifest
            .weights
            .iter()
            .find(|w| w.key == "in_blocks.1.dwconv.weight")
            .unwrap();
        assert_eq!(dw.shape.as_slice(), &[512, 1, 5, 1, 1]);
    }

    #[test]
    fn tiny_latent_resizer_3d_forward_pass_preserves_temporal_and_upscales_spatial() {
        let cfg = LatentResizer3DConfig {
            in_channels: 4,
            channels: 8,
            in_blocks: 2,
            out_blocks: 2,
            embed_dim: 4,
            norm_num_groups: 4,
            norm_eps: 1e-5,
            temporal_every: 2,
            temporal_kernel: 3,
        };
        assert_eq!(cfg.total_res_blocks(), 4);
        assert_eq!(cfg.total_temporal_blocks(), 2);

        let engine = Engine::cpu(SmArch::Sm89);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 42);
        let resizer = LatentResizer3D::load(&cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(engine, 4 << 20).unwrap();

        // Input [B=1, C=4, T=5, H=4, W=6] -> spatial 2x upscale to [1, 4, 5, 8, 12] (T preserved!)
        let x_vals: Vec<f32> = (0..(4 * 5 * 4 * 6))
            .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let x = ctx.from_host_f32(&x_vals, [1, 4, 5, 4, 6]).unwrap();

        let y = resizer
            .forward(&ctx, &x, Some(2.0), Some((5, 8, 12)))
            .unwrap();
        assert_eq!(y.shape(), &[1, 4, 5, 8, 12]);
        let y_vals = ctx.to_host_f32(&y).unwrap();
        assert_eq!(y_vals.len(), 4 * 5 * 8 * 12);
        assert!(
            y_vals.iter().all(|v| v.is_finite()),
            "LatentResizer3D output must be finite everywhere"
        );
        // Changing scale changes the scale embedding and thus output values.
        let y_alt = resizer
            .forward(&ctx, &x, Some(1.5), Some((5, 8, 12)))
            .unwrap();
        assert_ne!(y_vals, ctx.to_host_f32(&y_alt).unwrap());

        // Trilinear constant-field preservation check!
        let const_in = vec![3.25_f32; 2 * 3 * 4 * 4];
        let const_out =
            interpolate_trilinear_f32(&const_in, 1, 2, (3, 4, 4), (3, 8, 10)).unwrap();
        assert!(const_out.iter().all(|&v| (v - 3.25).abs() < 1e-6));

        // Unsupported dtype (`Fp16`) must be rejected loudly rather than silently promoted!
        let x_fp16 = ctx.alloc([1, 4, 5, 4, 6], DType::Fp16).unwrap();
        assert!(
            resizer
                .forward(&ctx, &x_fp16, Some(2.0), Some((5, 8, 12)))
                .is_err(),
            "LatentResizer3D::forward must reject unsupported Fp16 dtype loudly"
        );

        // `interpolate_trilinear_f32` must reject zero dimensions and mismatched lengths loudly.
        assert!(interpolate_trilinear_f32(&const_in, 1, 2, (0, 4, 4), (3, 8, 10)).is_err());
        assert!(interpolate_trilinear_f32(&const_in, 1, 2, (3, 4, 4), (3, 0, 10)).is_err());
        assert!(interpolate_trilinear_f32(&const_in[..10], 1, 2, (3, 4, 4), (3, 8, 10)).is_err());
    }

    #[test]
    fn regenerate_2k_plan_align5_windows_and_temporal_blend_continuity() {
        // 1. 5 s @ 1440p (37 latents, 90x160 -> 3600 rows/frame -> 133,200 rows == WINDOW_ROWS -> 1 window!)
        let plan_5s = Regenerate2kPlan::build(
            37,
            (768, 1344),
            RegenerateResolution::R1440p,
            H3_REGENERATE_RELEASE_SIGMAS[0],
            RegeneratePreset::Standard,
        )
        .unwrap();
        assert_eq!(plan_5s.num_steps(), 3);
        assert_eq!(plan_5s.sigmas.len(), 4);
        assert_eq!(plan_5s.sigmas[3], 0.0);
        assert_eq!(plan_5s.windows.len(), 1);
        assert_eq!(plan_5s.windows[0].start_frame, 0);
        assert_eq!(plan_5s.windows[0].num_frames, 37);
        assert_eq!(plan_5s.upscale_passes_latent_hw, vec![(90, 160)]);
        assert_eq!(plan_5s.lora_rank, 576);
        assert_eq!(plan_5s.adaln_curve_rank, 64);

        // 2. 0.7 start strength gives 2 shifted steps (`shift = 6.0`).
        let plan_gentle = Regenerate2kPlan::build(
            107,
            (768, 1344),
            RegenerateResolution::R1440p,
            0.7,
            RegeneratePreset::Standard,
        )
        .unwrap();
        assert_eq!(plan_gentle.num_steps(), 2);
        assert_eq!(plan_gentle.windows.len(), 4);

        // 3. 15 s @ 1440p (107 = 5*21 + 2 latents) & 2160p (2-pass upscale: 1440p -> 2160p!)
        let plan_4k = Regenerate2kPlan::build(
            107,
            (768, 1344),
            RegenerateResolution::R2160p,
            0.8,
            RegeneratePreset::Draft,
        )
        .unwrap();
        assert_eq!(plan_4k.upscale_passes_latent_hw, vec![(90, 160), (136, 240)]);
        assert_eq!(plan_4k.dense_steps, 0);
        assert_eq!(plan_4k.sol_tau, 1.75);

        // Verify all windows across both 1440p and 2160p satisfy align-5, equal-length,
        // `5k + 2` phase, `<= WINDOW_ROWS`, and `>= OVERLAP` invariants!
        for plan in [&plan_gentle, &plan_4k] {
            let len0 = plan.windows[0].num_frames;
            assert_eq!(len0 % H3_REGENERATE_ALIGN, 2, "window length must be 5k+2");
            assert_eq!(plan.windows[0].start_frame, 0);
            assert_eq!(plan.windows.last().unwrap().end_frame(), 107);
            for w in &plan.windows {
                assert_eq!(w.num_frames, len0, "all refine windows must have equal length");
                assert_eq!(
                    w.start_frame % H3_REGENERATE_ALIGN,
                    0,
                    "every window must start on an align-5 chunk boundary"
                );
                assert!(w.num_rows <= H3_REGENERATE_WINDOW_ROWS);
            }
            for pair in plan.windows.windows(2) {
                let overlap = pair[0].end_frame() - pair[1].start_frame;
                assert!(
                    overlap >= H3_REGENERATE_OVERLAP,
                    "overlap {overlap} < required {H3_REGENERATE_OVERLAP}"
                );
            }
        }

        // 4. `blend_temporal_windows`: constant field exactness + linear ramp continuity!
        let windows = &plan_gentle.windows;
        let total_frames = 107usize;
        let stride = 6usize;

        // Constant field: must reproduce 4.5 identically on every frame.
        let const_bufs: Vec<Vec<f32>> = windows
            .iter()
            .map(|w| vec![4.5_f32; w.num_frames * stride])
            .collect();
        let const_refs: Vec<&[f32]> = const_bufs.iter().map(Vec::as_slice).collect();
        let blended_const =
            blend_temporal_windows(windows, &const_refs, total_frames, stride).unwrap();
        for (i, &v) in blended_const.iter().enumerate() {
            assert!(
                (v - 4.5).abs() < 1e-6,
                "constant field drift at idx {i}: got {v}"
            );
        }

        // Global linear function f(t, c) = 0.25 * t + c: every window observes exact f(t, c),
        // so normalized ramp blend must reproduce f(t, c) to < 1e-5!
        let linear_bufs: Vec<Vec<f32>> = windows
            .iter()
            .map(|w| {
                let mut v = Vec::with_capacity(w.num_frames * stride);
                for k in 0..w.num_frames {
                    let t = (w.start_frame + k) as f32;
                    for c in 0..stride {
                        v.push(0.25 * t + (c as f32));
                    }
                }
                v
            })
            .collect();
        let linear_refs: Vec<&[f32]> = linear_bufs.iter().map(Vec::as_slice).collect();
        let blended_lin =
            blend_temporal_windows(windows, &linear_refs, total_frames, stride).unwrap();
        for t in 0..total_frames {
            for c in 0..stride {
                let expected = 0.25 * (t as f32) + (c as f32);
                let got = blended_lin[t * stride + c];
                assert!(
                    (got - expected).abs() < 1e-5,
                    "linear field mismatch at t={t} c={c}: got {got} != {expected}"
                );
            }
        }

        // Step-value windows (window i outputs constant `i as f32`): verify smooth monotonic
        // ramp across each overlap boundary!
        let step_bufs: Vec<Vec<f32>> = windows
            .iter()
            .map(|w| vec![w.index as f32; w.num_frames])
            .collect();
        let step_refs: Vec<&[f32]> = step_bufs.iter().map(Vec::as_slice).collect();
        let blended_ramp = blend_temporal_windows(windows, &step_refs, total_frames, 1).unwrap();
        for t in 1..total_frames {
            assert!(
                blended_ramp[t] + 1e-6 >= blended_ramp[t - 1],
                "temporal ramp must be monotonically non-decreasing at t={t}: {} < {}",
                blended_ramp[t],
                blended_ramp[t - 1]
            );
        }
        assert!((blended_ramp[0] - 0.0).abs() < 1e-6);
        assert!((blended_ramp[total_frames - 1] - (windows.len() - 1) as f32).abs() < 1e-6);

        // 5. Zero draft dimensions must be refused loudly in `target_canvas` & `upscale_passes`.
        assert!(target_canvas(RegenerateResolution::R1440p, (0, 1344)).is_err());
        assert!(target_canvas(RegenerateResolution::R1440p, (768, 0)).is_err());
        assert!(upscale_passes(RegenerateResolution::R2160p, (0, 1344)).is_err());
        assert!(upscale_passes(RegenerateResolution::R2160p, (768, 0)).is_err());

        // 6. `Regenerate2kPlan` serde JSON round-trip must rebuild `adaln_layout` lookup maps!
        let json = serde_json::to_string(&plan_5s).unwrap();
        let restored: Regenerate2kPlan = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, plan_5s);
        restored
            .adaln_layout
            .require_schedule(&restored.video_timesteps, &restored.audio_timesteps)
            .unwrap();
        let row0 = restored
            .adaln_layout
            .lookup_block_row(restored.video_timesteps[0], 0)
            .unwrap();
        assert_eq!(
            row0,
            plan_5s
                .adaln_layout
                .lookup_block_row(plan_5s.video_timesteps[0], 0)
                .unwrap()
        );
    }

    #[test]
    fn latent_resizer_3d_rejects_ood_scale_above_4x_and_upscale_passes_splits_small_drafts() {
        let cfg = LatentResizer3DConfig {
            in_channels: 4,
            channels: 8,
            in_blocks: 1,
            out_blocks: 1,
            embed_dim: 4,
            norm_num_groups: 4,
            norm_eps: 1e-5,
            temporal_every: 2,
            temporal_kernel: 3,
        };
        let engine = Engine::cpu(SmArch::Sm120);
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 17);
        let resizer = LatentResizer3D::load(&cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(engine, 8 << 20).unwrap();

        let x_vals: Vec<f32> = (0..(4 * 2 * 2 * 3))
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();
        let x = ctx.from_host_f32(&x_vals, [1, 4, 2, 2, 3]).unwrap();

        // 4.0x (and tiny FP jitter like 4.000001 within 1e-4 tolerance, clamped to 4.0) must succeed.
        let ok_4x = resizer.forward(&ctx, &x, Some(4.0), Some((2, 8, 12))).unwrap();
        assert_eq!(ok_4x.shape(), &[1, 4, 2, 8, 12]);
        let ok_4x_eps = resizer
            .forward(&ctx, &x, Some(4.000_001), Some((2, 8, 12)))
            .unwrap();
        assert_eq!(
            ctx.to_host_f32(&ok_4x).unwrap(),
            ctx.to_host_f32(&ok_4x_eps).unwrap(),
            "scale within 1e-4 FP tolerance of 4.0 must clamp cleanly to 4.0"
        );

        // Above 4.0 + 1e-4 (e.g. 4.05, 5.0, or spatial target ratio > 4.0) is OOD and must fail loudly.
        assert!(
            resizer.forward(&ctx, &x, Some(4.05), Some((2, 8, 12))).is_err(),
            "scale = 4.05 > 4.0 + 1e-4 must be rejected loudly"
        );
        assert!(
            resizer.forward(&ctx, &x, Some(5.0), Some((2, 8, 12))).is_err(),
            "scale = 5.0 > 4.0 must be rejected loudly"
        );
        assert!(
            resizer.forward(&ctx, &x, Some(2.0), Some((2, 10, 15))).is_err(),
            "spatial target ratio 5.0x > 4.0x must be rejected loudly"
        );

        // Canonical 768p draft -> 1440p (1 pass) and 2160p (2 passes) remain unchanged.
        assert_eq!(
            upscale_passes(RegenerateResolution::R1440p, (768, 1344)).unwrap(),
            vec![(90, 160)]
        );
        assert_eq!(
            upscale_passes(RegenerateResolution::R2160p, (768, 1344)).unwrap(),
            vec![(90, 160), (136, 240)]
        );

        // Small precomputed drafts (both even `18x30` from `(288, 480)` and odd `17x29` from
        // `(272, 464)`) targeting `1440p`/`2160p` (> 4.0x single hop) must automatically split so
        // every intermediate and final pass is strictly increasing, even-aligned, and `<= 4.0x`.
        for draft_hw in [(288u32, 480u32), (272u32, 464u32)] {
            for res in [RegenerateResolution::R1440p, RegenerateResolution::R2160p] {
                let passes = upscale_passes(res, draft_hw).unwrap();
                assert!(
                    passes.len() >= 2,
                    "small draft {draft_hw:?} -> {res:?} must split into >= 2 passes, got {passes:?}"
                );
                let (mut cur_h, mut cur_w) = ((draft_hw.0 as usize) / 16, (draft_hw.1 as usize) / 16);
                for &(dst_h, dst_w) in &passes {
                    assert_eq!(dst_h % 2, 0, "latent height {dst_h} must stay patch-aligned (even)");
                    assert_eq!(dst_w % 2, 0, "latent width {dst_w} must stay patch-aligned (even)");
                    assert!(
                        dst_h > cur_h && dst_w > cur_w,
                        "hop ({cur_h},{cur_w}) -> ({dst_h},{dst_w}) must strictly increase"
                    );
                    assert!(
                        dst_h <= cur_h * 4 && dst_w <= cur_w * 4,
                        "hop ({cur_h},{cur_w}) -> ({dst_h},{dst_w}) exceeded trained 4.0x ceiling"
                    );
                    cur_h = dst_h;
                    cur_w = dst_w;
                }
                let (want_h, want_w) = target_canvas(res, draft_hw).unwrap().0;
                assert_eq!((cur_h, cur_w), ((want_h as usize) / 16, (want_w as usize) / 16));
            }
        }
    }

    #[test]
    fn latent_resizer_3d_exact_fp64_reference_parity_asymmetric_hw() {
        use std::collections::{BTreeMap, HashMap};

        // Pure FP64 reference primitives for `[1, C, T, H, W]` with asymmetric `H != W` to guard
        // against any `(H, W)` / `(C, T, H, W)` transpose or AdaGN / temporal conv indexing bug.
        fn ref_silu(x: f64) -> f64 {
            x / (1.0 + (-x).exp())
        }
        fn ref_group_norm(
            x: &[f64],
            c: usize,
            t: usize,
            h: usize,
            w: usize,
            groups: usize,
            weight: &[f64],
            bias: &[f64],
            eps: f64,
        ) -> Vec<f64> {
            let cpg = c / groups;
            let spatial = t * h * w;
            let mut out = vec![0.0_f64; c * spatial];
            for g in 0..groups {
                let c0 = g * cpg;
                let count = (cpg * spatial) as f64;
                let mut sum = 0.0_f64;
                for ci in c0..(c0 + cpg) {
                    for idx in 0..spatial {
                        sum += x[ci * spatial + idx];
                    }
                }
                let mean = sum / count;
                let mut var = 0.0_f64;
                for ci in c0..(c0 + cpg) {
                    for idx in 0..spatial {
                        let d = x[ci * spatial + idx] - mean;
                        var += d * d;
                    }
                }
                let inv_std = 1.0 / (var / count + eps).sqrt();
                for ci in c0..(c0 + cpg) {
                    for idx in 0..spatial {
                        let norm = (x[ci * spatial + idx] - mean) * inv_std;
                        out[ci * spatial + idx] = norm * weight[ci] + bias[ci];
                    }
                }
            }
            out
        }
        fn ref_conv3d(
            x: &[f64],
            cin: usize,
            cout: usize,
            t: usize,
            h: usize,
            w: usize,
            kt: usize,
            kh: usize,
            kw: usize,
            pt: isize,
            ph: isize,
            pw: isize,
            weight: &[f64],
            bias: &[f64],
        ) -> Vec<f64> {
            let mut out = vec![0.0_f64; cout * t * h * w];
            for co in 0..cout {
                for ot in 0..t {
                    for oh in 0..h {
                        for ow in 0..w {
                            let mut acc = bias[co];
                            for ci in 0..cin {
                                for dt in 0..kt {
                                    let it = (ot as isize) + (dt as isize) - pt;
                                    if it < 0 || it >= t as isize {
                                        continue;
                                    }
                                    for dh in 0..kh {
                                        let ih = (oh as isize) + (dh as isize) - ph;
                                        if ih < 0 || ih >= h as isize {
                                            continue;
                                        }
                                        for dw in 0..kw {
                                            let iw = (ow as isize) + (dw as isize) - pw;
                                            if iw < 0 || iw >= w as isize {
                                                continue;
                                            }
                                            let xi = (((ci * t + it as usize) * h + ih as usize)
                                                * w)
                                                + iw as usize;
                                            let wi = ((((co * cin + ci) * kt + dt) * kh + dh)
                                                * kw)
                                                + dw;
                                            acc += x[xi] * weight[wi];
                                        }
                                    }
                                }
                            }
                            out[(((co * t + ot) * h + oh) * w) + ow] = acc;
                        }
                    }
                }
            }
            out
        }
        fn ref_dw_temporal_conv1d(
            x: &[f64],
            c: usize,
            t: usize,
            h: usize,
            w: usize,
            kt: usize,
            weight: &[f64],
            bias: &[f64],
        ) -> Vec<f64> {
            let pad = (kt / 2) as isize;
            let mut out = vec![0.0_f64; c * t * h * w];
            for ci in 0..c {
                for ot in 0..t {
                    for oh in 0..h {
                        for ow in 0..w {
                            let mut acc = bias[ci];
                            for dt in 0..kt {
                                let it = (ot as isize) + (dt as isize) - pad;
                                if it < 0 || it >= t as isize {
                                    continue;
                                }
                                let xi = (((ci * t + it as usize) * h + oh) * w) + ow;
                                acc += x[xi] * weight[ci * kt + dt];
                            }
                            out[(((ci * t + ot) * h + oh) * w) + ow] = acc;
                        }
                    }
                }
            }
            out
        }
        fn ref_linear(x: &[f64], in_f: usize, out_f: usize, w: &[f64], b: &[f64]) -> Vec<f64> {
            (0..out_f)
                .map(|o| {
                    let mut acc = b[o];
                    for i in 0..in_f {
                        acc += x[i] * w[o * in_f + i];
                    }
                    acc
                })
                .collect()
        }

        let cfg = LatentResizer3DConfig {
            in_channels: 2,
            channels: 4,
            in_blocks: 1,
            out_blocks: 1,
            embed_dim: 4,
            norm_num_groups: 2,
            norm_eps: 1e-5,
            temporal_every: 1,
            temporal_kernel: 3,
        };
        let manifest = LatentResizer3D::manifest(&cfg).unwrap();
        let mut tensors: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut raw_f64: HashMap<String, Vec<f64>> = HashMap::new();
        let mut state: u64 = 0x5EED_CAFE_1234_5678;
        for wspec in &manifest.weights {
            let n: usize = wspec.shape.iter().product();
            let mut vals_f32 = Vec::with_capacity(n);
            let mut vals_f64 = Vec::with_capacity(n);
            for _ in 0..n {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f64) / ((1u64 << 31) as f64) - 0.5;
                // Truncate low 16 mantissa bits so every weight is representable identically in F32 & BF16.
                let v = f32::from_bits(((u * 0.25) as f32).to_bits() & 0xFFFF_0000);
                vals_f32.push(v);
                vals_f64.push(f64::from(v));
            }
            raw_f64.insert(wspec.key.clone(), vals_f64);
            let bytes: Vec<u8> = match wspec.dtype {
                DType::F32 => vals_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
                DType::Bf16 => vals_f32
                    .iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
                other => panic!("unexpected weight dtype {other} for {}", wspec.key),
            };
            tensors.insert(wspec.key.clone(), bytes);
        }

        let engine = Engine::cpu(SmArch::Sm120);
        let loader = WeightLoader::from_host_bytes_map_on_engine(Arc::clone(&engine), tensors, 0);
        let resizer = LatentResizer3D::load(&cfg, &loader).unwrap();
        let ctx = StepCtx::with_engine(engine, 8 << 20).unwrap();

        let (t_in, h_in, w_in) = (3usize, 2usize, 3usize);
        let (t_out, h_out, w_out) = (3usize, 4usize, 6usize);
        let scale = 2.0_f32;
        let x_f32: Vec<f32> = (0..(cfg.in_channels * t_in * h_in * w_in))
            .map(|i| (((i * 11 + 5) % 29) as f32 - 14.0) * 0.09)
            .collect();
        let x = ctx.from_host_f32(&x_f32, [1, cfg.in_channels, t_in, h_in, w_in]).unwrap();
        let y = resizer
            .forward(&ctx, &x, Some(scale), Some((t_out, h_out, w_out)))
            .unwrap();
        let got = ctx.to_host_f32(&y).unwrap();

        // Run independent FP64 reference forward.
        let emb_in = [f64::from(scale) - 1.0];
        let emb = ref_linear(&emb_in, 1, cfg.embed_dim, &raw_f64["embed.0.weight"], &raw_f64["embed.0.bias"]);
        let emb: Vec<f64> = emb.into_iter().map(ref_silu).collect();
        let emb = ref_linear(&emb, cfg.embed_dim, cfg.embed_dim, &raw_f64["embed.2.weight"], &raw_f64["embed.2.bias"]);

        let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();
        let run_stage = |prefix: &str, h_in_arr: Vec<f64>, t: usize, h: usize, w: usize| -> Vec<f64> {
            let c = cfg.channels;
            // Block 0: ResBlockEmb3D
            let r0 = format!("{prefix}.0");
            let mut h1 = ref_group_norm(&h_in_arr, c, t, h, w, cfg.norm_num_groups, &raw_f64[&format!("{r0}.in_layers.0.weight")], &raw_f64[&format!("{r0}.in_layers.0.bias")], f64::from(cfg.norm_eps));
            for v in &mut h1 {
                *v = ref_silu(*v);
            }
            let h1 = ref_conv3d(&h1, c, c, t, h, w, 3, 3, 3, 1, 1, 1, &raw_f64[&format!("{r0}.in_layers.2.weight")], &raw_f64[&format!("{r0}.in_layers.2.bias")]);
            let emb_silu: Vec<f64> = emb.iter().copied().map(ref_silu).collect();
            let ss = ref_linear(&emb_silu, cfg.embed_dim, 2 * c, &raw_f64[&format!("{r0}.emb_layers.1.weight")], &raw_f64[&format!("{r0}.emb_layers.1.bias")]);
            let mut h2 = ref_group_norm(&h1, c, t, h, w, cfg.norm_num_groups, &raw_f64[&format!("{r0}.out_norm.weight")], &raw_f64[&format!("{r0}.out_norm.bias")], f64::from(cfg.norm_eps));
            let spatial = t * h * w;
            for ci in 0..c {
                for idx in 0..spatial {
                    h2[ci * spatial + idx] = ref_silu(h2[ci * spatial + idx] * (1.0 + ss[ci]) + ss[c + ci]);
                }
            }
            let h2 = ref_conv3d(&h2, c, c, t, h, w, 3, 3, 3, 1, 1, 1, &raw_f64[&format!("{r0}.out_layers.2.weight")], &raw_f64[&format!("{r0}.out_layers.2.bias")]);
            let after_res: Vec<f64> = h_in_arr.iter().zip(h2.iter()).map(|(a, b)| a + b).collect();

            // Block 1: TemporalConv
            let tc = format!("{prefix}.1");
            let mut ht = ref_group_norm(&after_res, c, t, h, w, cfg.norm_num_groups, &raw_f64[&format!("{tc}.norm.weight")], &raw_f64[&format!("{tc}.norm.bias")], f64::from(cfg.norm_eps));
            for v in &mut ht {
                *v = ref_silu(*v);
            }
            let ht = ref_dw_temporal_conv1d(&ht, c, t, h, w, cfg.temporal_kernel, &raw_f64[&format!("{tc}.dwconv.weight")], &raw_f64[&format!("{tc}.dwconv.bias")]);
            let ht = ref_conv3d(&ht, c, c, t, h, w, 1, 1, 1, 0, 0, 0, &raw_f64[&format!("{tc}.pwconv.weight")], &raw_f64[&format!("{tc}.pwconv.bias")]);
            after_res.iter().zip(ht.iter()).map(|(a, b)| a + b).collect()
        };

        let h0 = ref_conv3d(&x_f64, cfg.in_channels, cfg.channels, t_in, h_in, w_in, 3, 3, 3, 1, 1, 1, &raw_f64["conv_in.weight"], &raw_f64["conv_in.bias"]);
        let h_in_done = run_stage("in_blocks", h0, t_in, h_in, w_in);
        let h_in_f32: Vec<f32> = h_in_done.iter().map(|&v| v as f32).collect();
        let h_up_f32 = interpolate_trilinear_f32(&h_in_f32, 1, cfg.channels, (t_in, h_in, w_in), (t_out, h_out, w_out)).unwrap();
        let h_up_f64: Vec<f64> = h_up_f32.iter().map(|&v| f64::from(v)).collect();
        let h_out_done = run_stage("out_blocks", h_up_f64, t_out, h_out, w_out);
        let mut h_norm = ref_group_norm(&h_out_done, cfg.channels, t_out, h_out, w_out, cfg.norm_num_groups, &raw_f64["norm_out.weight"], &raw_f64["norm_out.bias"], f64::from(cfg.norm_eps));
        for v in &mut h_norm {
            *v = ref_silu(*v);
        }
        let expected = ref_conv3d(&h_norm, cfg.channels, cfg.in_channels, t_out, h_out, w_out, 3, 3, 3, 1, 1, 1, &raw_f64["conv_out.weight"], &raw_f64["conv_out.bias"]);

        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(&g, &e)| (f64::from(g) - e).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-4,
            "LatentResizer3D asymmetric H!=W output diverged from FP64 reference (max_err={max_err})"
        );
    }
}
