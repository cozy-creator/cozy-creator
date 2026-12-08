//! Shared zero-Python Conv2d `AutoencoderKL` (SDXL `z=4`) & `AutoencoderKLFlux2` (`z=32`)
//! VAE decoder built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).
//!
//! Single source of truth: [`VaeDecoder::load`] drives both live execution (CPU & CUDA with
//! cuDNN 9 NHWC Tensor Core Conv2d acceleration) and [`VaeDecoderModel::expected_tensors`].

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

use strassen::ctx::StepCtx;
use strassen::nn::{self, AttnSpec, Attention, Conv2d, Conv2dConfig, GroupNorm, Linear};
use strassen::v1::tensor::{Layout, Tensor};
use strassen::v1::weights::{PinnedModule, WeightLoader, WeightManifest, WeightTensor};

use crate::{Result, SdxlError};

/// Supported `AutoencoderKL` VAE variants sharing the Conv2d decoder implementation.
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
            other => Err(SdxlError::Config(format!(
                "unknown --vae-variant {other:?}; expected sdxl|flux2"
            ))),
        }
    }
}

/// Exact structural hyperparameters of an `AutoencoderKL` / `AutoencoderKLFlux2` decoder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaeConfig {
    pub variant: VaeVariant,
    pub latent_channels: u64,
    pub out_channels: u64,
    pub block_out_channels: Vec<u64>,
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    pub has_post_quant_conv: bool,
    pub has_batch_norm: bool,
    pub batch_norm_eps: f32,
    pub patch_size: usize,
}

impl VaeConfig {
    pub fn sdxl() -> Self {
        Self {
            variant: VaeVariant::Sdxl,
            latent_channels: 4,
            out_channels: 3,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 0.13025,
            shift_factor: 0.0,
            has_post_quant_conv: true,
            has_batch_norm: false,
            batch_norm_eps: 1e-4,
            patch_size: 1,
        }
    }

    pub fn flux2() -> Self {
        Self {
            variant: VaeVariant::Flux2,
            latent_channels: 32,
            out_channels: 3,
            block_out_channels: vec![128, 256, 512, 512],
            layers_per_block: 2,
            norm_num_groups: 32,
            norm_eps: 1e-6,
            scaling_factor: 1.0,
            shift_factor: 0.0,
            has_post_quant_conv: true,
            has_batch_norm: true,
            batch_norm_eps: 1e-4,
            patch_size: 2,
        }
    }

    #[inline]
    pub fn spatial_scale_factor(&self) -> u32 {
        1u32 << self.block_out_channels.len().saturating_sub(1)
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
        let has_bn = component
            .tensors
            .iter()
            .any(|t| t.key == "bn.running_mean" || t.key == "bn.running_var");
        let has_post_quant = component
            .tensors
            .iter()
            .any(|t| t.key == "post_quant_conv.weight");
        let conv_in_z = component
            .tensors
            .iter()
            .find(|t| t.key == "decoder.conv_in.weight" && t.shape.len() == 4)
            .map(|t| t.shape[1]);

        let is_flux2 =
            component.class.name == "AutoencoderKLFlux2" || has_bn || conv_in_z == Some(32);
        let mut cfg = if is_flux2 { Self::flux2() } else { Self::sdxl() };
        cfg.has_batch_norm = has_bn;
        cfg.has_post_quant_conv = has_post_quant;
        if let Some(z) = conv_in_z {
            cfg.latent_channels = z;
        }
        if let Some(z) = json.get("latent_channels").and_then(serde_json::Value::as_u64) {
            cfg.latent_channels = z;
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
            }
        }
        if let Some(v) = json.get("layers_per_block").and_then(serde_json::Value::as_u64) {
            cfg.layers_per_block = v as usize;
        }
        if let Some(v) = json.get("norm_num_groups").and_then(serde_json::Value::as_u64) {
            cfg.norm_num_groups = v as usize;
        }
        if let Some(v) = json.get("scaling_factor").and_then(serde_json::Value::as_f64) {
            cfg.scaling_factor = v;
        }
        if let Some(v) = json.get("shift_factor").and_then(serde_json::Value::as_f64) {
            cfg.shift_factor = v;
        }
        if let Some(v) = json.get("batch_norm_eps").and_then(serde_json::Value::as_f64) {
            cfg.batch_norm_eps = v as f32;
        }
        if cfg.block_out_channels.is_empty() || cfg.latent_channels == 0 {
            return Err(SdxlError::Config(
                "invalid AutoencoderKL dimensions in VAE component".into(),
            ));
        }
        Ok(cfg)
    }
}

/// One expected decoder tensor in a `cozytensors/1` `vae` component.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeExpectedTensor {
    pub key: String,
    pub shape: Vec<u64>,
    pub optional: bool,
}

// ============================================================================
// Strassen v1 declarative VAE decoder (AutoencoderKL + AutoencoderKLFlux2)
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
            conv1: w.conv2d("conv1", Conv2dConfig::new(in_c, out_c, (3, 3)).with_padding((1, 1)))?,
            norm2: w.group_norm("norm2", groups, out_c, eps)?,
            conv2: w.conv2d("conv2", Conv2dConfig::new(out_c, out_c, (3, 3)).with_padding((1, 1)))?,
            conv_shortcut,
        })
    }

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (n, h, w) = (x.dim(0)?, x.dim(2)?, x.dim(3)?);
        let out_c = self.conv2.config.out_channels;
        ctx.scoped_out([n, out_c, h, w], x.dtype(), |s, out| {
            let h1 = self.conv1.forward(s, &self.norm1.forward_silu(s, x)?)?;
            let mut h2 = self.conv2.forward(s, &self.norm2.forward_silu(s, &h1)?)?;
            if let Some(ref sc) = self.conv_shortcut {
                let skip = sc.forward(s, x)?;
                nn::add_in_place(s, &mut h2, &skip)?;
            } else {
                nn::add_in_place(s, &mut h2, x)?;
            }
            nn::copy_into(s, &h2, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }
}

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

    fn forward(&self, ctx: &StepCtx, x: &Tensor) -> strassen::Result<Tensor> {
        let (n, c, h, w) = (x.dim(0)?, x.dim(1)?, x.dim(2)?, x.dim(3)?);
        let seq = h * w;
        ctx.scoped_out([n, c, h, w], x.dtype(), |s, out| {
            let normed = self.group_norm.forward(s, x)?.with_layout(Layout::Nchw);
            let nhwc = normed.to_layout(s, Layout::Nhwc)?.view([n * seq, c])?;
            let q = self.to_q.forward(s, &nhwc)?.view([n, seq, 1, c])?;
            let k = self.to_k.forward(s, &nhwc)?.view([n, seq, 1, c])?;
            let v = self.to_v.forward(s, &nhwc)?.view([n, seq, 1, c])?;
            let ao = self.attn.forward(s, &q, &k, &v, AttnSpec::new())?.view([n * seq, c])?;
            let proj = self
                .to_out
                .forward(s, &ao)?
                .view([n, h, w, c])?
                .with_layout(Layout::Nhwc)
                .to_layout(s, Layout::Nchw)?;
            let mut sum = proj;
            nn::add_in_place(s, &mut sum, x)?;
            nn::copy_into(s, &sum, out)
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }
}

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
        let rev_ch: Vec<usize> = cfg.block_out_channels.iter().rev().map(|&c| c as usize).collect();
        let top_c = rev_ch[0];
        let bot_c = *rev_ch.last().expect("non-empty block_out_channels");
        let resnets_per_up = cfg.layers_per_block + 1;
        let (groups, eps) = (cfg.norm_num_groups, cfg.norm_eps);

        let (bn_tracked, bn_mean, bn_var) = if cfg.has_batch_norm {
            let packed = cfg.packed_latent_channels() as usize;
            let bn = w.pp("bn");
            (
                Some(bn.tensor_dtype("num_batches_tracked", [], strassen::v1::tensor::DType::I32)?),
                Some(bn.tensor_dtype("running_mean", [packed], strassen::v1::tensor::DType::F32)?),
                Some(bn.tensor_dtype("running_var", [packed], strassen::v1::tensor::DType::F32)?),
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
        let conv_in = dec.conv2d("conv_in", Conv2dConfig::new(z, top_c, (3, 3)).with_padding((1, 1)))?;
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

    /// Decode an unpacked `[1, z_ch, H/scale, W/scale]` NCHW tensor into `[1, 3, H, W]` NCHW.
    pub fn decode_nchw(
        &self,
        ctx: &StepCtx,
        z_nchw: &Tensor,
        apply_scaling_factor: bool,
    ) -> strassen::Result<Tensor> {
        let scale_f = self.config.spatial_scale_factor() as usize;
        let out_h = z_nchw.dim(2)? * scale_f;
        let out_w = z_nchw.dim(3)? * scale_f;
        let out_c = self.config.out_channels as usize;

        self.inner.with_pinned(ctx, |dec| {
            ctx.scoped_out([1, out_c, out_h, out_w], z_nchw.dtype(), |s, out| {
                let mut z = z_nchw.clone().with_layout(Layout::Nchw);
                if apply_scaling_factor && (self.config.scaling_factor - 1.0).abs() > 1e-9 {
                    let mut scaled = s.alloc_like(&z)?;
                    nn::copy_into(s, &z, &mut scaled)?;
                    nn::scale_in_place(s, &mut scaled, (1.0 / self.config.scaling_factor) as f32)?;
                    z = scaled.with_layout(Layout::Nchw);
                }
                if let Some(ref pqc) = dec.post_quant_conv {
                    z = pqc.forward(s, &z)?;
                }
                let mut h = dec.conv_in.forward(s, &z)?;
                h = dec.mid_res0.forward(s, &h)?;
                h = dec.mid_attn.forward(s, &h)?;
                h = dec.mid_res1.forward(s, &h)?;
                for stage in &dec.up_blocks {
                    for res in &stage.resnets {
                        h = res.forward(s, &h)?;
                    }
                    if let Some(ref up_conv) = stage.upsample {
                        let up = nn::upsample_nearest_2d(s, &h, 2)?;
                        h = up_conv.forward(s, &up)?;
                    }
                }
                let normed = dec.conv_norm_out.forward_silu(s, &h)?;
                let rgb = dec.conv_out.forward(s, &normed)?;
                nn::copy_into(s, &rgb, out)
            })
        })
        .map(|t| t.with_layout(Layout::Nchw))
    }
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
                if t.key.starts_with("bn.") { elems * 4 } else { elems * 2 }
            })
            .sum()
    }
}

#[cfg(feature = "cuda")]
pub mod gpu {
    //! Live GPU `AutoencoderKL` / `AutoencoderKLFlux2` Conv2d VAE decoder on `strassen::v1`.

    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use serde::{Deserialize, Serialize};
    use tensorfs::store::Checkpoint;

    use strassen::adapter::QuantPolicy;
    use strassen::ctx::StepCtx;
    use strassen::engine::Engine;
    use strassen::kernels::QuantLane;
    use strassen::v1::tensor::Layout;
    use strassen::v1::weights::WeightLoader;

    use super::{VaeConfig, VaeDecoder, VaeDecoderModel, VaeVariant, flux2_unpatchify_bn_f32};
    use crate::png::{PixelIntegrityStats, bf16_chw_to_rgb_u8, convert_bytes_to_f32};
    use crate::{Result, SdxlError};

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
                .map_err(|e| SdxlError::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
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
            .map_err(|e| SdxlError::Weights(e.to_string()))?;
            let decoder = VaeDecoder::load(config.clone(), &loader)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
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
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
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

        /// Decode a host `f32` latent into RGB u8 pixels (`[H, W, 3]`) + telemetry.
        pub fn decode_host_f32(
            &self,
            latent_f32: &[f32],
            width: u32,
            height: u32,
        ) -> Result<(Vec<u8>, VaeDecodeReport)> {
            let t0 = Instant::now();
            let cfg = &self.model.config;
            let scale = cfg.spatial_scale_factor();
            if width == 0 || height == 0 || !width.is_multiple_of(scale) || !height.is_multiple_of(scale) {
                return Err(SdxlError::Config(format!(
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
                return Err(SdxlError::Config(format!(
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

            let ctx = self.ctx.lock().unwrap_or_else(|e| e.into_inner());
            ctx.begin_step();
            let z = ctx
                .from_host_f32_as_bf16(&nchw_f32, [1, z_ch, h_lat, w_lat])
                .map_err(|e| SdxlError::Cuda(e.to_string()))?
                .with_layout(Layout::Nchw);
            let rgb_t = self
                .decoder
                .decode_nchw(&ctx, &z, apply_scale)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            self.engine
                .sync_compute()
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let peak_vram_bytes = self.engine.mem_info().map_or(0, |(used, _)| used);
            let raw_rgb = ctx
                .to_host_bytes(&rgb_t)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let (rgb_u8, pixel_stats) = bf16_chw_to_rgb_u8(&raw_rgb, width, height)?;

            Ok((
                rgb_u8,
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
    }
}
