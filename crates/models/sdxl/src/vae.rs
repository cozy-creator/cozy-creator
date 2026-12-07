//! Shared zero-Python Conv2d `AutoencoderKL` (SDXL `z=4`) & `AutoencoderKLFlux2` (`z=32`)
//! VAE decoder topology, bijective tensor manifest, and live CUDA GPU decoder.
//!
//! Both SDXL's `AutoencoderKL` (140 decoder+shared tensors) and FLUX.2's `AutoencoderKLFlux2`
//! (143 decoder+shared tensors: + `bn.{running_mean, running_var, num_batches_tracked}`) share
//! the exact same 4-stage `block_out_channels = [128, 256, 512, 512]` Conv2d decoder backbone:
//! `post_quant_conv` -> `conv_in` -> `mid_block` (ResNet + 512-dim Attention + ResNet) ->
//! 4 `up_blocks` (3 ResNet blocks each + 2x nearest `Upsample2D` on stages 0..2) ->
//! `conv_norm_out` (`GroupNorm+SiLU`) -> `conv_out` (`[1, 3, H, W]` RGB).

use serde::{Deserialize, Serialize};
use tensorfs::format::Component;

use crate::{Result, SdxlError};

/// Supported `AutoencoderKL` VAE variants sharing the Conv2d decoder implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VaeVariant {
    /// SDXL `AutoencoderKL` (`z_dim = 4`, `scaling_factor = 0.13025`, 140 decoder+shared tensors).
    Sdxl,
    /// FLUX.2 `AutoencoderKLFlux2` (`z_dim = 32`, 2x2 patchified 128-ch BN stats, 143 decoder+shared tensors).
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
    /// Encoder order `[128, 256, 512, 512]` (decoder reverses to `[512, 512, 256, 128]`).
    pub block_out_channels: Vec<u64>,
    /// Diffusers `layers_per_block` (`2` => decoder has `layers_per_block + 1 = 3` resnets/stage).
    pub layers_per_block: usize,
    pub norm_num_groups: usize,
    pub norm_eps: f32,
    pub scaling_factor: f64,
    pub shift_factor: f64,
    pub has_post_quant_conv: bool,
    pub has_batch_norm: bool,
    pub batch_norm_eps: f32,
    /// Latent spatial patch size (`1` for SDXL, `2` for FLUX.2 `128 = 32 * 2 * 2`).
    pub patch_size: usize,
}

impl VaeConfig {
    /// Exact SDXL Base 1.0 `AutoencoderKL` configuration matching `crates/tensorfs/families/sdxl.json`.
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

    /// Exact FLUX.2 `AutoencoderKLFlux2` configuration matching `crates/tensorfs/families/flux-2.json`.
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

    /// Spatial upsampling factor of the decoder (`2^(block_out_channels.len() - 1) = 8`).
    #[inline]
    pub fn spatial_scale_factor(&self) -> u32 {
        1u32 << self.block_out_channels.len().saturating_sub(1)
    }

    /// Number of packed latent channels (`latent_channels * patch_size^2`: `4` for SDXL, `128` for FLUX.2).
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

        let is_flux2 = component.class.name == "AutoencoderKLFlux2"
            || has_bn
            || conv_in_z == Some(32);

        let mut cfg = if is_flux2 {
            Self::flux2()
        } else {
            Self::sdxl()
        };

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

    /// Exact bijective list of every decoder + shared tensor key and shape in `vae`
    /// (140 tensors for SDXL `AutoencoderKL`, 143 tensors for FLUX.2 `AutoencoderKLFlux2`).
    pub fn expected_tensors(&self) -> Vec<VaeExpectedTensor> {
        let mut out = Vec::with_capacity(144);
        let push = |out: &mut Vec<VaeExpectedTensor>, key: String, shape: Vec<u64>| {
            out.push(VaeExpectedTensor {
                key,
                shape,
                optional: false,
            });
        };

        let z = self.config.latent_channels;
        let rev_ch: Vec<u64> = self.config.block_out_channels.iter().copied().rev().collect();
        let top_c = rev_ch[0];
        let bot_c = *rev_ch.last().expect("non-empty block_out_channels");
        let resnets_per_up = self.config.layers_per_block + 1;

        if self.config.has_batch_norm {
            let packed = self.config.packed_latent_channels();
            push(&mut out, "bn.num_batches_tracked".into(), vec![]);
            push(&mut out, "bn.running_mean".into(), vec![packed]);
            push(&mut out, "bn.running_var".into(), vec![packed]);
        }

        if self.config.has_post_quant_conv {
            push(&mut out, "post_quant_conv.weight".into(), vec![z, z, 1, 1]);
            push(&mut out, "post_quant_conv.bias".into(), vec![z]);
        }

        // decoder.conv_in
        push(&mut out, "decoder.conv_in.weight".into(), vec![top_c, z, 3, 3]);
        push(&mut out, "decoder.conv_in.bias".into(), vec![top_c]);

        // decoder.mid_block (2 resnets + 1 attention)
        push_vae_resnet(&mut out, "decoder.mid_block.resnets.0", top_c, top_c);
        push_vae_attn(&mut out, "decoder.mid_block.attentions.0", top_c);
        push_vae_resnet(&mut out, "decoder.mid_block.resnets.1", top_c, top_c);

        // decoder.up_blocks.0..N
        let mut prev_c = top_c;
        let num_stages = rev_ch.len();
        for (stage_idx, &out_c) in rev_ch.iter().enumerate() {
            for r in 0..resnets_per_up {
                let in_c = if r == 0 { prev_c } else { out_c };
                let prefix = format!("decoder.up_blocks.{stage_idx}.resnets.{r}");
                push_vae_resnet(&mut out, &prefix, in_c, out_c);
            }
            if stage_idx + 1 < num_stages {
                push(
                    &mut out,
                    format!("decoder.up_blocks.{stage_idx}.upsamplers.0.conv.weight"),
                    vec![out_c, out_c, 3, 3],
                );
                push(
                    &mut out,
                    format!("decoder.up_blocks.{stage_idx}.upsamplers.0.conv.bias"),
                    vec![out_c],
                );
            }
            prev_c = out_c;
        }

        // decoder.conv_norm_out & decoder.conv_out
        push(&mut out, "decoder.conv_norm_out.weight".into(), vec![bot_c]);
        push(&mut out, "decoder.conv_norm_out.bias".into(), vec![bot_c]);
        push(
            &mut out,
            "decoder.conv_out.weight".into(),
            vec![self.config.out_channels, bot_c, 3, 3],
        );
        push(
            &mut out,
            "decoder.conv_out.bias".into(),
            vec![self.config.out_channels],
        );

        out
    }

    /// Estimate total BF16 decoder weight bytes.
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

fn push_vae_resnet(out: &mut Vec<VaeExpectedTensor>, prefix: &str, in_c: u64, out_c: u64) {
    let mut add = |suffix: &str, shape: Vec<u64>| {
        out.push(VaeExpectedTensor {
            key: format!("{prefix}.{suffix}"),
            shape,
            optional: false,
        });
    };
    add("norm1.weight", vec![in_c]);
    add("norm1.bias", vec![in_c]);
    add("conv1.weight", vec![out_c, in_c, 3, 3]);
    add("conv1.bias", vec![out_c]);
    add("norm2.weight", vec![out_c]);
    add("norm2.bias", vec![out_c]);
    add("conv2.weight", vec![out_c, out_c, 3, 3]);
    add("conv2.bias", vec![out_c]);
    if in_c != out_c {
        add("conv_shortcut.weight", vec![out_c, in_c, 1, 1]);
        add("conv_shortcut.bias", vec![out_c]);
    }
}

fn push_vae_attn(out: &mut Vec<VaeExpectedTensor>, prefix: &str, c: u64) {
    let mut add = |suffix: &str, shape: Vec<u64>| {
        out.push(VaeExpectedTensor {
            key: format!("{prefix}.{suffix}"),
            shape,
            optional: false,
        });
    };
    add("group_norm.weight", vec![c]);
    add("group_norm.bias", vec![c]);
    add("to_q.weight", vec![c, c]);
    add("to_q.bias", vec![c]);
    add("to_k.weight", vec![c, c]);
    add("to_k.bias", vec![c]);
    add("to_v.weight", vec![c, c]);
    add("to_v.bias", vec![c]);
    add("to_out.0.weight", vec![c, c]);
    add("to_out.0.bias", vec![c]);
}

#[cfg(feature = "cuda")]
pub mod gpu {
    //! Live zero-Python GPU `AutoencoderKL` / `AutoencoderKLFlux2` Conv2d VAE decoder.

    use std::collections::BTreeMap;
    use std::time::Instant;

    use ember_dit::cuda_ffi::{CuDevicePtr, CublasLt, CudaBlockGraphRuntime, DeviceBuf};
    use ember_dit::scheduler::f32_to_bf16_bits;
    use ember_dit::weights::align_up_256;
    use serde::{Deserialize, Serialize};
    use tensorfs::format::Body;
    use tensorfs::store::Checkpoint;

    use super::{VaeConfig, VaeDecoderModel, VaeVariant};
    use crate::cuda_ops::EmberConvVaeOps;
    use crate::png::{PixelIntegrityStats, bf16_chw_to_rgb_u8, convert_bytes_to_bf16, convert_bytes_to_f32};
    use crate::{Result, SdxlError};

    const VAE_IM2COL_BYTES: usize = 48 * 1024 * 1024;
    const VAE_CONV_OUT_BYTES: usize = 16 * 1024 * 1024;
    const VAE_CUBLAS_WS_BYTES: usize = 32 * 1024 * 1024;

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

    /// Resident GPU `AutoencoderKL` / `AutoencoderKLFlux2` decoder (~95 MiB BF16 weights).
    pub struct AutoencoderKlGpuDecoder {
        pub model: VaeDecoderModel,
        weights_buf: DeviceBuf,
        offsets: BTreeMap<String, u64>,
        bn_mean_buf: Option<DeviceBuf>,
        bn_var_buf: Option<DeviceBuf>,
        pub disk_bytes_read: u64,
        pub h2d_bytes_moved: u64,
        pub load_ms: f64,
    }

    impl AutoencoderKlGpuDecoder {
        /// Load real decoder weights from `checkpoint`'s `"vae"` component (converting F16/F32 -> BF16
        /// and preserving `bn.running_mean` / `bn.running_var` in exact F32).
        pub fn from_checkpoint(
            runtime: &CudaBlockGraphRuntime,
            checkpoint: &Checkpoint,
        ) -> Result<Self> {
            let t0 = Instant::now();
            let comp = checkpoint
                .component("vae")
                .map_err(|e| SdxlError::Weights(format!("checkpoint missing 'vae' component: {e}")))?;
            let model = VaeDecoderModel::from_component(comp)?;
            let expected = model.expected_tensors();

            // Pack all BF16 decoder tensors into one 256B-aligned DeviceBuf.
            let mut offsets = BTreeMap::new();
            let mut cursor = 0u64;
            let mut host_uploads: Vec<(u64, Vec<u8>)> = Vec::with_capacity(expected.len());
            let mut bn_mean_f32: Option<Vec<f32>> = None;
            let mut bn_var_f32: Option<Vec<f32>> = None;
            let mut disk_bytes_read = 0u64;

            let by_key: BTreeMap<&str, &tensorfs::format::Tensor> =
                comp.tensors.iter().map(|t| (t.key.as_str(), t)).collect();

            for exp in &expected {
                if exp.key == "bn.num_batches_tracked" {
                    continue;
                }
                let Some(tensor) = by_key.get(exp.key.as_str()).copied() else {
                    return Err(SdxlError::Weights(format!(
                        "vae: missing required decoder tensor {:?}",
                        exp.key
                    )));
                };
                if tensor.shape != exp.shape {
                    return Err(SdxlError::Weights(format!(
                        "vae/{}: shape mismatch: got {:?}, expected {:?}",
                        exp.key, tensor.shape, exp.shape
                    )));
                }
                let raw = match &tensor.body {
                    Body::Data(loc) => {
                        let mut buf = vec![0u8; loc.length as usize];
                        checkpoint.bytes_into(loc, &mut buf)?;
                        disk_bytes_read += loc.length;
                        buf
                    }
                    Body::Encoded { .. } => {
                        let decoded = checkpoint.read("vae", &exp.key)?;
                        disk_bytes_read += decoded.len() as u64;
                        decoded
                    }
                };

                if exp.key == "bn.running_mean" {
                    bn_mean_f32 = Some(convert_bytes_to_f32(tensor.dtype.name(), &raw)?);
                    continue;
                }
                if exp.key == "bn.running_var" {
                    bn_var_f32 = Some(convert_bytes_to_f32(tensor.dtype.name(), &raw)?);
                    continue;
                }

                let bf16 = convert_bytes_to_bf16(tensor.dtype.name(), &raw)?;
                cursor = align_up_256(cursor);
                offsets.insert(exp.key.clone(), cursor);
                cursor += bf16.len() as u64;
                host_uploads.push((offsets[&exp.key], bf16));
            }

            let total_bytes = align_up_256(cursor).max(256) as usize;
            let weights_buf = runtime
                .alloc_buf(total_bytes)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let copy_stream = runtime.copy_stream_handle();
            weights_buf
                .zero_async(copy_stream)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            runtime
                .sync_copy()
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let mut h2d_bytes_moved = 0u64;
            for (off, bytes) in host_uploads {
                h2d_bytes_moved += bytes.len() as u64;
                weights_buf
                    .upload_at_sync(off as usize, &bytes, copy_stream)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            }

            let bn_mean_buf = if let Some(vals) = bn_mean_f32 {
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                let b = runtime
                    .alloc_buf(bytes.len().max(16))
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                b.upload_sync(&bytes, copy_stream)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                h2d_bytes_moved += bytes.len() as u64;
                Some(b)
            } else {
                None
            };
            let bn_var_buf = if let Some(vals) = bn_var_f32 {
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                let b = runtime
                    .alloc_buf(bytes.len().max(16))
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                b.upload_sync(&bytes, copy_stream)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                h2d_bytes_moved += bytes.len() as u64;
                Some(b)
            } else {
                None
            };

            Ok(Self {
                model,
                weights_buf,
                offsets,
                bn_mean_buf,
                bn_var_buf,
                disk_bytes_read,
                h2d_bytes_moved,
                load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }

        /// Construct a synthetic-BF16 VAE decoder for GPU benchmarking without a checkpoint on disk.
        pub fn synthetic(
            runtime: &CudaBlockGraphRuntime,
            config: VaeConfig,
            seed: u64,
        ) -> Result<Self> {
            let t0 = Instant::now();
            let model = VaeDecoderModel::new(config);
            let expected = model.expected_tensors();

            let mut offsets = BTreeMap::new();
            let mut cursor = 0u64;
            let mut shapes: Vec<(String, Vec<u64>, u64)> = Vec::with_capacity(expected.len());
            for exp in &expected {
                if exp.key.starts_with("bn.") {
                    continue;
                }
                let elems: u64 = exp.shape.iter().copied().product();
                let byte_len = elems * 2;
                cursor = align_up_256(cursor);
                offsets.insert(exp.key.clone(), cursor);
                shapes.push((exp.key.clone(), exp.shape.clone(), cursor));
                cursor += byte_len;
            }

            let total_bytes = align_up_256(cursor).max(256) as usize;
            let weights_buf = runtime
                .alloc_buf(total_bytes)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let copy_stream = runtime.copy_stream_handle();
            let mut state = seed ^ 0x5641_4500_0000_0001;
            let mut h2d_bytes_moved = 0u64;

            for (key, shape, off) in shapes {
                let elems = shape.iter().copied().product::<u64>() as usize;
                let mut bytes = Vec::with_capacity(elems * 2);
                let is_norm_w =
                    key.ends_with(".weight") && shape.len() == 1;
                let is_bias = key.ends_with(".bias");
                for _ in 0..elems {
                    let v = if is_norm_w {
                        1.0_f32
                    } else if is_bias {
                        0.0_f32
                    } else {
                        state ^= state >> 12;
                        state ^= state << 25;
                        state ^= state >> 27;
                        let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
                        let u = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                        u * 0.01
                    };
                    bytes.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                weights_buf
                    .upload_at_sync(off as usize, &bytes, copy_stream)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                h2d_bytes_moved += bytes.len() as u64;
            }

            let (bn_mean_buf, bn_var_buf) = if model.config.has_batch_norm {
                let packed = model.config.packed_latent_channels() as usize;
                let zeros: Vec<u8> = vec![0.0_f32; packed]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                let ones: Vec<u8> = vec![1.0_f32; packed]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                let mb = runtime
                    .alloc_buf(zeros.len())
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                let vb = runtime
                    .alloc_buf(ones.len())
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                mb.upload_sync(&zeros, copy_stream)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                vb.upload_sync(&ones, copy_stream)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                h2d_bytes_moved += (zeros.len() + ones.len()) as u64;
                (Some(mb), Some(vb))
            } else {
                (None, None)
            };

            Ok(Self {
                model,
                weights_buf,
                offsets,
                bn_mean_buf,
                bn_var_buf,
                disk_bytes_read: 0,
                h2d_bytes_moved,
                load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }

        fn va(&self, key: &str) -> Result<CuDevicePtr> {
            let off = self.offsets.get(key).copied().ok_or_else(|| {
                SdxlError::Weights(format!("VAE weight key {key:?} not found in GPU buffer"))
            })?;
            Ok(self.weights_buf.ptr() + off)
        }

        /// Decode a host `f32` latent into RGB u8 pixels (`[H, W, 3]`) + telemetry.
        ///
        /// Accepts:
        /// - SDXL: `[1, 4, H/8, W/8]` (NCHW)
        /// - FLUX.2: packed `[H/16 * W/16, 128]` tokens (from `ember-dit --dump-latent`) OR
        ///   unpacked `[1, 32, H/8, W/8]` NCHW!
        #[allow(clippy::too_many_arguments)]
        pub fn decode_host_f32(
            &self,
            runtime: &CudaBlockGraphRuntime,
            cublas: &CublasLt,
            ops: &EmberConvVaeOps,
            latent_f32: &[f32],
            width: u32,
            height: u32,
        ) -> Result<(Vec<u8>, VaeDecodeReport)> {
            let scale = self.model.config.spatial_scale_factor();
            if width == 0 || height == 0 || !width.is_multiple_of(scale) || !height.is_multiple_of(scale) {
                return Err(SdxlError::Config(format!(
                    "image dimensions {width}x{height} must be non-zero multiples of {scale}"
                )));
            }
            let h_lat = (height / scale) as usize;
            let w_lat = (width / scale) as usize;
            let z_ch = self.model.config.latent_channels as usize;
            let unpacked_elems = z_ch * h_lat * w_lat;

            let bf16_bytes: Vec<u8> = latent_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();

            let copy_stream = runtime.copy_stream_handle();
            let compute_stream = runtime.compute_stream_handle();

            if self.model.config.variant == VaeVariant::Flux2
                && self.model.config.has_batch_norm
                && latent_f32.len() == unpacked_elems
                && self.model.config.patch_size == 2
                && width.is_multiple_of(16)
                && height.is_multiple_of(16)
            {
                // Packed FLUX.2 tokens `[rows * cols, 128]` also have `rows*cols*128 == 32*h_lat*w_lat`!
                // By convention, `ember-dit --bench-flux2 --dump-latent` dumps packed `[rows*cols, 128]`.
                let tok_buf = runtime
                    .alloc_buf(bf16_bytes.len())
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                tok_buf
                    .upload_sync(&bf16_bytes, copy_stream)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                let z_buf = runtime
                    .alloc_buf(unpacked_elems * 2)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                let rows = (height / 16) as usize;
                let cols = (width / 16) as usize;
                ops.flux2_unpatchify_bn_bf16(
                    tok_buf.ptr(),
                    self.bn_mean_buf.as_ref().map(DeviceBuf::ptr),
                    self.bn_var_buf.as_ref().map(DeviceBuf::ptr),
                    z_buf.ptr(),
                    rows,
                    cols,
                    z_ch,
                    self.model.config.batch_norm_eps,
                    compute_stream,
                )?;
                return self.decode_unpacked_device_bf16(
                    runtime,
                    cublas,
                    ops,
                    z_buf.ptr(),
                    width,
                    height,
                    false,
                );
            }

            if latent_f32.len() != unpacked_elems {
                return Err(SdxlError::Config(format!(
                    "latent length {} does not match expected {} elements for {:?} {}x{}",
                    latent_f32.len(),
                    unpacked_elems,
                    self.model.config.variant,
                    width,
                    height
                )));
            }

            let z_buf = runtime
                .alloc_buf(bf16_bytes.len())
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            z_buf
                .upload_sync(&bf16_bytes, copy_stream)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            self.decode_unpacked_device_bf16(
                runtime,
                cublas,
                ops,
                z_buf.ptr(),
                width,
                height,
                true,
            )
        }

        /// Decode an already-resident BF16 `[1, C_z, H/8, W/8]` device latent directly to RGB u8.
        /// If `apply_scaling_factor` is true (SDXL), divides `z` by `config.scaling_factor`.
        #[allow(clippy::too_many_arguments)]
        pub fn decode_unpacked_device_bf16(
            &self,
            runtime: &CudaBlockGraphRuntime,
            cublas: &CublasLt,
            ops: &EmberConvVaeOps,
            z_device_ptr: CuDevicePtr,
            width: u32,
            height: u32,
            apply_scaling_factor: bool,
        ) -> Result<(Vec<u8>, VaeDecodeReport)> {
            let t0 = Instant::now();
            let cfg = &self.model.config;
            let scale_factor = cfg.spatial_scale_factor();
            let h_lat = (height / scale_factor) as usize;
            let w_lat = (width / scale_factor) as usize;
            let z_ch = cfg.latent_channels as usize;
            let rev_ch: Vec<usize> = cfg.block_out_channels.iter().rev().map(|&c| c as usize).collect();
            let top_c = rev_ch[0];
            let bot_c = *rev_ch.last().expect("non-empty block_out_channels");
            let resnets_per_up = cfg.layers_per_block + 1;
            let groups = cfg.norm_num_groups;
            let eps = cfg.norm_eps;
            let stream = runtime.compute_stream_handle();

            // Allocate tightly-sized reusable activation buffers:
            // At 1024x1024: buf_a (512 MiB), buf_b (512 MiB), buf_c (256 MiB), im2col (48 MiB),
            // conv_out (16 MiB), cublas_ws (32 MiB) -> ~1.38 GiB total!
            let h_full = height as usize;
            let w_full = width as usize;
            let max_stage_bytes = {
                let mut m = top_c * h_lat * w_lat * 2;
                let mut cur_h = h_lat;
                let mut cur_w = w_lat;
                for (i, &c) in rev_ch.iter().enumerate() {
                    m = m.max(c * cur_h * cur_w * 2);
                    if i + 1 < rev_ch.len() {
                        cur_h *= 2;
                        cur_w *= 2;
                        m = m.max(c * cur_h * cur_w * 2);
                    }
                }
                m
            };
            let buf_c_bytes = (bot_c * h_full * w_full * 2)
                .max((rev_ch[rev_ch.len() - 2]) * (h_full / 2) * (w_full / 2) * 2)
                .max(top_c * h_lat * w_lat * 2);

            let z_scaled = runtime
                .alloc_buf(z_ch * h_lat * w_lat * 2)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let z_post = runtime
                .alloc_buf(z_ch * h_lat * w_lat * 2)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let buf_a = runtime
                .alloc_buf(max_stage_bytes)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let buf_b = runtime
                .alloc_buf(max_stage_bytes)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let buf_c = runtime
                .alloc_buf(buf_c_bytes)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let im2col_buf = runtime
                .alloc_buf(VAE_IM2COL_BYTES)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let conv_out_buf = runtime
                .alloc_buf(VAE_CONV_OUT_BYTES)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let cublas_ws = runtime
                .alloc_buf(VAE_CUBLAS_WS_BYTES)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            // 1. Optional SDXL latent scaling: z = latent / scaling_factor.
            let z_in_ptr = if apply_scaling_factor && (cfg.scaling_factor - 1.0).abs() > 1e-9 {
                ops.scale_bf16(
                    z_device_ptr,
                    z_scaled.ptr(),
                    (1.0 / cfg.scaling_factor) as f32,
                    z_ch * h_lat * w_lat,
                    stream,
                )?;
                z_scaled.ptr()
            } else {
                z_device_ptr
            };

            // 2. post_quant_conv (1x1 conv).
            let conv_in_src = if cfg.has_post_quant_conv {
                ops.conv2d_bf16(
                    cublas,
                    z_in_ptr,
                    self.va("post_quant_conv.weight")?,
                    Some(self.va("post_quant_conv.bias")?),
                    z_post.ptr(),
                    1,
                    z_ch,
                    h_lat,
                    w_lat,
                    z_ch,
                    1,
                    1,
                    0,
                    1,
                    &im2col_buf,
                    &conv_out_buf,
                    &cublas_ws,
                    stream,
                )?;
                z_post.ptr()
            } else {
                z_in_ptr
            };

            // 3. decoder.conv_in (3x3 pad=1 -> buf_a [1, top_c, h_lat, w_lat]).
            ops.conv2d_bf16(
                cublas,
                conv_in_src,
                self.va("decoder.conv_in.weight")?,
                Some(self.va("decoder.conv_in.bias")?),
                buf_a.ptr(),
                1,
                z_ch,
                h_lat,
                w_lat,
                top_c,
                3,
                3,
                1,
                1,
                &im2col_buf,
                &conv_out_buf,
                &cublas_ws,
                stream,
            )?;

            // Helper closure for one VAE ResnetBlock2D reading & writing `buf_a`.
            let run_resnet = |prefix: &str, in_c: usize, out_c: usize, h: usize, w: usize| -> Result<()> {
                let hw = h * w;
                ops.group_norm_bf16(
                    buf_a.ptr(),
                    Some(self.va(&format!("{prefix}.norm1.weight"))?),
                    Some(self.va(&format!("{prefix}.norm1.bias"))?),
                    buf_b.ptr(),
                    1,
                    in_c,
                    hw,
                    groups,
                    eps,
                    true,
                    stream,
                )?;
                ops.conv2d_bf16(
                    cublas,
                    buf_b.ptr(),
                    self.va(&format!("{prefix}.conv1.weight"))?,
                    Some(self.va(&format!("{prefix}.conv1.bias"))?),
                    buf_c.ptr(),
                    1,
                    in_c,
                    h,
                    w,
                    out_c,
                    3,
                    3,
                    1,
                    1,
                    &im2col_buf,
                    &conv_out_buf,
                    &cublas_ws,
                    stream,
                )?;
                ops.group_norm_bf16(
                    buf_c.ptr(),
                    Some(self.va(&format!("{prefix}.norm2.weight"))?),
                    Some(self.va(&format!("{prefix}.norm2.bias"))?),
                    buf_b.ptr(),
                    1,
                    out_c,
                    hw,
                    groups,
                    eps,
                    true,
                    stream,
                )?;
                ops.conv2d_bf16(
                    cublas,
                    buf_b.ptr(),
                    self.va(&format!("{prefix}.conv2.weight"))?,
                    Some(self.va(&format!("{prefix}.conv2.bias"))?),
                    buf_c.ptr(),
                    1,
                    out_c,
                    h,
                    w,
                    out_c,
                    3,
                    3,
                    1,
                    1,
                    &im2col_buf,
                    &conv_out_buf,
                    &cublas_ws,
                    stream,
                )?;
                if in_c != out_c {
                    ops.conv2d_bf16(
                        cublas,
                        buf_a.ptr(),
                        self.va(&format!("{prefix}.conv_shortcut.weight"))?,
                        Some(self.va(&format!("{prefix}.conv_shortcut.bias"))?),
                        buf_b.ptr(),
                        1,
                        in_c,
                        h,
                        w,
                        out_c,
                        1,
                        1,
                        0,
                        1,
                        &im2col_buf,
                        &conv_out_buf,
                        &cublas_ws,
                        stream,
                    )?;
                    ops.add_residual_bf16(buf_a.ptr(), buf_b.ptr(), buf_c.ptr(), out_c * hw, stream)?;
                } else {
                    ops.add_residual_bf16(buf_a.ptr(), buf_a.ptr(), buf_c.ptr(), out_c * hw, stream)?;
                }
                Ok(())
            };

            // 4. decoder.mid_block: resnets.0 -> attentions.0 -> resnets.1
            run_resnet("decoder.mid_block.resnets.0", top_c, top_c, h_lat, w_lat)?;
            {
                let seq = h_lat * w_lat;
                let attn_bytes = seq * top_c * 2;
                let q_buf = runtime
                    .alloc_buf(attn_bytes)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                let k_buf = runtime
                    .alloc_buf(attn_bytes)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                let v_buf = runtime
                    .alloc_buf(attn_bytes)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                let o_buf = runtime
                    .alloc_buf(attn_bytes)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;

                let p = "decoder.mid_block.attentions.0";
                ops.group_norm_bf16(
                    buf_a.ptr(),
                    Some(self.va(&format!("{p}.group_norm.weight"))?),
                    Some(self.va(&format!("{p}.group_norm.bias"))?),
                    buf_b.ptr(),
                    1,
                    top_c,
                    seq,
                    groups,
                    eps,
                    false,
                    stream,
                )?;
                ops.nchw_to_nhwc_bf16(buf_b.ptr(), buf_c.ptr(), 1, top_c, seq, stream)?;
                ops.linear_bias_bf16(
                    cublas,
                    buf_c.ptr(),
                    self.va(&format!("{p}.to_q.weight"))?,
                    Some(self.va(&format!("{p}.to_q.bias"))?),
                    q_buf.ptr(),
                    seq,
                    top_c,
                    top_c,
                    &cublas_ws,
                    stream,
                )?;
                ops.linear_bias_bf16(
                    cublas,
                    buf_c.ptr(),
                    self.va(&format!("{p}.to_k.weight"))?,
                    Some(self.va(&format!("{p}.to_k.bias"))?),
                    k_buf.ptr(),
                    seq,
                    top_c,
                    top_c,
                    &cublas_ws,
                    stream,
                )?;
                ops.linear_bias_bf16(
                    cublas,
                    buf_c.ptr(),
                    self.va(&format!("{p}.to_v.weight"))?,
                    Some(self.va(&format!("{p}.to_v.bias"))?),
                    v_buf.ptr(),
                    seq,
                    top_c,
                    top_c,
                    &cublas_ws,
                    stream,
                )?;
                ops.flash_sdpa_bf16(
                    q_buf.ptr(),
                    k_buf.ptr(),
                    v_buf.ptr(),
                    o_buf.ptr(),
                    1,
                    1,
                    seq,
                    seq,
                    top_c,
                    1.0 / (top_c as f32).sqrt(),
                    stream,
                )?;
                ops.linear_bias_bf16(
                    cublas,
                    o_buf.ptr(),
                    self.va(&format!("{p}.to_out.0.weight"))?,
                    Some(self.va(&format!("{p}.to_out.0.bias"))?),
                    buf_c.ptr(),
                    seq,
                    top_c,
                    top_c,
                    &cublas_ws,
                    stream,
                )?;
                ops.nhwc_to_nchw_bf16(buf_c.ptr(), buf_b.ptr(), 1, top_c, seq, stream)?;
                ops.add_residual_bf16(buf_a.ptr(), buf_a.ptr(), buf_b.ptr(), top_c * seq, stream)?;
            }
            run_resnet("decoder.mid_block.resnets.1", top_c, top_c, h_lat, w_lat)?;

            // 5. decoder.up_blocks.0..N
            let mut cur_c = top_c;
            let mut cur_h = h_lat;
            let mut cur_w = w_lat;
            for (stage_idx, &out_c) in rev_ch.iter().enumerate() {
                for r in 0..resnets_per_up {
                    let in_c = if r == 0 { cur_c } else { out_c };
                    let prefix = format!("decoder.up_blocks.{stage_idx}.resnets.{r}");
                    run_resnet(&prefix, in_c, out_c, cur_h, cur_w)?;
                }
                cur_c = out_c;
                if stage_idx + 1 < rev_ch.len() {
                    ops.upsample_nearest_2x_bf16(
                        buf_a.ptr(),
                        buf_b.ptr(),
                        1,
                        cur_c,
                        cur_h,
                        cur_w,
                        stream,
                    )?;
                    cur_h *= 2;
                    cur_w *= 2;
                    ops.conv2d_bf16(
                        cublas,
                        buf_b.ptr(),
                        self.va(&format!("decoder.up_blocks.{stage_idx}.upsamplers.0.conv.weight"))?,
                        Some(self.va(&format!("decoder.up_blocks.{stage_idx}.upsamplers.0.conv.bias"))?),
                        buf_a.ptr(),
                        1,
                        cur_c,
                        cur_h,
                        cur_w,
                        cur_c,
                        3,
                        3,
                        1,
                        1,
                        &im2col_buf,
                        &conv_out_buf,
                        &cublas_ws,
                        stream,
                    )?;
                }
            }

            // 6. decoder.conv_norm_out (GroupNorm + SiLU) -> decoder.conv_out ([1, 3, H, W]).
            ops.group_norm_bf16(
                buf_a.ptr(),
                Some(self.va("decoder.conv_norm_out.weight")?),
                Some(self.va("decoder.conv_norm_out.bias")?),
                buf_b.ptr(),
                1,
                bot_c,
                cur_h * cur_w,
                groups,
                eps,
                true,
                stream,
            )?;
            let out_rgb_bytes = (cfg.out_channels as usize) * cur_h * cur_w * 2;
            let rgb_dev = runtime
                .alloc_buf(out_rgb_bytes)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            ops.conv2d_bf16(
                cublas,
                buf_b.ptr(),
                self.va("decoder.conv_out.weight")?,
                Some(self.va("decoder.conv_out.bias")?),
                rgb_dev.ptr(),
                1,
                bot_c,
                cur_h,
                cur_w,
                cfg.out_channels as usize,
                3,
                3,
                1,
                1,
                &im2col_buf,
                &conv_out_buf,
                &cublas_ws,
                stream,
            )?;

            runtime
                .sync_compute()
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let peak_vram_bytes = runtime
                .mem_info()
                .map(|(free, total)| total.saturating_sub(free) as u64)
                .unwrap_or(0);

            let mut raw_rgb_bf16 = vec![0u8; out_rgb_bytes];
            rgb_dev
                .download_sync(&mut raw_rgb_bf16, stream)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let (rgb_u8, pixel_stats) = bf16_chw_to_rgb_u8(&raw_rgb_bf16, width, height)?;

            let vae_decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let report = VaeDecodeReport {
                variant: cfg.variant,
                width,
                height,
                vae_load_ms: self.load_ms,
                vae_decode_ms,
                disk_bytes_read: self.disk_bytes_read,
                h2d_bytes_moved: self.h2d_bytes_moved,
                peak_vram_bytes,
                pixel_stats,
            };
            Ok((rgb_u8, report))
        }
    }
}
