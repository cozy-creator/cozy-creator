//! End-to-end zero-Python Rust SDXL UNet + shared Conv2d AutoencoderKL / AutoencoderKLFlux2
//! GPU execution engine and telemetry harness.
//!
//! Zero Python, zero PyTorch, zero `unsafe` in this module (all FFI stays strictly inside
//! `strassen::cuda_ffi` and `crate::cuda_ops`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::png::PixelIntegrityStats;
use crate::scheduler::{SDXL_DEFAULT_GUIDANCE, SDXL_DEFAULT_STEPS};
use crate::vae::VaeVariant;

/// Complete configuration for running `bench_sdxl` (UNet + VAE or standalone `--decode-only`).
#[derive(Debug, Clone)]
pub struct SdxlBenchConfig {
    pub store_path: Option<PathBuf>,
    pub vae_store_path: Option<PathBuf>,
    pub synthetic: bool,
    pub decode_only: bool,
    pub vae_variant: VaeVariant,
    pub skip_vae: bool,
    pub sidecar_path: PathBuf,
    pub device: i32,
    pub width: u32,
    pub height: u32,
    pub text_tokens: u32,
    pub steps: usize,
    pub guidance: f32,
    pub karras: bool,
    pub seed: u64,
    pub vram_limit_bytes: Option<u64>,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub load_inputs: Option<PathBuf>,
    pub dump_latent: Option<PathBuf>,
    pub out_image: Option<PathBuf>,
    pub process_init_ms: f64,
}

impl Default for SdxlBenchConfig {
    fn default() -> Self {
        Self {
            store_path: None,
            vae_store_path: None,
            synthetic: true,
            decode_only: false,
            vae_variant: VaeVariant::Sdxl,
            skip_vae: false,
            sidecar_path: PathBuf::from("libstrassen_kernels_sm89.so"),
            device: 0,
            width: 1024,
            height: 1024,
            text_tokens: crate::SDXL_DEFAULT_TEXT_TOKENS,
            steps: SDXL_DEFAULT_STEPS,
            guidance: SDXL_DEFAULT_GUIDANCE,
            karras: false,
            seed: 42,
            vram_limit_bytes: None,
            use_varena: true,
            use_graphs: true,
            load_inputs: None,
            dump_latent: None,
            out_image: None,
            process_init_ms: 0.0,
        }
    }
}

/// Complete JSON telemetry emitted by `bench_sdxl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdxlBenchReport {
    pub variant: String,
    pub sm_code: u32,
    pub synthetic_weights: bool,
    pub use_varena: bool,
    pub use_graphs: bool,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance: f32,
    pub process_init_ms: f64,
    pub disk_load_ms: f64,
    pub disk_bytes_read: u64,
    pub disk_gbps: f64,
    pub initial_upload_ms: f64,
    pub graph_capture_ms: f64,
    pub per_step_ms: Vec<f64>,
    pub step0_ms: f64,
    pub steady_step_ms: f64,
    pub vae_decode_ms: f64,
    pub h2d_bytes_moved: u64,
    pub h2d_bytes_per_step: f64,
    pub evictions: u64,
    pub prefetch_stall_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_vram_gib: f64,
    pub peak_host_rss_bytes: u64,
    pub non_finite_count: usize,
    pub latent_l2_norm: f64,
    pub dumped_latent_path: Option<String>,
    pub output_image_path: Option<String>,
    pub pixel_stats: Option<PixelIntegrityStats>,
}

#[cfg(feature = "cuda")]
pub mod gpu {
    //! Live CUDA / cuBLASLt / `varena` VMM / per-stage `CUgraphExec` SDXL UNet + VAE executor.

    use std::collections::BTreeMap;
    use std::fs::File;
    use std::io::Write;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    use strassen::cuda_ffi::varena_bridge::{
        VarenaUploadContext, commit_completed, map_varena_err, release_pin_fenced, use_region_on,
    };
    use strassen::cuda_ffi::{
        CuDevicePtr, CublasLt, CudaBlockGraphRuntime, DeviceBuf, StreamHandle,
    };
    use strassen::tensor::summarize_bf16_latent;
    use strassen::models::DitArchitecture;
    use strassen::scheduler::f32_to_bf16_bits;
    use strassen::weights::{BlockRegionLayout, BoundTensor, CheckpointResolver};
    use tensorfs::format::Body;
    use tensorfs::store::Checkpoint;

    use super::{SdxlBenchConfig, SdxlBenchReport};
    use crate::cuda_ops::{StrassenConvVaeOps, read_peak_host_rss_bytes};
    use crate::png::{convert_bytes_to_bf16, write_image_rgb};
    use crate::scheduler::{
        SDXL_TIMESTEP_PROJ_DIM, SdxlSchedulerConfig, build_sdxl_schedule,
        scale_model_input_factor, sdxl_pack_add_embedding_input_bf16,
        sdxl_sinusoidal_embedding_bf16, sdxl_time_ids,
    };
    use crate::vae::VaeConfig;
    use crate::vae::gpu::AutoencoderKlGpuDecoder;
    use crate::{
        Result, SDXL_ATTN_GROUP_NORM_EPS, SDXL_LATENT_SCALE, SDXL_LAYER_NORM_EPS,
        SDXL_RESNET_NORM_EPS, SdxlConfig, SdxlError, SdxlModel, SdxlStageKind,
    };

    const UNET_IM2COL_BYTES: usize = 32 * 1024 * 1024;
    const UNET_CONV_OUT_BYTES: usize = 32 * 1024 * 1024;
    const UNET_CUBLAS_WS_BYTES: usize = 32 * 1024 * 1024;

    /// Atomic I/O and DMA telemetry counters shared across `varena` fill callbacks.
    #[derive(Default)]
    struct IoCounters {
        disk_bytes: AtomicU64,
        disk_ns: AtomicU64,
        h2d_bytes: AtomicU64,
    }

    enum SdxlRegionBacking {
        Varena(Arc<strassen::alloc::Region>),
        Standalone(#[allow(dead_code)] DeviceBuf),
    }

    struct ActivePin {
        pin: Option<strassen::alloc::Pin>,
        stream: StreamHandle,
    }

    impl Drop for ActivePin {
        fn drop(&mut self) {
            if let Some(pin) = self.pin.take() {
                release_pin_fenced(pin, self.stream);
            }
        }
    }

    struct SdxlWeightRegion {
        name: String,
        stable_va: CuDevicePtr,
        offsets: BTreeMap<String, u64>,
        backing: SdxlRegionBacking,
    }

    impl SdxlWeightRegion {
        fn va(&self, key: &str) -> Result<CuDevicePtr> {
            let off = self.offsets.get(key).copied().ok_or_else(|| {
                SdxlError::Weights(format!(
                    "tensor {key:?} missing in SDXL weight region {:?}",
                    self.name
                ))
            })?;
            Ok(self.stable_va + off)
        }

        fn acquire_pin(&self, stream: StreamHandle) -> Result<ActivePin> {
            match &self.backing {
                SdxlRegionBacking::Varena(region) => {
                    let pin = use_region_on(region, stream)
                        .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                    Ok(ActivePin {
                        pin: Some(pin),
                        stream,
                    })
                }
                SdxlRegionBacking::Standalone(_) => Ok(ActivePin { pin: None, stream }),
            }
        }
    }

    fn tensor_offsets_from_layout(layout: &BlockRegionLayout) -> BTreeMap<String, u64> {
        let mut map = BTreeMap::new();
        for t in &layout.tensors {
            if let Some(p) = t.parts.first() {
                map.insert(t.key.clone(), p.region_offset);
            }
        }
        map
    }

    fn read_unet_tensor_bf16(
        checkpoint: &Checkpoint,
        component: &str,
        tensor: &BoundTensor,
        counters: &IoCounters,
    ) -> Result<Vec<u8>> {
        let comp = checkpoint.component(component)?;
        let meta = comp
            .tensors
            .iter()
            .find(|t| t.key == tensor.key)
            .ok_or_else(|| SdxlError::Weights(format!("{component}: missing {:?}", tensor.key)))?;
        let t0 = Instant::now();
        let raw = match &meta.body {
            Body::Data(loc) => {
                let mut buf = vec![0u8; loc.length as usize];
                checkpoint.bytes_into(loc, &mut buf)?;
                counters.disk_bytes.fetch_add(loc.length, Ordering::Relaxed);
                buf
            }
            Body::Encoded { .. } => {
                let decoded = checkpoint.read(component, &tensor.key)?;
                counters
                    .disk_bytes
                    .fetch_add(decoded.len() as u64, Ordering::Relaxed);
                decoded
            }
        };
        counters
            .disk_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        convert_bytes_to_bf16(meta.dtype.name(), &raw)
    }

    fn build_synthetic_bf16_bytes(tensor: &BoundTensor, seed: u64) -> Vec<u8> {
        let elems = tensor.logical_shape.iter().copied().product::<u64>() as usize;
        let mut out = Vec::with_capacity(elems * 2);
        let is_norm_w = tensor.logical_shape.len() == 1 && tensor.key.ends_with(".weight");
        let is_bias = tensor.key.ends_with(".bias");
        let mut state = seed ^ (tensor.key.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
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
                u * 0.008
            };
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    struct SdxlCheckpointSource {
        upload: Arc<VarenaUploadContext>,
        checkpoint: Arc<Checkpoint>,
        component: String,
        tensors: Vec<BoundTensor>,
        counters: Arc<IoCounters>,
    }

    impl strassen::alloc::Source for SdxlCheckpointSource {
        fn fill(
            &self,
            fill: strassen::alloc::Fill,
            _consumer: Option<u64>,
        ) -> strassen::alloc::Result<Option<strassen::alloc::Pin>> {
            self.upload.zero_fill(&fill)?;
            for tensor in &self.tensors {
                let bf16 = read_unet_tensor_bf16(
                    &self.checkpoint,
                    &self.component,
                    tensor,
                    &self.counters,
                )
                .map_err(|e| strassen::alloc::Error::Source {
                    status: -1,
                    detail: e.to_string(),
                    bytes: tensor.logical_bytes,
                })?;
                let off = tensor.parts[0].region_offset as usize;
                self.upload.upload_slice(&fill, off, &bf16)?;
                self.counters
                    .h2d_bytes
                    .fetch_add(bf16.len() as u64, Ordering::Relaxed);
            }
            Ok(Some(commit_completed(fill)?))
        }

        fn ahead(&self) -> bool {
            true
        }
    }

    struct SdxlSyntheticSource {
        upload: Arc<VarenaUploadContext>,
        aligned_len: usize,
        tile: Arc<Vec<u8>>,
        one_d_overrides: Vec<(usize, Vec<u8>)>,
        counters: Arc<IoCounters>,
    }

    impl SdxlSyntheticSource {
        fn new(
            upload: Arc<VarenaUploadContext>,
            aligned_len: usize,
            tensors: &[BoundTensor],
            seed: u64,
            counters: Arc<IoCounters>,
        ) -> Self {
            // Pre-build a 4 MiB deterministic BF16 tile once so `varena` refills stream at
            // full PCIe H2D bandwidth instead of recomputing per-element CPU PRNG on eviction.
            const TILE_BYTES: usize = 4 * 1024 * 1024;
            let tile_elems = TILE_BYTES / 2;
            let mut tile = Vec::with_capacity(TILE_BYTES);
            let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
            if state == 0 {
                state = 0x517c_c1b7_2722_0a95;
            }
            for _ in 0..tile_elems {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                tile.extend_from_slice(&f32_to_bf16_bits(u * 0.008).to_le_bytes());
            }
            // Preserve exact 1.0 norm weights and 0.0 biases for numerical stability.
            let mut one_d_overrides = Vec::new();
            for (idx, tensor) in tensors.iter().enumerate() {
                if tensor.logical_shape.len() == 1 {
                    let bytes = build_synthetic_bf16_bytes(tensor, seed.wrapping_add(idx as u64));
                    one_d_overrides.push((tensor.parts[0].region_offset as usize, bytes));
                }
            }
            Self {
                upload,
                aligned_len,
                tile: Arc::new(tile),
                one_d_overrides,
                counters,
            }
        }
    }

    impl strassen::alloc::Source for SdxlSyntheticSource {
        fn fill(
            &self,
            fill: strassen::alloc::Fill,
            _consumer: Option<u64>,
        ) -> strassen::alloc::Result<Option<strassen::alloc::Pin>> {
            let mut off = 0usize;
            while off < self.aligned_len {
                let n = (self.aligned_len - off).min(self.tile.len());
                self.upload.upload_slice(&fill, off, &self.tile[..n])?;
                off += n;
            }
            for (off, bytes) in &self.one_d_overrides {
                self.upload.upload_slice(&fill, *off, bytes)?;
            }
            self.counters
                .h2d_bytes
                .fetch_add(self.aligned_len as u64, Ordering::Relaxed);
            Ok(Some(commit_completed(fill)?))
        }

        fn ahead(&self) -> bool {
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_weight_region(
        runtime: &CudaBlockGraphRuntime,
        varena_dev: Option<&'static strassen::alloc::Device>,
        upload: Option<&Arc<VarenaUploadContext>>,
        checkpoint: Option<&Arc<Checkpoint>>,
        component: &str,
        layout: &BlockRegionLayout,
        seed: u64,
        set_name: &str,
        counters: &Arc<IoCounters>,
    ) -> Result<SdxlWeightRegion> {
        let offsets = tensor_offsets_from_layout(layout);
        let aligned_len = (layout.aligned_bytes as usize).max(256);

        if let (Some(vdev), Some(up)) = (varena_dev, upload) {
            let source: Arc<dyn strassen::alloc::Source> = if let Some(ck) = checkpoint {
                Arc::new(SdxlCheckpointSource {
                    upload: Arc::clone(up),
                    checkpoint: Arc::clone(ck),
                    component: component.to_owned(),
                    tensors: layout.tensors.clone(),
                    counters: Arc::clone(counters),
                })
            } else {
                Arc::new(SdxlSyntheticSource::new(
                    Arc::clone(up),
                    aligned_len,
                    &layout.tensors,
                    seed,
                    Arc::clone(counters),
                ))
            };
            let region = vdev
                .region_in(aligned_len, source, Some(set_name))
                .map_err(map_varena_err)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let stable_va = region.ptr();
            Ok(SdxlWeightRegion {
                name: layout.name.clone(),
                stable_va,
                offsets,
                backing: SdxlRegionBacking::Varena(region),
            })
        } else {
            let buf = runtime
                .alloc_buf(aligned_len)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let copy_stream = runtime.copy_stream_handle();
            buf.zero_async(copy_stream)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            runtime
                .sync_copy()
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            for (idx, tensor) in layout.tensors.iter().enumerate() {
                let bf16 = if let Some(ck) = checkpoint {
                    read_unet_tensor_bf16(ck, component, tensor, counters)?
                } else {
                    build_synthetic_bf16_bytes(tensor, seed.wrapping_add(idx as u64))
                };
                let off = tensor.parts[0].region_offset as usize;
                buf.upload_at_sync(off, &bf16, copy_stream)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                counters
                    .h2d_bytes
                    .fetch_add(bf16.len() as u64, Ordering::Relaxed);
            }
            let stable_va = buf.ptr();
            Ok(SdxlWeightRegion {
                name: layout.name.clone(),
                stable_va,
                offsets,
                backing: SdxlRegionBacking::Standalone(buf),
            })
        }
    }

    /// Fixed-VA GPU activation & skip-stack scratch for SDXL UNet (`CUgraphExec` invariant!).
    struct SdxlScratch {
        /// `[1, 4, h0, w0]` BF16 denoised latent `x`.
        latent_x: DeviceBuf,
        /// `[1, 4, h0, w0]` BF16 scaled latent `x / sqrt(sigma^2 + 1)`.
        scaled_x: DeviceBuf,
        /// `[B, 4, h0, w0]` BF16 UNet input sample (CFG duplicates `scaled_x`).
        sample_in: DeviceBuf,
        /// `[B, 4, h0, w0]` BF16 UNet raw output.
        noise_out: DeviceBuf,
        /// `[1, 4, h0, w0]` BF16 CFG-blended noise prediction.
        guided_pred: DeviceBuf,
        /// `[B, text_tokens, 2048]` BF16 CLIP+OpenCLIP text embeddings.
        prompt_embeds: DeviceBuf,
        /// `[B, 2816]` BF16 packed `[pooled_embeds(1280), add_time_embeds(1536)]`.
        add_emb_in: DeviceBuf,
        /// `[B, 320]` BF16 timestep sinusoidal embedding.
        t_sin: DeviceBuf,
        /// `[B, 1280]` BF16 `time_embedding` output.
        t_emb: DeviceBuf,
        /// `[B, 1280]` BF16 `add_embedding` output.
        aug_emb: DeviceBuf,
        /// `[B, 1280]` BF16 `silu(t_emb + aug_emb)` shared across all ResNet blocks.
        emb_silu: DeviceBuf,
        /// `[B, 1280]` BF16 scratch for `time_emb_proj` output inside ResNet blocks.
        temb_proj: DeviceBuf,
        /// Active spatial feature map `[B, C, H, W]`.
        cur: DeviceBuf,
        /// Spatial scratch 1 (norm / concat / conv1).
        h1: DeviceBuf,
        /// Spatial scratch 2 (conv2 / shortcut / residual).
        h2: DeviceBuf,
        /// Spatial scratch 3 (concat / residual preservation).
        h3: DeviceBuf,
        /// 9 skip connection buffers (`0..9`).
        skips: Vec<DeviceBuf>,
        /// Transformer hidden `[B*S, C]`.
        attn_x: DeviceBuf,
        /// Transformer LayerNorm output `[B*S, C]`.
        attn_norm: DeviceBuf,
        /// Attention Q/K/V/O `[B*S, C]`.
        attn_q: DeviceBuf,
        attn_k: DeviceBuf,
        attn_v: DeviceBuf,
        attn_out: DeviceBuf,
        /// GEGLU projection `[B*S, 8*C]` and gated activation `[B*S, 4*C]`.
        ff_proj: DeviceBuf,
        ff_act: DeviceBuf,
        /// Strip-tiled Conv2d scratch + cuBLASLt workspace.
        im2col_buf: DeviceBuf,
        conv_out_buf: DeviceBuf,
        cublas_ws: DeviceBuf,
    }

    impl SdxlScratch {
        fn allocate(
            runtime: &CudaBlockGraphRuntime,
            cfg: &SdxlConfig,
            batch: usize,
            h0: usize,
            w0: usize,
            text_tokens: usize,
        ) -> Result<Self> {
            let h1 = (h0 / 2).max(1);
            let w1 = (w0 / 2).max(1);
            let h2 = (h1 / 2).max(1);
            let w2 = (w1 / 2).max(1);
            let [c0, c1, c2] = [
                cfg.block_out_channels[0] as usize,
                cfg.block_out_channels[1] as usize,
                cfg.block_out_channels[2] as usize,
            ];
            let te = cfg.time_embed_dim as usize;
            let in_c = cfg.in_channels as usize;

            let max_spatial = ((c1 + c0) * h0 * w0)
                .max((c2 + c1) * h1 * w1)
                .max((c2 + c2) * h2 * w2);
            let spatial_bytes = batch * max_spatial * 2;

            let max_attn_elems = (c1 * h1 * w1).max(c2 * h2 * w2);
            let attn_bytes = batch * max_attn_elems * 2;
            let max_kv_elems = max_attn_elems.max(c2 * text_tokens);
            let kv_bytes = batch * max_kv_elems * 2;
            let max_ff_proj = (8 * c1 * h1 * w1).max(8 * c2 * h2 * w2);
            let ff_proj_bytes = batch * max_ff_proj * 2;
            let ff_act_bytes = ff_proj_bytes / 2;

            let alloc = |bytes: usize| -> Result<DeviceBuf> {
                runtime
                    .alloc_buf(bytes.max(256))
                    .map_err(|e| SdxlError::Cuda(e.to_string()))
            };

            let skip_specs = [
                c0 * h0 * w0,
                c0 * h0 * w0,
                c0 * h0 * w0,
                c0 * h1 * w1,
                c1 * h1 * w1,
                c1 * h1 * w1,
                c1 * h2 * w2,
                c2 * h2 * w2,
                c2 * h2 * w2,
            ];
            let mut skips = Vec::with_capacity(9);
            for elems in skip_specs {
                skips.push(alloc(batch * elems * 2)?);
            }

            Ok(Self {
                latent_x: alloc(in_c * h0 * w0 * 2)?,
                scaled_x: alloc(in_c * h0 * w0 * 2)?,
                sample_in: alloc(batch * in_c * h0 * w0 * 2)?,
                noise_out: alloc(batch * in_c * h0 * w0 * 2)?,
                guided_pred: alloc(in_c * h0 * w0 * 2)?,
                prompt_embeds: alloc(batch * text_tokens * (cfg.cross_attention_dim as usize) * 2)?,
                add_emb_in: alloc(batch * (cfg.add_embed_in_dim as usize) * 2)?,
                t_sin: alloc(batch * SDXL_TIMESTEP_PROJ_DIM * 2)?,
                t_emb: alloc(batch * te * 2)?,
                aug_emb: alloc(batch * te * 2)?,
                emb_silu: alloc(batch * te * 2)?,
                temb_proj: alloc(batch * te * 2)?,
                cur: alloc(spatial_bytes)?,
                h1: alloc(spatial_bytes)?,
                h2: alloc(spatial_bytes)?,
                h3: alloc(spatial_bytes)?,
                skips,
                attn_x: alloc(attn_bytes)?,
                attn_norm: alloc(attn_bytes)?,
                attn_q: alloc(attn_bytes)?,
                attn_k: alloc(kv_bytes)?,
                attn_v: alloc(kv_bytes)?,
                attn_out: alloc(attn_bytes)?,
                ff_proj: alloc(ff_proj_bytes)?,
                ff_act: alloc(ff_act_bytes)?,
                im2col_buf: alloc(UNET_IM2COL_BYTES)?,
                conv_out_buf: alloc(UNET_CONV_OUT_BYTES)?,
                cublas_ws: alloc(UNET_CUBLAS_WS_BYTES)?,
            })
        }
    }

    /// UNet-owned GPU activations & weight regions, dropped explicitly before standalone Conv2d
    /// VAE decode so UNet + VAE never co-reside in VRAM under tight `--vram-gib 6.0` caps.
    struct SdxlUnetState {
        scratch: SdxlScratch,
        stages: Vec<SdxlWeightRegion>,
        pinned: SdxlWeightRegion,
    }

    /// End-to-end zero-Python SDXL UNet + VAE GPU runner.
    ///
    /// Drop order invariant: `Drop::drop` destroys all `CUgraphExec` handles BEFORE `ops`,
    /// `cublas`, `unet` (`stages`, `pinned`, `scratch`), or `runtime` drop.
    pub struct SdxlGpuRunner {
        model: SdxlModel,
        unet: Option<SdxlUnetState>,
        cublas: CublasLt,
        ops: StrassenConvVaeOps,
        checkpoint: Option<Arc<Checkpoint>>,
        counters: Arc<IoCounters>,
        width: u32,
        height: u32,
        batch: usize,
        text_tokens: usize,
        initial_upload_ms: f64,
        synthetic: bool,
        use_varena: bool,
        use_graphs: bool,
        varena_device: Option<&'static strassen::alloc::Device>,
        runtime: CudaBlockGraphRuntime,
    }

    impl Drop for SdxlGpuRunner {
        fn drop(&mut self) {
            self.runtime.destroy_block_graphs();
        }
    }

    /// Final output of an SDXL GPU generation run (optional RGB pixels + telemetry + cancel flag).
    #[derive(Debug, Clone)]
    pub struct SdxlGenerateOutput {
        pub rgb: Option<Vec<u8>>,
        pub cancelled: bool,
        pub report: SdxlBenchReport,
    }

    impl SdxlGpuRunner {
        /// Build a live SDXL GPU runner from either `--store <CKPT>` or `--synthetic`.
        pub fn build(config: &SdxlBenchConfig) -> Result<Self> {
            Self::build_with_checkpoint(None, config)
        }

        /// Build a live SDXL GPU runner from an already-opened TensorFS [`Checkpoint`] (when
        /// provided), or falling back to `config.store_path` / synthetic weights.
        pub fn build_with_checkpoint(
            preopened_checkpoint: Option<Arc<Checkpoint>>,
            config: &SdxlBenchConfig,
        ) -> Result<Self> {
            if config.width == 0
                || config.height == 0
                || !config.width.is_multiple_of(SDXL_LATENT_SCALE * 4)
                || !config.height.is_multiple_of(SDXL_LATENT_SCALE * 4)
            {
                return Err(SdxlError::Config(format!(
                    "SDXL width ({}) and height ({}) must be non-zero multiples of {}",
                    config.width,
                    config.height,
                    SDXL_LATENT_SCALE * 4
                )));
            }
            if preopened_checkpoint.is_none() && !config.synthetic && config.store_path.is_none() {
                return Err(SdxlError::Config(
                    "specify either `--store <CHECKPOINT>` or `--synthetic`".into(),
                ));
            }

            let t0 = Instant::now();
            let counters = Arc::new(IoCounters::default());

            let (checkpoint, model, resolved) = if let Some(ck) = preopened_checkpoint {
                let unet = ck.component("unet")?;
                let model = SdxlModel::from_component(unet)?;
                let resolved = CheckpointResolver::resolve(ck.header(), &model)
                    .map_err(|e| SdxlError::Weights(e.to_string()))?
                    .repack_logical_bf16();
                (Some(ck), model, resolved)
            } else if let Some(ref store_path) = config.store_path {
                let ck = Arc::new(Checkpoint::folder(store_path, None)?);
                let unet = ck.component("unet")?;
                let model = SdxlModel::from_component(unet)?;
                // Always pack logical BF16 sizes so F16/F32/BF16/encoded checkpoints bind cleanly.
                let resolved = CheckpointResolver::resolve(ck.header(), &model)
                    .map_err(|e| SdxlError::Weights(e.to_string()))?
                    .repack_logical_bf16();
                (Some(ck), model, resolved)
            } else {
                let model = SdxlModel::base_1_0();
                let resolved = CheckpointResolver::synthetic_bf16(&model)
                    .map_err(|e| SdxlError::Weights(e.to_string()))?;
                (None, model, resolved)
            };

            let stage_count = resolved.blocks.len();
            let varena_device = if config.use_varena {
                strassen::alloc::activate(config.device, false)
                    .map_err(map_varena_err)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                if let Some(limit) = config.vram_limit_bytes {
                    let _ = strassen::alloc::set_limit(config.device, Some(limit as usize))
                        .map_err(map_varena_err)
                        .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                }
                Some(
                    strassen::alloc::Device::open(config.device)
                        .map_err(map_varena_err)
                        .map_err(|e| SdxlError::Cuda(e.to_string()))?,
                )
            } else {
                None
            };

            let runtime = CudaBlockGraphRuntime::new_on_device(config.device, stage_count)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let cublas = CublasLt::load().map_err(|e| SdxlError::Cuda(e.to_string()))?;
            let ops = StrassenConvVaeOps::load(&config.sidecar_path)?;

            let upload = if varena_device.is_some() {
                Some(Arc::new(
                    VarenaUploadContext::from_runtime(&runtime)
                        .map_err(|e| SdxlError::Cuda(e.to_string()))?,
                ))
            } else {
                None
            };

            let set_name = model.variant_name();
            let pinned = bind_weight_region(
                &runtime,
                varena_device,
                upload.as_ref(),
                checkpoint.as_ref(),
                &resolved.component,
                &resolved.pinned,
                config.seed,
                &set_name,
                &counters,
            )?;

            let mut stages = Vec::with_capacity(stage_count);
            for (i, layout) in resolved.blocks.iter().enumerate() {
                stages.push(bind_weight_region(
                    &runtime,
                    varena_device,
                    upload.as_ref(),
                    checkpoint.as_ref(),
                    &resolved.component,
                    layout,
                    config.seed.wrapping_add((i as u64 + 1) * 1009),
                    &set_name,
                    &counters,
                )?);
            }

            let batch = if config.guidance > 1.0 { 2 } else { 1 };
            let h0 = (config.height / SDXL_LATENT_SCALE) as usize;
            let w0 = (config.width / SDXL_LATENT_SCALE) as usize;
            let text_tokens = config.text_tokens.max(1) as usize;

            // Pre-build cuDNN 9 Flash SDPA execution plans outside CUDA Graph capture for
            // every SDXL UNet attention stage (`head_dim = 64` runs on cuDNN Tensor Cores at
            // ~200 TFLOPS instead of falling back to scalar SDPA).
            let h1 = (h0 / 2).max(1);
            let w1 = (w0 / 2).max(1);
            let h2 = (h1 / 2).max(1);
            let w2 = (w1 / 2).max(1);
            let c0 = model.config.block_out_channels[0] as usize;
            let c1 = model.config.block_out_channels[1] as usize;
            let c2 = model.config.block_out_channels[2] as usize;
            if ops.cudnn_sdpa_ready() {
                let hd = model.config.head_dim as usize;
                let heads1 = c1 / hd;
                let heads2 = c2 / hd;
                let _ = ops.prepare_cudnn_sdpa(batch, heads1, h1 * w1, h1 * w1, hd);
                let _ = ops.prepare_cudnn_sdpa(batch, heads1, h1 * w1, text_tokens, hd);
                let _ = ops.prepare_cudnn_sdpa(batch, heads2, h2 * w2, h2 * w2, hd);
                let _ = ops.prepare_cudnn_sdpa(batch, heads2, h2 * w2, text_tokens, hd);
            }

            // Pre-build cuDNN 9 NHWC Graph Conv2d execution plans + scratch OUTSIDE CUDA Graph
            // capture so every captured UNet ResNet/downsample/upsample stage hits NHWC Tensor Cores.
            if ops.cudnn_conv2d_ready() {
                let conv_shapes: [(usize, usize, usize, usize, usize, usize, usize); 24] = [
                    // Down0 / Up2 (h0, w0)
                    (model.config.in_channels as usize, c0, h0, w0, 3, 1, 1),
                    (c0, model.config.out_channels as usize, h0, w0, 3, 1, 1),
                    (c0, c0, h0, w0, 3, 1, 1),
                    (c0, c0, h0, w0, 3, 2, 1),
                    (c1, c1, h0, w0, 3, 1, 1),
                    (c1 + c0, c0, h0, w0, 3, 1, 1),
                    (c1 + c0, c0, h0, w0, 1, 1, 0),
                    (c0 + c0, c0, h0, w0, 3, 1, 1),
                    (c0 + c0, c0, h0, w0, 1, 1, 0),
                    // Down1 / Up1 (h1, w1)
                    (c0, c1, h1, w1, 3, 1, 1),
                    (c0, c1, h1, w1, 1, 1, 0),
                    (c1, c1, h1, w1, 3, 1, 1),
                    (c1, c1, h1, w1, 3, 2, 1),
                    (c2, c2, h1, w1, 3, 1, 1),
                    (c2 + c1, c1, h1, w1, 3, 1, 1),
                    (c2 + c1, c1, h1, w1, 1, 1, 0),
                    (c1 + c1, c1, h1, w1, 3, 1, 1),
                    (c1 + c1, c1, h1, w1, 1, 1, 0),
                    (c1 + c0, c1, h1, w1, 3, 1, 1),
                    (c1 + c0, c1, h1, w1, 1, 1, 0),
                    // Down2 / Mid / Up0 (h2, w2)
                    (c1, c2, h2, w2, 3, 1, 1),
                    (c1, c2, h2, w2, 1, 1, 0),
                    (c2, c2, h2, w2, 3, 1, 1),
                    (c2 + c2, c2, h2, w2, 3, 1, 1),
                ];
                for &(ci, co, h, w, k, s, p) in &conv_shapes {
                    let _ = ops.prepare_cudnn_conv2d(batch, ci, h, w, co, k, k, s, p);
                }
                // Remaining Up0 concat shortcuts + (c2 + c1 -> c2) shapes
                let _ = ops.prepare_cudnn_conv2d(batch, c2 + c2, h2, w2, c2, 1, 1, 1, 0);
                let _ = ops.prepare_cudnn_conv2d(batch, c2 + c1, h2, w2, c2, 3, 3, 1, 1);
                let _ = ops.prepare_cudnn_conv2d(batch, c2 + c1, h2, w2, c2, 1, 1, 1, 0);
            }

            let scratch =
                SdxlScratch::allocate(&runtime, &model.config, batch, h0, w0, text_tokens)?;

            // Load real inputs from `--load-inputs <DIR>` or deterministic synthetic inputs.
            let (latent_f32, prompt_f32, pooled_f32, time_ids) =
                load_or_generate_inputs(config, &model.config, batch, h0, w0, text_tokens)?;

            let copy_stream = runtime.copy_stream_handle();
            let latent_bf16 = f32_slice_to_bf16_bytes(&latent_f32);
            scratch
                .latent_x
                .upload_sync(&latent_bf16, copy_stream)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let prompt_bf16 = f32_slice_to_bf16_bytes(&prompt_f32);
            scratch
                .prompt_embeds
                .upload_sync(&prompt_bf16, copy_stream)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let pooled_dim = (model.config.add_embed_in_dim as usize)
                .saturating_sub(6 * model.config.addition_time_embed_dim);
            let mut add_in_bytes =
                Vec::with_capacity(batch * (model.config.add_embed_in_dim as usize) * 2);
            for b in 0..batch {
                let p_slice = &pooled_f32[b * pooled_dim..(b + 1) * pooled_dim];
                add_in_bytes.extend_from_slice(&sdxl_pack_add_embedding_input_bf16(
                    p_slice,
                    time_ids,
                    model.config.addition_time_embed_dim,
                ));
            }
            scratch
                .add_emb_in
                .upload_sync(&add_in_bytes, copy_stream)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let initial_upload_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let is_synthetic = checkpoint.is_none();

            Ok(Self {
                model,
                unet: Some(SdxlUnetState {
                    scratch,
                    stages,
                    pinned,
                }),
                cublas,
                ops,
                checkpoint,
                counters,
                width: config.width,
                height: config.height,
                batch,
                text_tokens,
                initial_upload_ms,
                synthetic: is_synthetic,
                use_varena: varena_device.is_some(),
                use_graphs: config.use_graphs,
                varena_device,
                runtime,
            })
        }

        fn unet_state(&self) -> Result<&SdxlUnetState> {
            self.unet.as_ref().ok_or_else(|| {
                SdxlError::Cuda("SDXL UNet state was already released for VAE decode".into())
            })
        }

        /// Synchronize streams, destroy captured UNet `CUgraphExec` handles, drop all UNet
        /// `varena` weight regions and activation scratch, and reclaim driver VRAM room BEFORE
        /// allocating/running standalone Conv2d VAE decode.
        fn release_unet_for_vae(&mut self) -> Result<()> {
            self.runtime
                .sync_compute()
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            self.runtime
                .sync_copy()
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            self.runtime.destroy_block_graphs();
            self.unet = None;
            if self.use_varena {
                let _ = strassen::alloc::make_driver_room(self.runtime.device());
            }
            Ok(())
        }

        /// Execute the full SDXL denoising loop + optional zero-Python GPU Conv2d VAE decode.
        pub fn run_benchmark(&mut self, config: &SdxlBenchConfig) -> Result<SdxlBenchReport> {
            self.run_with_progress(config, None, None, |_, _, _| Ok(true), || Ok(()))
                .map(|out| out.report)
        }

        /// Execute the SDXL denoising loop + optional Conv2d VAE decode with early cancellation
        /// checks (before step 0, before every step, before progress emission, and before VAE
        /// decode) and per-step progress callbacks.
        pub fn run_with_progress(
            &mut self,
            config: &SdxlBenchConfig,
            vae_checkpoint: Option<&Checkpoint>,
            cancel_flag: Option<&AtomicBool>,
            mut on_step: impl FnMut(usize, usize, f64) -> Result<bool>,
            mut on_decode_start: impl FnMut() -> Result<()>,
        ) -> Result<SdxlGenerateOutput> {
            let sched_cfg = if config.karras {
                SdxlSchedulerConfig::sdxl_karras()
            } else {
                SdxlSchedulerConfig::sdxl_base()
            };
            let sched = build_sdxl_schedule(&sched_cfg, config.steps);
            let total_steps = sched.timesteps.len();
            let sm_code = self
                .runtime
                .sm_code()
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let h0 = (self.height / SDXL_LATENT_SCALE) as usize;
            let w0 = (self.width / SDXL_LATENT_SCALE) as usize;
            let h1 = (h0 / 2).max(1);
            let w1 = (w0 / 2).max(1);
            let h2 = (h1 / 2).max(1);
            let w2 = (w1 / 2).max(1);

            let mut per_step_ms = Vec::with_capacity(total_steps);
            let mut graph_capture_ms = 0.0_f64;
            let mut prefetch_stall_ms = 0.0_f64;
            let mut peak_vram_bytes = 0u64;
            let mut cancelled = false;

            for (step_idx, &t_val) in sched.timesteps.iter().enumerate() {
                if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                    cancelled = true;
                    break;
                }
                let sigma = sched.sigmas[step_idx];
                let sigma_next = sched.sigmas[step_idx + 1];
                let step_t0 = Instant::now();

                // 1. Pinned prefix: time_embedding, add_embedding, scale_model_input, conv_in, skip[0].
                self.run_prefix(t_val, sigma, h0, w0)?;

                // 2. All 13 sequential UNet stages with per-stage `CUgraphExec` + `varena` VMM.
                let stage_count = self.unet_state()?.stages.len();
                for stage_idx in 0..stage_count {
                    let stage_kind = SdxlStageKind::ALL[stage_idx];
                    let compute_stream = self.runtime.compute_stream_handle();
                    let pin_t0 = Instant::now();
                    let _pin = self.unet_state()?.stages[stage_idx].acquire_pin(compute_stream)?;
                    prefetch_stall_ms += pin_t0.elapsed().as_secs_f64() * 1000.0;

                    if self.use_graphs {
                        if self.runtime.block_graph(stage_idx).is_none() {
                            let cap_guard = if self.use_varena {
                                Some(
                                    strassen::alloc::enter_capture(self.runtime.device())
                                        .map_err(map_varena_err)
                                        .map_err(|e| SdxlError::Cuda(e.to_string()))?,
                                )
                            } else {
                                None
                            };
                            let cap_t0 = Instant::now();
                            let unet = self.unet.as_ref().ok_or_else(|| {
                                SdxlError::Cuda(
                                    "SDXL UNet state was already released for VAE decode".into(),
                                )
                            })?;
                            let stage_reg = &unet.stages[stage_idx];
                            let cfg = &self.model.config;
                            let scratch = &unet.scratch;
                            let cublas = &self.cublas;
                            let ops = &self.ops;
                            let batch = self.batch;
                            let text_tokens = self.text_tokens;
                            self.runtime
                                .capture_block_graph(stage_idx, || {
                                    record_stage(
                                        stage_kind,
                                        cfg,
                                        stage_reg,
                                        scratch,
                                        cublas,
                                        ops,
                                        batch,
                                        h0,
                                        w0,
                                        h1,
                                        w1,
                                        h2,
                                        w2,
                                        text_tokens,
                                        compute_stream,
                                    )
                                    .map_err(|e| strassen::Error::Kernel(e.to_string()))
                                })
                                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                            graph_capture_ms += cap_t0.elapsed().as_secs_f64() * 1000.0;
                            drop(cap_guard);
                        }
                        self.runtime
                            .launch_block_graph(stage_idx)
                            .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                    } else {
                        let unet = self.unet_state()?;
                        record_stage(
                            stage_kind,
                            &self.model.config,
                            &unet.stages[stage_idx],
                            &unet.scratch,
                            &self.cublas,
                            &self.ops,
                            self.batch,
                            h0,
                            w0,
                            h1,
                            w1,
                            h2,
                            w2,
                            self.text_tokens,
                            compute_stream,
                        )?;
                    }

                    if step_idx == 0
                        && let Ok((free, total)) = self.runtime.mem_info()
                    {
                        peak_vram_bytes = peak_vram_bytes.max(total.saturating_sub(free) as u64);
                    }
                }

                // 3. Pinned suffix (`conv_norm_out` + `conv_out` + CFG blend + Euler step).
                self.run_suffix_and_euler(h0, w0, config.guidance, (sigma_next - sigma) as f32)?;
                self.runtime
                    .sync_compute()
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                let this_step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                per_step_ms.push(this_step_ms);

                if let Ok((free, total)) = self.runtime.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(total.saturating_sub(free) as u64);
                }

                if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                    cancelled = true;
                    break;
                }
                if !on_step(step_idx + 1, total_steps, this_step_ms)? {
                    cancelled = true;
                    break;
                }
            }

            // Download final denoised latent `[1, 4, h0, w0]` BEFORE releasing UNet VRAM.
            let raw_latent = {
                let unet = self.unet_state()?;
                let mut buf = vec![0u8; unet.scratch.latent_x.bytes()];
                unet.scratch
                    .latent_x
                    .download_sync(&mut buf, self.runtime.compute_stream_handle())
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                buf
            };
            let (latent_f32, latent_stats) = summarize_bf16_latent(&raw_latent);

            // Snapshot UNet varena fill/eviction telemetry before dropping UNet regions.
            let (varena_filled, evictions) = if let Some(vdev) = self.varena_device {
                match vdev.stats() {
                    Ok(st) => (st.filled_bytes, st.evictions),
                    Err(_) => (0, 0),
                }
            } else {
                (0, 0)
            };

            let dumped_latent_path = if let Some(ref dump_path) = config.dump_latent {
                let mut f = File::create(dump_path)?;
                for v in &latent_f32 {
                    f.write_all(&v.to_le_bytes())?;
                }
                f.flush()?;
                Some(dump_path.display().to_string())
            } else {
                None
            };

            // Optional zero-Python GPU Conv2d AutoencoderKL VAE decode -> PNG/PPM.
            // Explicitly drop UNet varena regions + CUgraphExec pool + UNet scratch BEFORE
            // allocating/running standalone Conv2d VAE so `--vram-gib 6.0` stays strictly < 6 GiB!
            let mut vae_decode_ms = 0.0_f64;
            let mut vae_disk_bytes = 0u64;
            let mut vae_h2d_bytes = 0u64;
            let mut output_image_path = None;
            let mut pixel_stats = None;
            let mut rgb_out = None;

            if !cancelled && cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                cancelled = true;
            }

            if !cancelled && (!config.skip_vae || config.out_image.is_some()) {
                on_decode_start()?;
                self.release_unet_for_vae()?;

                let vae_decoder = if let Some(vck) = vae_checkpoint {
                    AutoencoderKlGpuDecoder::from_checkpoint(&self.runtime, vck)?
                } else if let Some(ref vae_path) = config.vae_store_path {
                    let vck = Checkpoint::folder(vae_path, None)?;
                    AutoencoderKlGpuDecoder::from_checkpoint(&self.runtime, &vck)?
                } else if let Some(ref ck) = self.checkpoint {
                    if ck.header().component("vae").is_some() {
                        AutoencoderKlGpuDecoder::from_checkpoint(&self.runtime, ck)?
                    } else {
                        return Err(SdxlError::Weights(
                            "SDXL checkpoint is missing required `vae` component and no companion VAE checkpoint was provided".into(),
                        ));
                    }
                } else {
                    AutoencoderKlGpuDecoder::synthetic(&self.runtime, VaeConfig::sdxl(), config.seed)?
                };
                let (rgb, vrep) = vae_decoder.decode_host_f32(
                    &self.runtime,
                    &self.cublas,
                    &self.ops,
                    &latent_f32,
                    self.width,
                    self.height,
                )?;
                vae_decode_ms = vrep.vae_decode_ms;
                vae_disk_bytes = vrep.disk_bytes_read;
                vae_h2d_bytes = vrep.h2d_bytes_moved;
                peak_vram_bytes = peak_vram_bytes.max(vrep.peak_vram_bytes);
                if let Some(ref img_path) = config.out_image {
                    write_image_rgb(img_path, &rgb, self.width, self.height)?;
                    output_image_path = Some(img_path.display().to_string());
                }
                pixel_stats = Some(vrep.pixel_stats);
                rgb_out = Some(rgb);
            }

            let step0_ms = per_step_ms.first().copied().unwrap_or(0.0);
            let steady_step_ms = if per_step_ms.len() > 1 {
                let tail = &per_step_ms[1..];
                tail.iter().sum::<f64>() / (tail.len() as f64)
            } else {
                step0_ms
            };

            let disk_bytes_read = self.counters.disk_bytes.load(Ordering::Relaxed) + vae_disk_bytes;
            let disk_load_ms = (self.counters.disk_ns.load(Ordering::Relaxed) as f64) / 1e6;
            let disk_gbps = if disk_load_ms > 0.0 {
                (disk_bytes_read as f64 / 1e9) / (disk_load_ms / 1e3)
            } else {
                0.0
            };

            let h2d_bytes_moved = self
                .counters
                .h2d_bytes
                .load(Ordering::Relaxed)
                .max(varena_filled)
                + vae_h2d_bytes;
            let h2d_bytes_per_step = if !per_step_ms.is_empty() {
                (h2d_bytes_moved as f64) / (per_step_ms.len() as f64)
            } else {
                0.0
            };
            let non_finite_count = latent_stats.non_finite
                + pixel_stats.as_ref().map_or(0, |ps| ps.non_finite);

            let report = SdxlBenchReport {
                variant: self.model.variant_name(),
                sm_code,
                synthetic_weights: self.synthetic,
                use_varena: self.use_varena,
                use_graphs: self.use_graphs,
                width: self.width,
                height: self.height,
                steps: per_step_ms.len(),
                guidance: config.guidance,
                process_init_ms: config.process_init_ms,
                disk_load_ms,
                disk_bytes_read,
                disk_gbps,
                initial_upload_ms: self.initial_upload_ms,
                graph_capture_ms,
                per_step_ms,
                step0_ms,
                steady_step_ms,
                vae_decode_ms,
                h2d_bytes_moved,
                h2d_bytes_per_step,
                evictions,
                prefetch_stall_ms,
                peak_vram_bytes,
                peak_vram_gib: peak_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                peak_host_rss_bytes: read_peak_host_rss_bytes(),
                non_finite_count,
                latent_l2_norm: latent_stats.l2_norm,
                dumped_latent_path,
                output_image_path,
                pixel_stats,
            };
            Ok(SdxlGenerateOutput {
                rgb: rgb_out,
                cancelled,
                report,
            })
        }

        fn run_prefix(&self, timestep: f64, sigma: f64, h0: usize, w0: usize) -> Result<()> {
            let unet = self.unet_state()?;
            let scratch = &unet.scratch;
            let pinned = &unet.pinned;
            let stream = self.runtime.compute_stream_handle();
            let _pin = pinned.acquire_pin(stream)?;
            let te = self.model.config.time_embed_dim as usize;
            let c0 = self.model.config.block_out_channels[0] as usize;
            let add_in = self.model.config.add_embed_in_dim as usize;
            let in_c = self.model.config.in_channels as usize;

            // Upload sinusoidal timestep embedding replicated across batch.
            let single_t = sdxl_sinusoidal_embedding_bf16(timestep, SDXL_TIMESTEP_PROJ_DIM);
            let mut batch_t = Vec::with_capacity(single_t.len() * self.batch);
            for _ in 0..self.batch {
                batch_t.extend_from_slice(&single_t);
            }
            scratch
                .t_sin
                .upload_sync(&batch_t, self.runtime.copy_stream_handle())
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            // time_embedding: 320 -> 1280 -> silu -> 1280.
            self.ops.linear_bias_bf16(
                &self.cublas,
                scratch.t_sin.ptr(),
                pinned.va("time_embedding.linear_1.weight")?,
                Some(pinned.va("time_embedding.linear_1.bias")?),
                scratch.temb_proj.ptr(),
                self.batch,
                te,
                c0,
                &scratch.cublas_ws,
                stream,
            )?;
            self.ops.silu_bf16(
                scratch.temb_proj.ptr(),
                scratch.temb_proj.ptr(),
                self.batch * te,
                stream,
            )?;
            self.ops.linear_bias_bf16(
                &self.cublas,
                scratch.temb_proj.ptr(),
                pinned.va("time_embedding.linear_2.weight")?,
                Some(pinned.va("time_embedding.linear_2.bias")?),
                scratch.t_emb.ptr(),
                self.batch,
                te,
                te,
                &scratch.cublas_ws,
                stream,
            )?;

            // add_embedding: 2816 -> 1280 -> silu -> 1280.
            self.ops.linear_bias_bf16(
                &self.cublas,
                scratch.add_emb_in.ptr(),
                pinned.va("add_embedding.linear_1.weight")?,
                Some(pinned.va("add_embedding.linear_1.bias")?),
                scratch.temb_proj.ptr(),
                self.batch,
                te,
                add_in,
                &scratch.cublas_ws,
                stream,
            )?;
            self.ops.silu_bf16(
                scratch.temb_proj.ptr(),
                scratch.temb_proj.ptr(),
                self.batch * te,
                stream,
            )?;
            self.ops.linear_bias_bf16(
                &self.cublas,
                scratch.temb_proj.ptr(),
                pinned.va("add_embedding.linear_2.weight")?,
                Some(pinned.va("add_embedding.linear_2.bias")?),
                scratch.aug_emb.ptr(),
                self.batch,
                te,
                te,
                &scratch.cublas_ws,
                stream,
            )?;

            // emb_silu = silu(t_emb + aug_emb).
            self.ops.add_residual_bf16(
                scratch.t_emb.ptr(),
                scratch.t_emb.ptr(),
                scratch.aug_emb.ptr(),
                self.batch * te,
                stream,
            )?;
            self.ops.silu_bf16(
                scratch.t_emb.ptr(),
                scratch.emb_silu.ptr(),
                self.batch * te,
                stream,
            )?;

            // scale_model_input(latent_x, sigma) -> replicate across batch.
            let latent_elems = in_c * h0 * w0;
            let latent_bytes = latent_elems * 2;
            self.ops.scale_bf16(
                scratch.latent_x.ptr(),
                scratch.scaled_x.ptr(),
                scale_model_input_factor(sigma),
                latent_elems,
                stream,
            )?;
            for b in 0..self.batch {
                self.runtime
                    .dtod_on_compute(
                        scratch.sample_in.ptr() + (b * latent_bytes) as u64,
                        scratch.scaled_x.ptr(),
                        latent_bytes,
                    )
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            }

            // conv_in: [B, 4, h0, w0] -> cur [B, 320, h0, w0] -> save skip[0].
            self.ops.conv2d_bf16(
                &self.cublas,
                scratch.sample_in.ptr(),
                pinned.va("conv_in.weight")?,
                Some(pinned.va("conv_in.bias")?),
                scratch.cur.ptr(),
                self.batch,
                in_c,
                h0,
                w0,
                c0,
                3,
                3,
                1,
                1,
                &scratch.im2col_buf,
                &scratch.conv_out_buf,
                &scratch.cublas_ws,
                stream,
            )?;
            self.runtime
                .dtod_on_compute(
                    scratch.skips[0].ptr(),
                    scratch.cur.ptr(),
                    self.batch * c0 * h0 * w0 * 2,
                )
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            Ok(())
        }

        fn run_suffix_and_euler(
            &self,
            h0: usize,
            w0: usize,
            guidance: f32,
            dt: f32,
        ) -> Result<()> {
            let unet = self.unet_state()?;
            let scratch = &unet.scratch;
            let pinned = &unet.pinned;
            let stream = self.runtime.compute_stream_handle();
            let _pin = pinned.acquire_pin(stream)?;
            let c0 = self.model.config.block_out_channels[0] as usize;
            let out_c = self.model.config.out_channels as usize;
            let latent_elems = out_c * h0 * w0;

            self.ops.group_norm_bf16(
                scratch.cur.ptr(),
                Some(pinned.va("conv_norm_out.weight")?),
                Some(pinned.va("conv_norm_out.bias")?),
                scratch.h1.ptr(),
                self.batch,
                c0,
                h0 * w0,
                self.model.config.norm_num_groups,
                SDXL_RESNET_NORM_EPS,
                true,
                stream,
            )?;
            self.ops.conv2d_bf16(
                &self.cublas,
                scratch.h1.ptr(),
                pinned.va("conv_out.weight")?,
                Some(pinned.va("conv_out.bias")?),
                scratch.noise_out.ptr(),
                self.batch,
                c0,
                h0,
                w0,
                out_c,
                3,
                3,
                1,
                1,
                &scratch.im2col_buf,
                &scratch.conv_out_buf,
                &scratch.cublas_ws,
                stream,
            )?;

            let pred_ptr = if self.batch == 2 {
                let uncond = scratch.noise_out.ptr();
                let cond = scratch.noise_out.ptr() + (latent_elems * 2) as u64;
                self.ops.cfg_blend_bf16(
                    uncond,
                    cond,
                    scratch.guided_pred.ptr(),
                    guidance,
                    latent_elems,
                    stream,
                )?;
                scratch.guided_pred.ptr()
            } else {
                scratch.noise_out.ptr()
            };

            self.ops.euler_step_bf16(
                scratch.latent_x.ptr(),
                pred_ptr,
                dt,
                latent_elems,
                stream,
            )?;
            Ok(())
        }
    }

    /// Run standalone `--decode-only` GPU Conv2d VAE decode (supports BOTH SDXL `z=4` AND FLUX.2 `z=32`!).
    pub fn run_decode_only(config: &SdxlBenchConfig) -> Result<SdxlBenchReport> {
        let runtime = CudaBlockGraphRuntime::new_on_device(config.device, 0)
            .map_err(|e| SdxlError::Cuda(e.to_string()))?;
        let sm_code = runtime.sm_code().map_err(|e| SdxlError::Cuda(e.to_string()))?;
        let cublas = CublasLt::load().map_err(|e| SdxlError::Cuda(e.to_string()))?;
        let ops = StrassenConvVaeOps::load(&config.sidecar_path)?;

        let store = config.vae_store_path.as_ref().or(config.store_path.as_ref());
        let decoder = if let Some(path) = store {
            let ck = Checkpoint::folder(path, None)?;
            AutoencoderKlGpuDecoder::from_checkpoint(&runtime, &ck)?
        } else {
            let vcfg = match config.vae_variant {
                crate::vae::VaeVariant::Sdxl => VaeConfig::sdxl(),
                crate::vae::VaeVariant::Flux2 => VaeConfig::flux2(),
            };
            AutoencoderKlGpuDecoder::synthetic(&runtime, vcfg, config.seed)?
        };

        let scale = decoder.model.config.spatial_scale_factor();
        let expected_elems = (decoder.model.config.latent_channels as usize)
            * ((config.height / scale) as usize)
            * ((config.width / scale) as usize);

        let latent_f32 = if let Some(ref inp) = config.load_inputs {
            let path = if inp.is_dir() {
                inp.join("latent.bin")
            } else {
                inp.clone()
            };
            read_f32_bin(&path, expected_elems)?
        } else {
            deterministic_f32_vec(config.seed ^ 0x5641_454c_4154, expected_elems, 0.5)
        };

        let l2 = latent_f32
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();

        let (rgb, vrep) = decoder.decode_host_f32(
            &runtime,
            &cublas,
            &ops,
            &latent_f32,
            config.width,
            config.height,
        )?;
        let output_image_path = if let Some(ref out_path) = config.out_image {
            write_image_rgb(out_path, &rgb, config.width, config.height)?;
            Some(out_path.display().to_string())
        } else {
            None
        };

        let disk_gbps = if vrep.vae_load_ms > 0.0 && vrep.disk_bytes_read > 0 {
            (vrep.disk_bytes_read as f64 / 1e9) / (vrep.vae_load_ms / 1e3)
        } else {
            0.0
        };

        Ok(SdxlBenchReport {
            variant: format!("vae-{:?}", vrep.variant).to_ascii_lowercase(),
            sm_code,
            synthetic_weights: store.is_none(),
            use_varena: false,
            use_graphs: false,
            width: config.width,
            height: config.height,
            steps: 0,
            guidance: 1.0,
            process_init_ms: config.process_init_ms,
            disk_load_ms: vrep.vae_load_ms,
            disk_bytes_read: vrep.disk_bytes_read,
            disk_gbps,
            initial_upload_ms: vrep.vae_load_ms,
            graph_capture_ms: 0.0,
            per_step_ms: vec![],
            step0_ms: 0.0,
            steady_step_ms: 0.0,
            vae_decode_ms: vrep.vae_decode_ms,
            h2d_bytes_moved: vrep.h2d_bytes_moved,
            h2d_bytes_per_step: 0.0,
            evictions: 0,
            prefetch_stall_ms: 0.0,
            peak_vram_bytes: vrep.peak_vram_bytes,
            peak_vram_gib: vrep.peak_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            peak_host_rss_bytes: read_peak_host_rss_bytes(),
            non_finite_count: vrep.pixel_stats.non_finite,
            latent_l2_norm: l2,
            dumped_latent_path: None,
            output_image_path,
            pixel_stats: Some(vrep.pixel_stats),
        })
    }

    // ========================================================================
    // Per-stage UNet CUDA-Graph-capturable forward recording
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn record_unet_resnet(
        prefix: &str,
        in_c: usize,
        out_c: usize,
        h: usize,
        w: usize,
        in_ptr: CuDevicePtr,
        out_ptr: CuDevicePtr,
        cfg: &SdxlConfig,
        reg: &SdxlWeightRegion,
        scratch: &SdxlScratch,
        cublas: &CublasLt,
        ops: &StrassenConvVaeOps,
        batch: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let hw = h * w;
        let te = cfg.time_embed_dim as usize;
        // 1. norm1 + silu -> h1
        ops.group_norm_bf16(
            in_ptr,
            Some(reg.va(&format!("{prefix}.norm1.weight"))?),
            Some(reg.va(&format!("{prefix}.norm1.bias"))?),
            scratch.h1.ptr(),
            batch,
            in_c,
            hw,
            cfg.norm_num_groups,
            SDXL_RESNET_NORM_EPS,
            true,
            stream,
        )?;
        // 2. conv1 -> h2
        ops.conv2d_bf16(
            cublas,
            scratch.h1.ptr(),
            reg.va(&format!("{prefix}.conv1.weight"))?,
            Some(reg.va(&format!("{prefix}.conv1.bias"))?),
            scratch.h2.ptr(),
            batch,
            in_c,
            h,
            w,
            out_c,
            3,
            3,
            1,
            1,
            &scratch.im2col_buf,
            &scratch.conv_out_buf,
            &scratch.cublas_ws,
            stream,
        )?;
        // 3. time_emb_proj(emb_silu) -> temb_proj; broadcast-add into h2
        ops.linear_bias_bf16(
            cublas,
            scratch.emb_silu.ptr(),
            reg.va(&format!("{prefix}.time_emb_proj.weight"))?,
            Some(reg.va(&format!("{prefix}.time_emb_proj.bias"))?),
            scratch.temb_proj.ptr(),
            batch,
            out_c,
            te,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.broadcast_time_emb_add_bf16(
            scratch.h2.ptr(),
            scratch.temb_proj.ptr(),
            batch,
            out_c,
            hw,
            stream,
        )?;
        // 4. norm2 + silu -> h1
        ops.group_norm_bf16(
            scratch.h2.ptr(),
            Some(reg.va(&format!("{prefix}.norm2.weight"))?),
            Some(reg.va(&format!("{prefix}.norm2.bias"))?),
            scratch.h1.ptr(),
            batch,
            out_c,
            hw,
            cfg.norm_num_groups,
            SDXL_RESNET_NORM_EPS,
            true,
            stream,
        )?;
        // 5. conv2 -> h2
        ops.conv2d_bf16(
            cublas,
            scratch.h1.ptr(),
            reg.va(&format!("{prefix}.conv2.weight"))?,
            Some(reg.va(&format!("{prefix}.conv2.bias"))?),
            scratch.h2.ptr(),
            batch,
            out_c,
            h,
            w,
            out_c,
            3,
            3,
            1,
            1,
            &scratch.im2col_buf,
            &scratch.conv_out_buf,
            &scratch.cublas_ws,
            stream,
        )?;
        // 6. Residual shortcut -> out_ptr
        if in_c != out_c {
            ops.conv2d_bf16(
                cublas,
                in_ptr,
                reg.va(&format!("{prefix}.conv_shortcut.weight"))?,
                Some(reg.va(&format!("{prefix}.conv_shortcut.bias"))?),
                scratch.h1.ptr(),
                batch,
                in_c,
                h,
                w,
                out_c,
                1,
                1,
                0,
                1,
                &scratch.im2col_buf,
                &scratch.conv_out_buf,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.add_residual_bf16(out_ptr, scratch.h1.ptr(), scratch.h2.ptr(), batch * out_c * hw, stream)?;
        } else {
            ops.add_residual_bf16(out_ptr, in_ptr, scratch.h2.ptr(), batch * out_c * hw, stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_unet_transformer(
        prefix: &str,
        channels: usize,
        num_layers: usize,
        h: usize,
        w: usize,
        cfg: &SdxlConfig,
        reg: &SdxlWeightRegion,
        scratch: &SdxlScratch,
        cublas: &CublasLt,
        ops: &StrassenConvVaeOps,
        batch: usize,
        text_tokens: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let hw = h * w;
        let rows = batch * hw;
        let heads = cfg.num_heads_for(channels as u64);
        let hd = cfg.head_dim as usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let cross_dim = cfg.cross_attention_dim as usize;
        let ff_inner = channels * 4;

        // 1. GroupNorm (no SiLU, eps=1e-6) -> NCHW to NHWC -> proj_in -> attn_x.
        ops.group_norm_bf16(
            scratch.cur.ptr(),
            Some(reg.va(&format!("{prefix}.norm.weight"))?),
            Some(reg.va(&format!("{prefix}.norm.bias"))?),
            scratch.h1.ptr(),
            batch,
            channels,
            hw,
            cfg.norm_num_groups,
            SDXL_ATTN_GROUP_NORM_EPS,
            false,
            stream,
        )?;
        ops.nchw_to_nhwc_bf16(scratch.h1.ptr(), scratch.attn_norm.ptr(), batch, channels, hw, stream)?;
        ops.linear_bias_bf16(
            cublas,
            scratch.attn_norm.ptr(),
            reg.va(&format!("{prefix}.proj_in.weight"))?,
            Some(reg.va(&format!("{prefix}.proj_in.bias"))?),
            scratch.attn_x.ptr(),
            rows,
            channels,
            channels,
            &scratch.cublas_ws,
            stream,
        )?;

        // 2. Transformer blocks 0..num_layers.
        for tb in 0..num_layers {
            let p = format!("{prefix}.transformer_blocks.{tb}");

            // Self-Attention (attn1)
            ops.layer_norm_affine_bf16(
                scratch.attn_x.ptr(),
                Some(reg.va(&format!("{p}.norm1.weight"))?),
                Some(reg.va(&format!("{p}.norm1.bias"))?),
                scratch.attn_norm.ptr(),
                rows,
                channels,
                SDXL_LAYER_NORM_EPS,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.attn_norm.ptr(),
                reg.va(&format!("{p}.attn1.to_q.weight"))?,
                None,
                scratch.attn_q.ptr(),
                rows,
                channels,
                channels,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.attn_norm.ptr(),
                reg.va(&format!("{p}.attn1.to_k.weight"))?,
                None,
                scratch.attn_k.ptr(),
                rows,
                channels,
                channels,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.attn_norm.ptr(),
                reg.va(&format!("{p}.attn1.to_v.weight"))?,
                None,
                scratch.attn_v.ptr(),
                rows,
                channels,
                channels,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.flash_sdpa_bf16(
                scratch.attn_q.ptr(),
                scratch.attn_k.ptr(),
                scratch.attn_v.ptr(),
                scratch.attn_out.ptr(),
                batch,
                heads,
                hw,
                hw,
                hd,
                scale,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.attn_out.ptr(),
                reg.va(&format!("{p}.attn1.to_out.0.weight"))?,
                Some(reg.va(&format!("{p}.attn1.to_out.0.bias"))?),
                scratch.attn_norm.ptr(),
                rows,
                channels,
                channels,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.add_residual_bf16(
                scratch.attn_x.ptr(),
                scratch.attn_x.ptr(),
                scratch.attn_norm.ptr(),
                rows * channels,
                stream,
            )?;

            // Cross-Attention (attn2)
            ops.layer_norm_affine_bf16(
                scratch.attn_x.ptr(),
                Some(reg.va(&format!("{p}.norm2.weight"))?),
                Some(reg.va(&format!("{p}.norm2.bias"))?),
                scratch.attn_norm.ptr(),
                rows,
                channels,
                SDXL_LAYER_NORM_EPS,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.attn_norm.ptr(),
                reg.va(&format!("{p}.attn2.to_q.weight"))?,
                None,
                scratch.attn_q.ptr(),
                rows,
                channels,
                channels,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.prompt_embeds.ptr(),
                reg.va(&format!("{p}.attn2.to_k.weight"))?,
                None,
                scratch.attn_k.ptr(),
                batch * text_tokens,
                channels,
                cross_dim,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.prompt_embeds.ptr(),
                reg.va(&format!("{p}.attn2.to_v.weight"))?,
                None,
                scratch.attn_v.ptr(),
                batch * text_tokens,
                channels,
                cross_dim,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.flash_sdpa_bf16(
                scratch.attn_q.ptr(),
                scratch.attn_k.ptr(),
                scratch.attn_v.ptr(),
                scratch.attn_out.ptr(),
                batch,
                heads,
                hw,
                text_tokens,
                hd,
                scale,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.attn_out.ptr(),
                reg.va(&format!("{p}.attn2.to_out.0.weight"))?,
                Some(reg.va(&format!("{p}.attn2.to_out.0.bias"))?),
                scratch.attn_norm.ptr(),
                rows,
                channels,
                channels,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.add_residual_bf16(
                scratch.attn_x.ptr(),
                scratch.attn_x.ptr(),
                scratch.attn_norm.ptr(),
                rows * channels,
                stream,
            )?;

            // GEGLU FeedForward (ff)
            ops.layer_norm_affine_bf16(
                scratch.attn_x.ptr(),
                Some(reg.va(&format!("{p}.norm3.weight"))?),
                Some(reg.va(&format!("{p}.norm3.bias"))?),
                scratch.attn_norm.ptr(),
                rows,
                channels,
                SDXL_LAYER_NORM_EPS,
                stream,
            )?;
            ops.linear_bias_bf16(
                cublas,
                scratch.attn_norm.ptr(),
                reg.va(&format!("{p}.ff.net.0.proj.weight"))?,
                Some(reg.va(&format!("{p}.ff.net.0.proj.bias"))?),
                scratch.ff_proj.ptr(),
                rows,
                2 * ff_inner,
                channels,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.geglu_bf16(scratch.ff_proj.ptr(), scratch.ff_act.ptr(), rows, ff_inner, stream)?;
            ops.linear_bias_bf16(
                cublas,
                scratch.ff_act.ptr(),
                reg.va(&format!("{p}.ff.net.2.weight"))?,
                Some(reg.va(&format!("{p}.ff.net.2.bias"))?),
                scratch.attn_norm.ptr(),
                rows,
                channels,
                ff_inner,
                &scratch.cublas_ws,
                stream,
            )?;
            ops.add_residual_bf16(
                scratch.attn_x.ptr(),
                scratch.attn_x.ptr(),
                scratch.attn_norm.ptr(),
                rows * channels,
                stream,
            )?;
        }

        // 3. proj_out -> NHWC to NCHW -> add to residual `cur`.
        ops.linear_bias_bf16(
            cublas,
            scratch.attn_x.ptr(),
            reg.va(&format!("{prefix}.proj_out.weight"))?,
            Some(reg.va(&format!("{prefix}.proj_out.bias"))?),
            scratch.attn_norm.ptr(),
            rows,
            channels,
            channels,
            &scratch.cublas_ws,
            stream,
        )?;
        ops.nhwc_to_nchw_bf16(scratch.attn_norm.ptr(), scratch.h1.ptr(), batch, channels, hw, stream)?;
        ops.add_residual_bf16(
            scratch.cur.ptr(),
            scratch.cur.ptr(),
            scratch.h1.ptr(),
            batch * channels * hw,
            stream,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_stage(
        stage: SdxlStageKind,
        cfg: &SdxlConfig,
        reg: &SdxlWeightRegion,
        scratch: &SdxlScratch,
        cublas: &CublasLt,
        ops: &StrassenConvVaeOps,
        batch: usize,
        h0: usize,
        w0: usize,
        h1: usize,
        w1: usize,
        h2: usize,
        w2: usize,
        text_tokens: usize,
        stream: StreamHandle,
    ) -> Result<()> {
        let [c0, c1, c2] = [
            cfg.block_out_channels[0] as usize,
            cfg.block_out_channels[1] as usize,
            cfg.block_out_channels[2] as usize,
        ];
        let l1 = cfg.transformer_layers_per_block[1];
        let l2 = cfg.transformer_layers_per_block[2];
        let lmid = cfg.mid_block_transformer_layers;

        // Copy `cur` into `skips[idx]` via scale(1.0) so it captures cleanly inside CUgraphExec!
        let save_skip = |idx: usize, elems: usize| -> Result<()> {
            ops.scale_bf16(scratch.cur.ptr(), scratch.skips[idx].ptr(), 1.0, elems, stream)
        };

        let concat_and_resnet = |prefix: &str,
                                 cur_c: usize,
                                 skip_idx: usize,
                                 skip_c: usize,
                                 out_c: usize,
                                 h: usize,
                                 w: usize|
         -> Result<()> {
            ops.channel_concat_bf16(
                scratch.cur.ptr(),
                scratch.skips[skip_idx].ptr(),
                scratch.h3.ptr(),
                batch,
                cur_c,
                skip_c,
                h * w,
                stream,
            )?;
            record_unet_resnet(
                prefix,
                cur_c + skip_c,
                out_c,
                h,
                w,
                scratch.h3.ptr(),
                scratch.cur.ptr(),
                cfg,
                reg,
                scratch,
                cublas,
                ops,
                batch,
                stream,
            )
        };

        match stage {
            SdxlStageKind::Down0Conv => {
                record_unet_resnet(
                    "down_blocks.0.resnets.0", c0, c0, h0, w0,
                    scratch.cur.ptr(), scratch.cur.ptr(), cfg, reg, scratch, cublas, ops, batch, stream,
                )?;
                save_skip(1, batch * c0 * h0 * w0)?;
                record_unet_resnet(
                    "down_blocks.0.resnets.1", c0, c0, h0, w0,
                    scratch.cur.ptr(), scratch.cur.ptr(), cfg, reg, scratch, cublas, ops, batch, stream,
                )?;
                save_skip(2, batch * c0 * h0 * w0)?;
                ops.conv2d_bf16(
                    cublas, scratch.cur.ptr(),
                    reg.va("down_blocks.0.downsamplers.0.conv.weight")?,
                    Some(reg.va("down_blocks.0.downsamplers.0.conv.bias")?),
                    scratch.h3.ptr(), batch, c0, h0, w0, c0, 3, 3, 1, 2,
                    &scratch.im2col_buf, &scratch.conv_out_buf, &scratch.cublas_ws, stream,
                )?;
                ops.scale_bf16(scratch.h3.ptr(), scratch.cur.ptr(), 1.0, batch * c0 * h1 * w1, stream)?;
                save_skip(3, batch * c0 * h1 * w1)?;
            }
            SdxlStageKind::Down1Stage0 => {
                record_unet_resnet(
                    "down_blocks.1.resnets.0", c0, c1, h1, w1,
                    scratch.cur.ptr(), scratch.h3.ptr(), cfg, reg, scratch, cublas, ops, batch, stream,
                )?;
                ops.scale_bf16(scratch.h3.ptr(), scratch.cur.ptr(), 1.0, batch * c1 * h1 * w1, stream)?;
                record_unet_transformer(
                    "down_blocks.1.attentions.0", c1, l1, h1, w1, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
                save_skip(4, batch * c1 * h1 * w1)?;
            }
            SdxlStageKind::Down1Stage1 => {
                record_unet_resnet(
                    "down_blocks.1.resnets.1", c1, c1, h1, w1,
                    scratch.cur.ptr(), scratch.cur.ptr(), cfg, reg, scratch, cublas, ops, batch, stream,
                )?;
                record_unet_transformer(
                    "down_blocks.1.attentions.1", c1, l1, h1, w1, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
                save_skip(5, batch * c1 * h1 * w1)?;
                ops.conv2d_bf16(
                    cublas, scratch.cur.ptr(),
                    reg.va("down_blocks.1.downsamplers.0.conv.weight")?,
                    Some(reg.va("down_blocks.1.downsamplers.0.conv.bias")?),
                    scratch.h3.ptr(), batch, c1, h1, w1, c1, 3, 3, 1, 2,
                    &scratch.im2col_buf, &scratch.conv_out_buf, &scratch.cublas_ws, stream,
                )?;
                ops.scale_bf16(scratch.h3.ptr(), scratch.cur.ptr(), 1.0, batch * c1 * h2 * w2, stream)?;
                save_skip(6, batch * c1 * h2 * w2)?;
            }
            SdxlStageKind::Down2Stage0 => {
                record_unet_resnet(
                    "down_blocks.2.resnets.0", c1, c2, h2, w2,
                    scratch.cur.ptr(), scratch.h3.ptr(), cfg, reg, scratch, cublas, ops, batch, stream,
                )?;
                ops.scale_bf16(scratch.h3.ptr(), scratch.cur.ptr(), 1.0, batch * c2 * h2 * w2, stream)?;
                record_unet_transformer(
                    "down_blocks.2.attentions.0", c2, l2, h2, w2, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
                save_skip(7, batch * c2 * h2 * w2)?;
            }
            SdxlStageKind::Down2Stage1 => {
                record_unet_resnet(
                    "down_blocks.2.resnets.1", c2, c2, h2, w2,
                    scratch.cur.ptr(), scratch.cur.ptr(), cfg, reg, scratch, cublas, ops, batch, stream,
                )?;
                record_unet_transformer(
                    "down_blocks.2.attentions.1", c2, l2, h2, w2, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
                save_skip(8, batch * c2 * h2 * w2)?;
            }
            SdxlStageKind::MidBlock => {
                record_unet_resnet(
                    "mid_block.resnets.0", c2, c2, h2, w2,
                    scratch.cur.ptr(), scratch.cur.ptr(), cfg, reg, scratch, cublas, ops, batch, stream,
                )?;
                record_unet_transformer(
                    "mid_block.attentions.0", c2, lmid, h2, w2, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
                record_unet_resnet(
                    "mid_block.resnets.1", c2, c2, h2, w2,
                    scratch.cur.ptr(), scratch.cur.ptr(), cfg, reg, scratch, cublas, ops, batch, stream,
                )?;
            }
            SdxlStageKind::Up0Stage0 => {
                concat_and_resnet("up_blocks.0.resnets.0", c2, 8, c2, c2, h2, w2)?;
                record_unet_transformer(
                    "up_blocks.0.attentions.0", c2, l2, h2, w2, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
            }
            SdxlStageKind::Up0Stage1 => {
                concat_and_resnet("up_blocks.0.resnets.1", c2, 7, c2, c2, h2, w2)?;
                record_unet_transformer(
                    "up_blocks.0.attentions.1", c2, l2, h2, w2, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
            }
            SdxlStageKind::Up0Stage2 => {
                concat_and_resnet("up_blocks.0.resnets.2", c2, 6, c1, c2, h2, w2)?;
                record_unet_transformer(
                    "up_blocks.0.attentions.2", c2, l2, h2, w2, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
                ops.upsample_nearest_2x_bf16(scratch.cur.ptr(), scratch.h3.ptr(), batch, c2, h2, w2, stream)?;
                ops.conv2d_bf16(
                    cublas, scratch.h3.ptr(),
                    reg.va("up_blocks.0.upsamplers.0.conv.weight")?,
                    Some(reg.va("up_blocks.0.upsamplers.0.conv.bias")?),
                    scratch.cur.ptr(), batch, c2, h1, w1, c2, 3, 3, 1, 1,
                    &scratch.im2col_buf, &scratch.conv_out_buf, &scratch.cublas_ws, stream,
                )?;
            }
            SdxlStageKind::Up1Stage0 => {
                concat_and_resnet("up_blocks.1.resnets.0", c2, 5, c1, c1, h1, w1)?;
                record_unet_transformer(
                    "up_blocks.1.attentions.0", c1, l1, h1, w1, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
            }
            SdxlStageKind::Up1Stage1 => {
                concat_and_resnet("up_blocks.1.resnets.1", c1, 4, c1, c1, h1, w1)?;
                record_unet_transformer(
                    "up_blocks.1.attentions.1", c1, l1, h1, w1, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
            }
            SdxlStageKind::Up1Stage2 => {
                concat_and_resnet("up_blocks.1.resnets.2", c1, 3, c0, c1, h1, w1)?;
                record_unet_transformer(
                    "up_blocks.1.attentions.2", c1, l1, h1, w1, cfg, reg, scratch, cublas, ops, batch, text_tokens, stream,
                )?;
                ops.upsample_nearest_2x_bf16(scratch.cur.ptr(), scratch.h3.ptr(), batch, c1, h1, w1, stream)?;
                ops.conv2d_bf16(
                    cublas, scratch.h3.ptr(),
                    reg.va("up_blocks.1.upsamplers.0.conv.weight")?,
                    Some(reg.va("up_blocks.1.upsamplers.0.conv.bias")?),
                    scratch.cur.ptr(), batch, c1, h0, w0, c1, 3, 3, 1, 1,
                    &scratch.im2col_buf, &scratch.conv_out_buf, &scratch.cublas_ws, stream,
                )?;
            }
            SdxlStageKind::Up2Conv => {
                concat_and_resnet("up_blocks.2.resnets.0", c1, 2, c0, c0, h0, w0)?;
                concat_and_resnet("up_blocks.2.resnets.1", c0, 1, c0, c0, h0, w0)?;
                concat_and_resnet("up_blocks.2.resnets.2", c0, 0, c0, c0, h0, w0)?;
            }
        }
        Ok(())
    }

    // ========================================================================
    // Input loading & deterministic synthetic initialization
    // ========================================================================

    type SdxlInputs = (Vec<f32>, Vec<f32>, Vec<f32>, [f32; 6]);

    fn load_or_generate_inputs(
        config: &SdxlBenchConfig,
        model_cfg: &SdxlConfig,
        batch: usize,
        h0: usize,
        w0: usize,
        text_tokens: usize,
    ) -> Result<SdxlInputs> {
        let latent_elems = (model_cfg.in_channels as usize) * h0 * w0;
        let prompt_single = text_tokens * (model_cfg.cross_attention_dim as usize);
        let pooled_single = (model_cfg.add_embed_in_dim as usize)
            .saturating_sub(6 * model_cfg.addition_time_embed_dim);
        let default_tids = sdxl_time_ids(config.height, config.width);

        let Some(ref dir) = config.load_inputs else {
            let sched_cfg = if config.karras {
                SdxlSchedulerConfig::sdxl_karras()
            } else {
                SdxlSchedulerConfig::sdxl_base()
            };
            let sched = build_sdxl_schedule(&sched_cfg, config.steps);
            let latent = deterministic_f32_vec(
                config.seed ^ 0x5344_584c_0001,
                latent_elems,
                sched.init_noise_sigma as f32 * 0.5,
            );
            let prompt = deterministic_f32_vec(
                config.seed ^ 0x5344_584c_0002,
                batch * prompt_single,
                0.1,
            );
            let pooled = deterministic_f32_vec(
                config.seed ^ 0x5344_584c_0003,
                batch * pooled_single,
                0.1,
            );
            return Ok((latent, prompt, pooled, default_tids));
        };

        let latent = read_f32_bin(&dir.join("latent.bin"), latent_elems)?;
        let pos_prompt = read_f32_bin(&dir.join("prompt_embeds.bin"), prompt_single)?;
        let pos_pooled = read_f32_bin(&dir.join("pooled_embeds.bin"), pooled_single)?;

        let (prompt, pooled) = if batch == 2 {
            let neg_p_path = dir.join("neg_prompt_embeds.bin");
            let neg_pool_path = dir.join("neg_pooled_embeds.bin");
            let neg_prompt = if neg_p_path.exists() {
                read_f32_bin(&neg_p_path, prompt_single)?
            } else {
                vec![0.0_f32; prompt_single]
            };
            let neg_pooled = if neg_pool_path.exists() {
                read_f32_bin(&neg_pool_path, pooled_single)?
            } else {
                vec![0.0_f32; pooled_single]
            };
            let mut p = Vec::with_capacity(2 * prompt_single);
            p.extend_from_slice(&neg_prompt);
            p.extend_from_slice(&pos_prompt);
            let mut pl = Vec::with_capacity(2 * pooled_single);
            pl.extend_from_slice(&neg_pooled);
            pl.extend_from_slice(&pos_pooled);
            (p, pl)
        } else {
            (pos_prompt, pos_pooled)
        };

        let tids_path = dir.join("time_ids.bin");
        let tids = if tids_path.exists() {
            let v = read_f32_bin(&tids_path, 6)?;
            [v[0], v[1], v[2], v[3], v[4], v[5]]
        } else {
            default_tids
        };

        Ok((latent, prompt, pooled, tids))
    }

    fn read_f32_bin(path: &Path, expected_elems: usize) -> Result<Vec<f32>> {
        let raw = std::fs::read(path)?;
        let expected_bytes = expected_elems * 4;
        if raw.len() != expected_bytes {
            return Err(SdxlError::Config(format!(
                "{}: expected {} bytes ({} f32s), got {} bytes",
                path.display(),
                expected_bytes,
                expected_elems,
                raw.len()
            )));
        }
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        out
    }

    fn deterministic_f32_vec(seed: u64, count: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(count);
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for _ in 0..count {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let s = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let unit = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
            out.push(unit * scale);
        }
        out
    }
}
