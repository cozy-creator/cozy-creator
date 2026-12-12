//! End-to-end zero-Python Rust SDXL UNet + shared Conv2d `AutoencoderKL` / `AutoencoderKLFlux2`
//! GPU runner built cleanly on `strassen::v1` (`#![forbid(unsafe_code)]`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use strassen::v1::adapter::QuantPolicy;

use crate::options::sdxl_unet_default_quant_policy;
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
    pub quant_policy: QuantPolicy,
    pub vram_limit_bytes: Option<u64>,
    pub use_vmm: bool,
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
            quant_policy: sdxl_unet_default_quant_policy(),
            vram_limit_bytes: None,
            use_vmm: true,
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
    pub use_vmm: bool,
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

#[cfg(any(feature = "cuda", feature = "metal"))]
pub mod gpu {
    //! Live GPU (CUDA or Apple Silicon Metal) SDXL UNet + Conv2d VAE runner powered 100% by `strassen::v1`.

    use std::fs::File;
    use std::io::Write;
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    use tensorfs::store::Checkpoint;

    use strassen::ctx::StepCtx;
    use strassen::engine::{Engine, EngineConfig};
    use strassen::kernels::QuantLane;
    use strassen::tensor::{read_peak_host_rss_bytes, summarize_bf16_latent};
    use strassen::v1::graph::StepGraph;
    use strassen::v1::weights::WeightLoader;

    use super::{SdxlBenchConfig, SdxlBenchReport};
    use crate::png::write_image_rgb;
    use crate::scheduler::{
        SdxlSchedulerConfig, build_sdxl_schedule, sdxl_pack_add_embedding_input_bf16, sdxl_time_ids,
    };
    use crate::vae::VaeConfig;
    use crate::vae::gpu::AutoencoderKlGpuDecoder;
    use crate::{
        Result, SDXL_LATENT_SCALE, SdxlConfig, SdxlError, SdxlModel, SdxlStepState, SdxlUnet,
        deterministic_f32_vec,
    };

    /// Final output of an SDXL GPU generation run (optional RGB pixels + telemetry + cancel flag).
    #[derive(Debug, Clone)]
    pub struct SdxlGenerateOutput {
        pub rgb: Option<Vec<u8>>,
        pub cancelled: bool,
        pub report: SdxlBenchReport,
    }

    struct LoadedUnet {
        ctx: StepCtx,
        unet: SdxlUnet,
        state: SdxlStepState,
        graph: StepGraph,
    }

    /// End-to-end zero-Python SDXL UNet + VAE GPU runner on `strassen::v1`.
    pub struct SdxlGpuRunner {
        engine: Arc<Engine>,
        loaded: Option<LoadedUnet>,
        checkpoint: Option<Arc<Checkpoint>>,
        width: u32,
        height: u32,
        initial_upload_ms: f64,
        synthetic: bool,
        use_graphs: bool,
    }

    impl SdxlGpuRunner {
        pub fn build(config: &SdxlBenchConfig) -> Result<Self> {
            Self::build_with_checkpoint(None, config)
        }

        pub fn build_with_checkpoint(
            preopened_checkpoint: Option<Arc<Checkpoint>>,
            config: &SdxlBenchConfig,
        ) -> Result<Self> {
            let mult = SDXL_LATENT_SCALE * 4;
            if config.width == 0
                || config.height == 0
                || !config.width.is_multiple_of(mult)
                || !config.height.is_multiple_of(mult)
            {
                return Err(SdxlError::Config(format!(
                    "SDXL width ({}) and height ({}) must be non-zero multiples of {mult}",
                    config.width, config.height
                )));
            }
            if preopened_checkpoint.is_none() && !config.synthetic && config.store_path.is_none() {
                return Err(SdxlError::Config(
                    "specify either `--store <CHECKPOINT>` or `--synthetic`".into(),
                ));
            }

            let t0 = Instant::now();
            let mut ecfg = EngineConfig::new()
                .with_device(config.device)
                .with_vmm_streaming(config.use_vmm);
            if !config.sidecar_path.as_os_str().is_empty() {
                ecfg = ecfg.with_sidecar_path(&config.sidecar_path);
            }
            if let Some(lim) = config.vram_limit_bytes {
                ecfg = ecfg.with_vram_budget_bytes(lim);
            }
            let engine = build_gpu_engine(ecfg)?;

            let (checkpoint, model_cfg, loader) = if let Some(ck) = preopened_checkpoint {
                let mc = SdxlConfig::from_component(ck.component("unet")?)?;
                let l = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&ck),
                    "unet",
                    config.quant_policy.clone(),
                )
                .map_err(|e| SdxlError::Weights(e.to_string()))?;
                (Some(ck), mc, l)
            } else if let Some(ref store_path) = config.store_path {
                let ck = Arc::new(Checkpoint::folder(store_path, None)?);
                let mc = SdxlConfig::from_component(ck.component("unet")?)?;
                let l = WeightLoader::from_checkpoint_live(
                    Arc::clone(&engine),
                    Arc::clone(&ck),
                    "unet",
                    config.quant_policy.clone(),
                )
                .map_err(|e| SdxlError::Weights(e.to_string()))?;
                (Some(ck), mc, l)
            } else {
                let mc = SdxlConfig::base_1_0();
                let synthetic_lane =
                    config.quant_policy.resolve_lane("unet", QuantLane::Bf16, engine.arch());
                let l = WeightLoader::synthetic_on(Arc::clone(&engine), synthetic_lane, config.seed);
                (None, mc, l)
            };

            let batch = if config.guidance > 1.0 { 2usize } else { 1usize };
            let (h0, w0) = (
                (config.height / SDXL_LATENT_SCALE) as usize,
                (config.width / SDXL_LATENT_SCALE) as usize,
            );
            let text_tokens = config.text_tokens.max(1) as usize;
            let act_est = SdxlModel::new(model_cfg.clone())
                .estimate_activation_bytes_for(config.width, config.height, batch as u32);
            let loader = loader.with_vram_budget(engine.vram_budget_bytes(), act_est);
            let unet = SdxlUnet::load(model_cfg.clone(), &loader)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024 * 1024)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?
                .with_quant_policy(config.quant_policy.clone());
            let mut state = SdxlStepState::allocate(&ctx, &model_cfg, batch, h0, w0, text_tokens)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let (latent_f32, prompt_f32, pooled_f32, time_ids) =
                load_or_generate_inputs(config, &model_cfg, batch, h0, w0, text_tokens)?;
            ctx.upload_f32_as_bf16_into(&mut state.latent_x, &latent_f32)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;
            ctx.upload_f32_as_bf16_into(&mut state.prompt_embeds, &prompt_f32)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let pooled_dim = (model_cfg.add_embed_in_dim as usize)
                .saturating_sub(6 * model_cfg.addition_time_embed_dim);
            let mut add_bytes = Vec::with_capacity(batch * (model_cfg.add_embed_in_dim as usize) * 2);
            for b in 0..batch {
                add_bytes.extend_from_slice(&sdxl_pack_add_embedding_input_bf16(
                    &pooled_f32[b * pooled_dim..(b + 1) * pooled_dim],
                    time_ids,
                    model_cfg.addition_time_embed_dim,
                ));
            }
            ctx.upload_bf16_into(&mut state.add_emb_in, &add_bytes)
                .map_err(|e| SdxlError::Cuda(e.to_string()))?;

            let is_synthetic = checkpoint.is_none();
            let use_graphs = config.use_graphs && engine.is_cuda();
            Ok(Self {
                engine,
                loaded: Some(LoadedUnet {
                    ctx,
                    unet,
                    state,
                    graph: StepGraph::new(use_graphs),
                }),
                checkpoint,
                width: config.width,
                height: config.height,
                initial_upload_ms: t0.elapsed().as_secs_f64() * 1000.0,
                synthetic: is_synthetic,
                use_graphs,
            })
        }

        pub fn run_benchmark(&mut self, config: &SdxlBenchConfig) -> Result<SdxlBenchReport> {
            self.run_with_progress(config, None, None, |_, _, _| Ok(true), || Ok(()))
                .map(|out| out.report)
        }

        pub fn run_with_progress(
            &mut self,
            config: &SdxlBenchConfig,
            vae_checkpoint: Option<Arc<Checkpoint>>,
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
            let mut per_step_ms = Vec::with_capacity(total_steps);
            let mut peak_vram_bytes = 0u64;
            let mut cancelled = false;

            {
                let _plan_guard = self.engine.denoise_plan_guard();
                let loaded = self.loaded.as_mut().ok_or_else(|| {
                    SdxlError::Cuda("SDXL UNet state was already released for VAE decode".into())
                })?;
                for (step_idx, &t_val) in sched.timesteps.iter().enumerate() {
                    if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                        cancelled = true;
                        break;
                    }
                    let step_t0 = Instant::now();
                    loaded
                        .unet
                        .denoise_step(
                            &mut loaded.ctx,
                            &mut loaded.state,
                            Some(&mut loaded.graph),
                            t_val,
                            sched.sigmas[step_idx],
                            sched.sigmas[step_idx + 1],
                            config.guidance,
                        )
                        .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                    self.engine
                        .sync_compute()
                        .map_err(|e| SdxlError::Cuda(e.to_string()))?;
                    let this_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                    per_step_ms.push(this_ms);
                    if let Some((used, _)) = self.engine.mem_info() {
                        peak_vram_bytes = peak_vram_bytes.max(used);
                    }
                    if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire))
                        || !on_step(step_idx + 1, total_steps, this_ms)?
                    {
                        cancelled = true;
                        break;
                    }
                }
            }

            let raw_latent = {
                let loaded = self.loaded.as_ref().ok_or_else(|| {
                    SdxlError::Cuda("SDXL UNet state missing".into())
                })?;
                loaded
                    .ctx
                    .to_host_bytes(&loaded.state.latent_x)
                    .map_err(|e| SdxlError::Cuda(e.to_string()))?
            };
            let (latent_f32, latent_stats) = summarize_bf16_latent(&raw_latent);
            let vmm = self.engine.vmm_telemetry();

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

            let (mut vae_decode_ms, mut vae_disk_bytes, mut vae_h2d_bytes) = (0.0, 0u64, 0u64);
            let (mut output_image_path, mut pixel_stats, mut rgb_out) = (None, None, None);

            if !cancelled && cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                cancelled = true;
            }
            if !cancelled && (!config.skip_vae || config.out_image.is_some()) {
                on_decode_start()?;
                // Drop UNet state (including its StepCtx scratch slab), clear all UNet weight
                // regions/graphs on the Engine, and reclaim driver room before VAE decode so
                // 6 GiB GPUs stay strictly < 6 GiB.
                self.engine.sync_compute().map_err(|e| SdxlError::Cuda(e.to_string()))?;
                self.engine.sync_copy().map_err(|e| SdxlError::Cuda(e.to_string()))?;
                self.loaded = None;
                self.engine.clear_weight_regions();
                self.engine.reclaim_driver_room();

                let vae_decoder = if let Some(vck) = vae_checkpoint {
                    AutoencoderKlGpuDecoder::from_checkpoint(Arc::clone(&self.engine), vck)?
                } else if let Some(ref vae_path) = config.vae_store_path {
                    let vck = Arc::new(Checkpoint::folder(vae_path, None)?);
                    AutoencoderKlGpuDecoder::from_checkpoint(Arc::clone(&self.engine), vck)?
                } else if let Some(ref ck) = self.checkpoint {
                    if ck.header().component("vae").is_some() {
                        AutoencoderKlGpuDecoder::from_checkpoint(
                            Arc::clone(&self.engine),
                            Arc::clone(ck),
                        )?
                    } else {
                        return Err(SdxlError::Weights(
                            "SDXL checkpoint is missing required `vae` component and no companion VAE checkpoint was provided".into(),
                        ));
                    }
                } else {
                    AutoencoderKlGpuDecoder::synthetic(
                        Arc::clone(&self.engine),
                        VaeConfig::sdxl(),
                        config.seed,
                    )?
                };
                let (rgb, vrep) = vae_decoder.decode_host_f32(&latent_f32, self.width, self.height)?;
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
                per_step_ms[1..].iter().sum::<f64>() / (per_step_ms.len() - 1) as f64
            } else {
                step0_ms
            };
            let h2d_bytes_moved = vmm.map_or(0, |t| t.h2d_bytes_moved.max(t.filled_bytes)) + vae_h2d_bytes;
            let h2d_bytes_per_step = if !per_step_ms.is_empty() {
                h2d_bytes_moved as f64 / per_step_ms.len() as f64
            } else {
                0.0
            };
            let non_finite_count =
                latent_stats.non_finite + pixel_stats.as_ref().map_or(0, |ps| ps.non_finite);

            Ok(SdxlGenerateOutput {
                rgb: rgb_out,
                cancelled,
                report: SdxlBenchReport {
                    variant: "sdxl-base-1.0".into(),
                    sm_code: self.engine.arch().sm_code(),
                    synthetic_weights: self.synthetic,
                    use_vmm: self.engine.use_vmm_streaming(),
                    use_graphs: self.use_graphs,
                    width: self.width,
                    height: self.height,
                    steps: per_step_ms.len(),
                    guidance: config.guidance,
                    process_init_ms: config.process_init_ms,
                    disk_load_ms: 0.0,
                    disk_bytes_read: vae_disk_bytes,
                    disk_gbps: 0.0,
                    initial_upload_ms: self.initial_upload_ms,
                    graph_capture_ms: 0.0,
                    per_step_ms,
                    step0_ms,
                    steady_step_ms,
                    vae_decode_ms,
                    h2d_bytes_moved,
                    h2d_bytes_per_step,
                    evictions: vmm.map_or(0, |t| t.evictions),
                    prefetch_stall_ms: 0.0,
                    peak_vram_bytes,
                    peak_vram_gib: peak_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    peak_host_rss_bytes: read_peak_host_rss_bytes(),
                    non_finite_count,
                    latent_l2_norm: latent_stats.l2_norm,
                    dumped_latent_path,
                    output_image_path,
                    pixel_stats,
                },
            })
        }
    }

    fn build_gpu_engine(ecfg: EngineConfig) -> Result<Arc<Engine>> {
        #[cfg(feature = "cuda")]
        {
            Engine::cuda(ecfg).map_err(|e| SdxlError::Cuda(e.to_string()))
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            Engine::metal(ecfg).map_err(|e| SdxlError::Cuda(e.to_string()))
        }
    }

    /// Run standalone `--decode-only` GPU Conv2d VAE decode (SDXL `z=4` & FLUX.2 `z=32`).
    pub fn run_decode_only(config: &SdxlBenchConfig) -> Result<SdxlBenchReport> {
        let mut ecfg = EngineConfig::new()
            .with_device(config.device)
            .with_vmm_streaming(false);
        if !config.sidecar_path.as_os_str().is_empty() {
            ecfg = ecfg.with_sidecar_path(&config.sidecar_path);
        }
        let engine = build_gpu_engine(ecfg)?;
        let store = config.vae_store_path.as_ref().or(config.store_path.as_ref());
        let decoder = if let Some(path) = store {
            let ck = Arc::new(Checkpoint::folder(path, None)?);
            AutoencoderKlGpuDecoder::from_checkpoint(Arc::clone(&engine), ck)?
        } else {
            let vcfg = match config.vae_variant {
                crate::vae::VaeVariant::Sdxl => VaeConfig::sdxl(),
                crate::vae::VaeVariant::Flux2 => VaeConfig::flux2(),
            };
            AutoencoderKlGpuDecoder::synthetic(Arc::clone(&engine), vcfg, config.seed)?
        };

        let scale = decoder.model.config.spatial_scale_factor();
        let expected_elems = (decoder.model.config.latent_channels as usize)
            * ((config.height / scale) as usize)
            * ((config.width / scale) as usize);
        let latent_f32 = if let Some(ref inp) = config.load_inputs {
            let path = if inp.is_dir() { inp.join("latent.bin") } else { inp.clone() };
            read_f32_bin(&path, expected_elems)?
        } else {
            deterministic_f32_vec(config.seed ^ 0x5641_454c_4154, expected_elems, 0.5)
        };
        let l2 = latent_f32.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let (rgb, vrep) = decoder.decode_host_f32(&latent_f32, config.width, config.height)?;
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
            sm_code: engine.arch().sm_code(),
            synthetic_weights: store.is_none(),
            use_vmm: false,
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
            return Ok((
                deterministic_f32_vec(config.seed ^ 0x5344_584c_0001, latent_elems, sched.init_noise_sigma as f32 * 0.5),
                deterministic_f32_vec(config.seed ^ 0x5344_584c_0002, batch * prompt_single, 0.1),
                deterministic_f32_vec(config.seed ^ 0x5344_584c_0003, batch * pooled_single, 0.1),
                default_tids,
            ));
        };

        let latent = read_f32_bin(&dir.join("latent.bin"), latent_elems)?;
        let pos_prompt = read_f32_bin(&dir.join("prompt_embeds.bin"), prompt_single)?;
        let pos_pooled = read_f32_bin(&dir.join("pooled_embeds.bin"), pooled_single)?;
        let (prompt, pooled) = if batch == 2 {
            let neg_p = if dir.join("neg_prompt_embeds.bin").exists() {
                read_f32_bin(&dir.join("neg_prompt_embeds.bin"), prompt_single)?
            } else {
                vec![0.0; prompt_single]
            };
            let neg_pl = if dir.join("neg_pooled_embeds.bin").exists() {
                read_f32_bin(&dir.join("neg_pooled_embeds.bin"), pooled_single)?
            } else {
                vec![0.0; pooled_single]
            };
            ([neg_p, pos_prompt].concat(), [neg_pl, pos_pooled].concat())
        } else {
            (pos_prompt, pos_pooled)
        };
        let tids = if dir.join("time_ids.bin").exists() {
            let v = read_f32_bin(&dir.join("time_ids.bin"), 6)?;
            [v[0], v[1], v[2], v[3], v[4], v[5]]
        } else {
            default_tids
        };
        Ok((latent, prompt, pooled, tids))
    }

    fn read_f32_bin(path: &Path, expected_elems: usize) -> Result<Vec<f32>> {
        let raw = std::fs::read(path)?;
        if raw.len() != expected_elems * 4 {
            return Err(SdxlError::Config(format!(
                "{}: expected {} bytes ({expected_elems} f32s), got {} bytes",
                path.display(),
                expected_elems * 4,
                raw.len()
            )));
        }
        Ok(raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
    }
}
