//! End-to-end Ideogram 4.6 dev denoising, `(ph, pw, C=32)` patchification/unpatchification with
//! hardcoded `LATENT_SHIFT`/`LATENT_SCALE`, shared `Flux2Vae` integration, 12-step CFG-free
//! logit-normal Euler loop (`V4_6_TURBO_12`), and optional pixel-space `diff_snapback`, authored
//! cleanly on `strassen::author` + `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, RwLock};

use strassen::DType;
use strassen::adapter::LoraSet;
use strassen::author::{
    AuthorError, MemoryWeightResolver, decode_f32_slice, encode_f32_slice,
};
use strassen::ctx::StepCtx;
use strassen::diffusion::{bf16_bits_to_f32, f32_to_bf16_bits};
use strassen::engine::Engine;
use strassen::exec::{
    CudaExecBackend, ExecBackend, ExecError, ExecOutput, HardwareBudget, LiveBackendConfig,
    OpGraph, PlanError, PlanLadder, ResidencyMode, ValId, WeightByteSource, compile_plan_ladder,
};
use strassen::yield_gate::StepYieldGate;
use strassen::{Error, Result};
use strassen_components::vae::autoencoder_kl::{
    DecodedFlux2Image, Flux2Vae, VaeTileConfig, flux2_unpatchify_bn_f32,
};
use strassen_media::image::{RgbImage, encode_png_rgba_auto};
use tensorfs::sha256::hex_digest;
use tensorfs::store::Checkpoint;

use crate::config::{
    IDEOGRAM46_DEFAULT_ALPHA, IDEOGRAM46_DEFAULT_MU, IDEOGRAM46_DEFAULT_STD,
    IDEOGRAM46_DEFAULT_STEPS, IDEOGRAM46_LATENT_SCALE, IDEOGRAM46_LATENT_SHIFT,
    IDEOGRAM46_MAX_REFERENCE_TOKENS, IDEOGRAM46_PATCH_SIZE, IDEOGRAM46_PIXEL_STRIDE,
    IDEOGRAM46_REF_IN_CHANNELS, IDEOGRAM46_REF_PATCH_SIZE, IDEOGRAM46_VAE_CHANNELS,
    Ideogram46Config, check_image_size, snap_reference_size, snapped_reference_tokens,
    v4_6_turbo_12_timesteps,
};
use crate::dit::{
    Ideogram46IndicatorBytes, build_ideogram46_checkpoint_source,
    build_synthetic_ideogram46_source, compute_ideogram46_indicators_from_source,
    execute_plan_with_stepdown, ideogram46_encode_mrope_cos_sin_f32,
    ideogram46_sequence_position_ids, ideogram46_sinusoidal_embedding_bytes,
    record_ideogram46_conditioning_graph, record_ideogram46_step_graph,
};
use crate::snapback::{SnapbackParams, diff_snapback};

const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Optional Flux2 VAE BatchNorm statistics carried by a shared [`Flux2Vae`] instance so Ideogram
/// 4.6 can reuse `SharedFlux2VaeCache` with exact `(ph, pw, C)` <-> `(C, ph, pw)` conversion.
#[derive(Debug, Clone, Default)]
pub struct Ideogram46Flux2VaeBnStats {
    pub bn_mean: Option<Vec<f32>>,
    pub bn_var: Option<Vec<f32>>,
    pub bn_eps: f32,
}

impl Ideogram46Flux2VaeBnStats {
    pub fn none() -> Self {
        Self {
            bn_mean: None,
            bn_var: None,
            bn_eps: 1e-4,
        }
    }
}

/// Denormalize Ideogram 4.6 output tokens `[grid_h * grid_w, 128]` (in `(ph=2, pw=2, C=32)` order)
/// with `IDEOGRAM46_LATENT_SHIFT` / `IDEOGRAM46_LATENT_SCALE` and unpatchify to raw Flux2 KL VAE
/// latent NCHW `[1, 32, grid_h * 2, grid_w * 2]`.
pub fn ideogram46_unpatchify_denorm_f32(
    tokens_f32: &[f32],
    grid_h: usize,
    grid_w: usize,
) -> Result<Vec<f32>> {
    let p = IDEOGRAM46_PATCH_SIZE;
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let packed_c = p * p * c_ae; // 128
    let expected = grid_h * grid_w * packed_c;
    if tokens_f32.len() != expected {
        return Err(Error::Config(format!(
            "ideogram46_unpatchify_denorm_f32 length {} != expected {expected} ([{grid_h}x{grid_w}, {packed_c}])",
            tokens_f32.len()
        )));
    }
    let h_lat = grid_h * p;
    let w_lat = grid_w * p;
    let mut nchw = vec![0.0_f32; c_ae * h_lat * w_lat];

    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok_base = (r * grid_w + col) * packed_c;
            for ph in 0..p {
                for pw in 0..p {
                    let slot_base = (ph * p + pw) * c_ae;
                    let y = r * p + ph;
                    let x = col * p + pw;
                    for c in 0..c_ae {
                        let slot = slot_base + c;
                        let val = tokens_f32[tok_base + slot] * IDEOGRAM46_LATENT_SCALE[slot]
                            + IDEOGRAM46_LATENT_SHIFT[slot];
                        nchw[(c * h_lat + y) * w_lat + x] = val;
                    }
                }
            }
        }
    }
    Ok(nchw)
}

/// Normalize raw Flux2 KL VAE posterior mean NCHW `[1, 32, latent_h, latent_w]` with tiled 2×2
/// `(ph, pw, C=32)` `LATENT_SHIFT`/`LATENT_SCALE`, then pack into 4×4 `(ph4, pw4, C=32)` reference
/// tokens `[grid_h * grid_w, 512]` where `grid_h = latent_h / 4`, `grid_w = latent_w / 4`.
pub fn ideogram46_patchify_ref_norm_f32(
    raw_nchw_f32: &[f32],
    latent_h: usize,
    latent_w: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let p_norm = IDEOGRAM46_PATCH_SIZE; // 2
    let p_ref = IDEOGRAM46_REF_PATCH_SIZE; // 4
    if latent_h == 0
        || latent_w == 0
        || !latent_h.is_multiple_of(p_ref)
        || !latent_w.is_multiple_of(p_ref)
    {
        return Err(Error::Config(format!(
            "ideogram46_patchify_ref_norm_f32 latent ({latent_h}x{latent_w}) must be positive multiples of {p_ref}"
        )));
    }
    let expected = c_ae * latent_h * latent_w;
    if raw_nchw_f32.len() != expected {
        return Err(Error::Config(format!(
            "ideogram46_patchify_ref_norm_f32 length {} != expected {expected} ([1, {c_ae}, {latent_h}, {latent_w}])",
            raw_nchw_f32.len()
        )));
    }

    let grid_h = latent_h / p_ref;
    let grid_w = latent_w / p_ref;
    let mut out = vec![0.0_f32; grid_h * grid_w * IDEOGRAM46_REF_IN_CHANNELS];

    for r in 0..grid_h {
        for col in 0..grid_w {
            let tok_base = (r * grid_w + col) * IDEOGRAM46_REF_IN_CHANNELS;
            for ph in 0..p_ref {
                let y = r * p_ref + ph;
                let ny = y % p_norm;
                for pw in 0..p_ref {
                    let x = col * p_ref + pw;
                    let nx = x % p_norm;
                    let norm_base = (ny * p_norm + nx) * c_ae;
                    let out_base = tok_base + (ph * p_ref + pw) * c_ae;
                    for c in 0..c_ae {
                        let raw = raw_nchw_f32[(c * latent_h + y) * latent_w + x];
                        let nslot = norm_base + c;
                        out[out_base + c] =
                            (raw - IDEOGRAM46_LATENT_SHIFT[nslot]) / IDEOGRAM46_LATENT_SCALE[nslot];
                    }
                }
            }
        }
    }

    Ok((out, grid_h, grid_w))
}

/// Convert Ideogram 4.6 denoised FP32 tokens (`(ph, pw, C)` order, `LATENT_SHIFT`/`LATENT_SCALE`)
/// into Flux2-packed BF16 tokens (`(C, ph, pw)` order, Flux2 BN) so [`Flux2Vae::decode_tokens_to_rgb8`]
/// decodes the exact raw Flux2 latent through the shared `SharedFlux2VaeCache`.
pub fn ideogram46_tokens_to_flux2_bf16(
    tokens_f32: &[f32],
    grid_h: usize,
    grid_w: usize,
    bn: &Ideogram46Flux2VaeBnStats,
) -> Result<Vec<u8>> {
    let p = IDEOGRAM46_PATCH_SIZE;
    let c_ae = IDEOGRAM46_VAE_CHANNELS;
    let packed_c = p * p * c_ae; // 128
    let num_tokens = grid_h * grid_w;
    let expected = num_tokens * packed_c;
    if tokens_f32.len() != expected {
        return Err(Error::Config(format!(
            "ideogram46_tokens_to_flux2_bf16 length {} != expected {expected} ([{grid_h}x{grid_w}, {packed_c}])",
            tokens_f32.len()
        )));
    }
    let bn_mean = bn.bn_mean.as_deref();
    if let Some(m) = bn_mean
        && m.len() != packed_c
    {
        return Err(Error::Config(format!(
            "ideogram46_tokens_to_flux2_bf16 bn_mean length {} != expected {packed_c}",
            m.len()
        )));
    }
    let bn_std: Option<[f32; 128]> = match bn.bn_var.as_deref() {
        Some(v) => {
            if v.len() != packed_c {
                return Err(Error::Config(format!(
                    "ideogram46_tokens_to_flux2_bf16 bn_var length {} != expected {packed_c}",
                    v.len()
                )));
            }
            Some(std::array::from_fn(|cp| (v[cp] + bn.bn_eps).sqrt()))
        }
        None => None,
    };

    let mut out = Vec::with_capacity(expected * 2);
    for tok in 0..num_tokens {
        let tok_base = tok * packed_c;
        for c in 0..c_ae {
            for ph in 0..p {
                for pw in 0..p {
                    let cp = (c << 2) | (ph << 1) | pw;
                    let slot = ((ph << 1) | pw) * c_ae + c;
                    let mut v = tokens_f32[tok_base + slot] * IDEOGRAM46_LATENT_SCALE[slot]
                        + IDEOGRAM46_LATENT_SHIFT[slot];
                    if let Some(mean) = bn_mean {
                        v -= mean[cp];
                    }
                    if let Some(ref stds) = bn_std {
                        v /= stds[cp];
                    }
                    out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// Convert Flux2-packed BF16 tokens returned by [`Flux2Vae::encode_rgb8_to_tokens`] back into raw
/// latent NCHW, then normalize with Ideogram 4.6's `(ph, pw, C)` `LATENT_SHIFT`/`LATENT_SCALE`
/// and pack into 4×4 reference tokens `[grid_h * grid_w, 512]`.
pub fn flux2_tokens_to_ideogram46_ref_f32(
    flux2_tokens_bf16: &[u8],
    rows_2x2: usize,
    cols_2x2: usize,
    bn: &Ideogram46Flux2VaeBnStats,
) -> Result<(Vec<f32>, usize, usize)> {
    let f32_tokens: Vec<f32> = flux2_tokens_bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b)))
        .collect();
    let raw_nchw = flux2_unpatchify_bn_f32(
        &f32_tokens,
        bn.bn_mean.as_deref(),
        bn.bn_var.as_deref(),
        rows_2x2,
        cols_2x2,
        IDEOGRAM46_VAE_CHANNELS,
        bn.bn_eps,
    );
    ideogram46_patchify_ref_norm_f32(&raw_nchw, rows_2x2 * 2, cols_2x2 * 2)
}

/// Zero-stretch cover-crop Catmull-Rom bicubic resize matching PIL `Image.Resampling.BICUBIC`.
pub fn resize_rgb8_bicubic(src: &RgbImage, dst_w: usize, dst_h: usize) -> RgbImage {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let src_f32: Vec<f32> = src.data.iter().map(|&b| f32::from(b) / 255.0).collect();
    let resized = strassen_media::resize::resize_cover_crop_bicubic_interleaved_f32(
        &src_f32, src.width, src.height, dst_w, dst_h, 3,
    )
    .expect("valid RGB8 dimensions for resize_rgb8_bicubic");
    let out: Vec<u8> = resized
        .into_iter()
        .map(|v| (v * 255.0).clamp(0.0, 255.0).round() as u8)
        .collect();
    RgbImage {
        width: dst_w,
        height: dst_h,
        data: out,
    }
}

/// Generation parameters for [`Ideogram46Pipeline::denoise`] / [`Ideogram46Pipeline::generate_rgb8`].
#[derive(Debug, Clone)]
pub struct Ideogram46GenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub mu: f64,
    pub std: f64,
    pub alpha: f64,
    pub seed: u64,
    /// Apply pixel-space `diff_snapback` when editing at the first reference image's exact size.
    pub snapback: bool,
    pub snapback_params: SnapbackParams,
}

impl Ideogram46GenerateParams {
    /// Default `V4_6_TURBO_12` preset (12 CFG-free steps, `mu=1.25, std=2.25, alpha=0.25`, `snapback=false`).
    pub fn turbo_12(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: IDEOGRAM46_DEFAULT_STEPS,
            mu: IDEOGRAM46_DEFAULT_MU,
            std: IDEOGRAM46_DEFAULT_STD,
            alpha: IDEOGRAM46_DEFAULT_ALPHA,
            seed,
            snapback: false,
            snapback_params: SnapbackParams::default(),
        }
    }
}

/// One encoded 4×4 reference image latent (`[grid_h * grid_w, 512]` BF16 tokens).
#[derive(Debug, Clone)]
pub struct Ideogram46ReferenceLatent {
    pub tokens_bf16: Vec<u8>,
    pub grid_h: usize,
    pub grid_w: usize,
}

/// Complete conditioning bundle passed to [`Ideogram46Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Ideogram46DenoiseConditioning {
    /// Qwen3-VL-8B 13-layer `GemmaInterleaved` text features (`[num_text, llm_features_dim]` BF16).
    pub llm_features_bf16: Vec<u8>,
    pub num_text_tokens: usize,
    pub llm_features_dim: usize,
    /// Optional encoded reference images (0..N, total tokens <= `20480`).
    pub reference_latents: Vec<Ideogram46ReferenceLatent>,
}

/// Output of [`Ideogram46Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Ideogram46DenoiseOutput {
    /// Denoised FP32 packed tokens `[grid_h * grid_w, in_channels]` in `(ph, pw, C)` order.
    pub latents_f32: Vec<f32>,
    pub grid_h: usize,
    pub grid_w: usize,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// Generated Ideogram 4.6 pixels, optionally encoded as a PNG.
#[derive(Debug, Clone)]
pub struct Ideogram46GenerateOutput {
    pub image: DecodedFlux2Image,
    /// Empty on cancellation or when the caller requested raw pixels.
    pub png_bytes: Vec<u8>,
    pub steps_executed: usize,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PlanKind {
    Conditioning,
    Step,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PlanCacheKey {
    kind: PlanKind,
    num_text: usize,
    num_ref: usize,
    num_img: usize,
    dtype: DType,
    usable_vram_bytes: u64,
    vram_cap_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CondCacheKey {
    lora_epoch: u64,
    dtype: DType,
    num_text: usize,
    ref_grids: Vec<(usize, usize)>,
    llm_sha256: String,
    ref_sha256: Option<String>,
}

/// End-to-end Ideogram 4.6 dev pipeline backed cleanly by `strassen::author::Net` +
/// `strassen::exec::CudaExecBackend` + `OomStepDownRunner`.
///
/// Field declaration order ensures `backend` and `vae` drop BEFORE `engine`.
pub struct Ideogram46Pipeline {
    config: Ideogram46Config,
    activation_dtype: DType,
    resolver: MemoryWeightResolver,
    indicators: Ideogram46IndicatorBytes,
    backend: CudaExecBackend,
    loras: Arc<RwLock<Arc<LoraSet>>>,
    lora_epoch: u64,
    plan_cache: HashMap<PlanCacheKey, (OpGraph, PlanLadder)>,
    cond_cache: Option<(CondCacheKey, Vec<u8>)>,
    vae: Option<Arc<Flux2Vae>>,
    vae_engine: Option<Arc<Engine>>,
    vae_bn_stats: Ideogram46Flux2VaeBnStats,
    tile_config: VaeTileConfig,
    hw_budget: HardwareBudget,
    plan_cache_hits: u64,
    plan_cache_misses: u64,
    last_residency_modes: Vec<ResidencyMode>,
    last_step_downs: usize,
    engine: Arc<Engine>,
}

impl Ideogram46Pipeline {
    #[allow(clippy::too_many_arguments)]
    pub fn from_source(
        engine: Arc<Engine>,
        config: Ideogram46Config,
        resolver: MemoryWeightResolver,
        source: Arc<dyn WeightByteSource>,
        loras: Arc<RwLock<Arc<LoraSet>>>,
        activation_dtype: DType,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let indicators = compute_ideogram46_indicators_from_source(
            source.as_ref(),
            &resolver,
            &config,
            activation_dtype,
        )?;
        let mut backend = CudaExecBackend::with_config(
            Arc::clone(&engine),
            LiveBackendConfig {
                enable_cuda_graphs: use_graphs && engine.is_cuda(),
                oom_limit_bytes: None,
            },
        );
        backend.bind_weight_source(source);
        Ok(Self {
            config,
            activation_dtype,
            resolver,
            indicators,
            backend,
            loras,
            lora_epoch: 0,
            plan_cache: HashMap::new(),
            cond_cache: None,
            vae: None,
            vae_engine: None,
            vae_bn_stats: Ideogram46Flux2VaeBnStats::none(),
            tile_config: VaeTileConfig::for_vram(hw_budget.effective_cap_bytes()),
            hw_budget,
            plan_cache_hits: 0,
            plan_cache_misses: 0,
            last_residency_modes: Vec::new(),
            last_step_downs: 0,
            engine,
        })
    }

    pub fn from_checkpoint(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        use_graphs: bool,
        hw_budget: HardwareBudget,
    ) -> Result<Self> {
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let (cfg, resolver, source) =
            build_ideogram46_checkpoint_source(checkpoint, "transformer", Arc::clone(&loras))?;
        Self::from_source(
            engine,
            cfg,
            resolver,
            source,
            loras,
            DType::Bf16,
            use_graphs,
            hw_budget,
        )
    }

    pub fn synthetic(
        engine: Arc<Engine>,
        config: Ideogram46Config,
        seed: u64,
        activation_dtype: DType,
        use_graphs: bool,
    ) -> Result<Self> {
        let loras = Arc::new(RwLock::new(LoraSet::empty_arc()));
        let (resolver, source) =
            build_synthetic_ideogram46_source(&config, seed, activation_dtype, Arc::clone(&loras))?;
        let hw_budget = default_hw_budget(&engine, None, None);
        Self::from_source(
            engine,
            config,
            resolver,
            source,
            loras,
            activation_dtype,
            use_graphs,
            hw_budget,
        )
    }

    pub fn with_vae(mut self, vae: Flux2Vae, bn_stats: Ideogram46Flux2VaeBnStats) -> Self {
        self.vae = Some(Arc::new(vae));
        self.vae_engine = None;
        self.vae_bn_stats = bn_stats;
        self
    }

    pub fn with_vae_bn_stats(mut self, bn_stats: Ideogram46Flux2VaeBnStats) -> Self {
        self.vae_bn_stats = bn_stats;
        self
    }

    pub fn with_shared_vae(
        mut self,
        vae: Arc<Flux2Vae>,
        vae_engine: Option<Arc<Engine>>,
        bn_stats: Ideogram46Flux2VaeBnStats,
    ) -> Self {
        self.vae = Some(vae);
        self.vae_engine = vae_engine;
        self.vae_bn_stats = bn_stats;
        self
    }

    pub fn set_shared_vae(&mut self, vae: Arc<Flux2Vae>, vae_engine: Option<Arc<Engine>>) {
        self.vae = Some(vae);
        self.vae_engine = vae_engine;
    }

    pub fn detach_shared_vae(&mut self) {
        self.vae = None;
        self.vae_engine = None;
    }

    pub fn with_tile_config(mut self, tile_config: VaeTileConfig) -> Self {
        self.tile_config = tile_config;
        self
    }

    pub fn with_hw_budget(mut self, hw_budget: HardwareBudget) -> Self {
        self.set_hw_budget(hw_budget);
        self
    }

    pub fn set_hw_budget(&mut self, hw_budget: HardwareBudget) {
        self.hw_budget = hw_budget;
        self.tile_config = VaeTileConfig::for_vram(hw_budget.effective_cap_bytes());
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.set_loras(loras);
        self
    }

    pub fn set_loras(&mut self, loras: Arc<LoraSet>) {
        let _ = self.engine.sync_compute();
        *self.loras.write().unwrap_or_else(|e| e.into_inner()) = loras;
        self.lora_epoch = self.lora_epoch.wrapping_add(1);
        self.cond_cache = None;
        self.backend.drain_and_release_ephemeral();
    }

    pub fn drain_ephemeral(&mut self) {
        let _ = self.engine.sync_compute();
        self.backend.drain_and_release_ephemeral();
        self.cond_cache = None;
    }

    #[inline] pub fn config(&self) -> &Ideogram46Config { &self.config }
    #[inline] pub fn activation_dtype(&self) -> DType { self.activation_dtype }
    #[inline] pub fn engine(&self) -> &Arc<Engine> { &self.engine }
    #[inline] pub fn vae(&self) -> Option<&Flux2Vae> { self.vae.as_deref() }
    #[inline] pub fn vae_arc(&self) -> Option<&Arc<Flux2Vae>> { self.vae.as_ref() }
    #[inline] pub fn vae_engine(&self) -> Option<&Arc<Engine>> { self.vae_engine.as_ref() }
    #[inline] pub fn vae_bn_stats(&self) -> &Ideogram46Flux2VaeBnStats { &self.vae_bn_stats }
    #[inline] pub fn set_vae_bn_stats(&mut self, bn: Ideogram46Flux2VaeBnStats) { self.vae_bn_stats = bn; }
    #[inline] pub fn has_vae(&self) -> bool { self.vae.is_some() }
    #[inline] pub fn backend(&self) -> &CudaExecBackend { &self.backend }
    #[inline] pub fn backend_mut(&mut self) -> &mut CudaExecBackend { &mut self.backend }
    #[inline] pub fn loras_handle(&self) -> &Arc<RwLock<Arc<LoraSet>>> { &self.loras }
    #[inline] pub fn cached_plan_count(&self) -> usize { self.plan_cache.len() }
    #[inline] pub fn plan_cache_hits(&self) -> u64 { self.plan_cache_hits }
    #[inline] pub fn plan_cache_misses(&self) -> u64 { self.plan_cache_misses }
    #[inline] pub fn last_residency_modes(&self) -> &[ResidencyMode] { &self.last_residency_modes }
    #[inline] pub fn last_step_downs(&self) -> usize { self.last_step_downs }

    /// Encode reference RGB images into 4×4 `(ph, pw, C=32)` normalized BF16 latent tokens
    /// (`[grid_h * grid_w, 512]` each) via the shared `Flux2Vae`.
    pub fn encode_reference_images(
        &self,
        images: &[RgbImage],
    ) -> Result<Vec<Ideogram46ReferenceLatent>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "Ideogram46Pipeline::encode_reference_images requires a loaded Flux2Vae".into(),
            )
        })?;

        let mut snapped_sizes = Vec::with_capacity(images.len());
        let mut total_tokens = 0usize;
        for (i, img) in images.iter().enumerate() {
            let (sw, sh) = snap_reference_size(img.width as u32, img.height as u32);
            check_image_size(&format!("reference image {i}"), sw, sh)?;
            total_tokens += snapped_reference_tokens(sw, sh) as usize;
            snapped_sizes.push((sw, sh));
        }
        if total_tokens > IDEOGRAM46_MAX_REFERENCE_TOKENS {
            return Err(Error::Config(format!(
                "{} reference image(s) need {total_tokens} tokens, exceeding max_reference_tokens={IDEOGRAM46_MAX_REFERENCE_TOKENS}",
                images.len()
            )));
        }

        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let ctx = StepCtx::with_engine(Arc::clone(vae_engine), 64 * 1024 * 1024)?;

        let mut out = Vec::with_capacity(images.len());
        for (img, (sw, sh)) in images.iter().zip(snapped_sizes) {
            let resized;
            let src = if img.width as u32 == sw && img.height as u32 == sh {
                img
            } else {
                resized = resize_rgb8_bicubic(img, sw as usize, sh as usize);
                &resized
            };
            ctx.begin_step();
            let (flux2_bf16, rows_2x2, cols_2x2) =
                vae.encode_rgb8_to_tokens(&ctx, &src.data, sw, sh)?;
            let (ref_f32, grid_h, grid_w) = flux2_tokens_to_ideogram46_ref_f32(
                &flux2_bf16,
                rows_2x2 as usize,
                cols_2x2 as usize,
                &self.vae_bn_stats,
            )?;
            let mut tokens_bf16 = Vec::with_capacity(ref_f32.len() * 2);
            for v in ref_f32 {
                tokens_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            out.push(Ideogram46ReferenceLatent {
                tokens_bf16,
                grid_h,
                grid_w,
            });
        }
        Ok(out)
    }

    fn run_plan_inputs(
        &mut self,
        key: PlanCacheKey,
        hw_budget: &HardwareBudget,
        ordered_inputs: Vec<Vec<u8>>,
        allow_graph_capture: bool,
    ) -> Result<(ExecOutput, Vec<ValId>)> {
        if !self.plan_cache.contains_key(&key) {
            let graph = match key.kind {
                PlanKind::Conditioning => record_ideogram46_conditioning_graph(
                    &self.config,
                    1,
                    key.num_text,
                    key.num_ref,
                    key.dtype,
                    &self.resolver,
                ),
                PlanKind::Step => record_ideogram46_step_graph(
                    &self.config,
                    1,
                    key.num_text + key.num_ref,
                    key.num_img,
                    key.dtype,
                    &self.resolver,
                ),
            }
            .map_err(map_author_err)?;
            let ladder =
                compile_plan_ladder(&graph, self.backend.target(), hw_budget).map_err(map_plan_err)?;
            self.plan_cache.insert(key.clone(), (graph, ladder));
            self.plan_cache_misses += 1;
        } else {
            self.plan_cache_hits += 1;
        }
        let (graph, ladder) = &self.plan_cache[&key];
        let mut input_map = BTreeMap::new();
        for (&val_id, bytes) in graph.inputs.iter().zip(ordered_inputs) {
            input_map.insert(val_id, bytes);
        }
        let output_ids = graph.outputs.clone();
        let (exec_out, receipt) = execute_plan_with_stepdown(
            &mut self.backend,
            graph,
            ladder,
            &input_map,
            allow_graph_capture,
        )
        .map_err(map_exec_err)?;
        self.last_residency_modes.push(receipt.winning_mode);
        self.last_step_downs = self.last_step_downs.saturating_add(receipt.step_downs);
        Ok((exec_out, output_ids))
    }

    /// Run Ideogram 4.6's 12-step CFG-free logit-normal Euler denoising loop on initial FP32 noise
    /// `initial_latents_f32` (`[grid_h * grid_w * in_channels]`, exact `(ph, pw, C)` patch order).
    pub fn denoise<F, C>(
        &mut self,
        params: &Ideogram46GenerateParams,
        cond: &Ideogram46DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Ideogram46DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        self.denoise_with_hooks(
            params,
            cond,
            initial_latents_f32,
            None,
            None,
            None,
            on_step,
            is_cancelled,
        )
    }

    /// Run Ideogram 4.6's denoising loop with optional cooperative [`StepYieldGate`], cancellation
    /// token, and step-0 velocity parity tap.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn denoise_with_hooks<F, C>(
        &mut self,
        params: &Ideogram46GenerateParams,
        cond: &Ideogram46DenoiseConditioning,
        mut latents_f32: Vec<f32>,
        yield_gate: Option<&Arc<StepYieldGate>>,
        cancel_token: Option<&AtomicBool>,
        mut on_step0_velocity: Option<&mut dyn FnMut(&[f32])>,
        mut on_step: F,
        mut is_cancelled: C,
    ) -> Result<Ideogram46DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(IDEOGRAM46_PIXEL_STRIDE)
            || !params.height.is_multiple_of(IDEOGRAM46_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Ideogram46Pipeline dimensions ({}x{}) must be positive multiples of {IDEOGRAM46_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let grid_h = (params.height / IDEOGRAM46_PIXEL_STRIDE) as usize;
        let grid_w = (params.width / IDEOGRAM46_PIXEL_STRIDE) as usize;
        let num_img = grid_h * grid_w;
        let in_ch = self.config.in_channels;
        let expected_elems = num_img * in_ch;
        if latents_f32.len() != expected_elems {
            return Err(Error::Config(format!(
                "initial_latents_f32 length ({}) != expected {expected_elems} ([{grid_h}x{grid_w}, {in_ch}])",
                latents_f32.len()
            )));
        }
        let expected_llm_bytes = cond.num_text_tokens * cond.llm_features_dim * 2;
        if cond.llm_features_bf16.len() != expected_llm_bytes {
            return Err(Error::Config(format!(
                "llm_features_bf16 length ({}) != expected {expected_llm_bytes} ([{}, {}] BF16)",
                cond.llm_features_bf16.len(),
                cond.num_text_tokens,
                cond.llm_features_dim
            )));
        }

        let ref_grids: Vec<(usize, usize)> = cond
            .reference_latents
            .iter()
            .map(|r| (r.grid_h, r.grid_w))
            .collect();
        let num_ref: usize = ref_grids.iter().map(|&(r, c)| r * c).sum();
        if num_ref > IDEOGRAM46_MAX_REFERENCE_TOKENS {
            return Err(Error::Config(format!(
                "reference tokens ({num_ref}) exceed max_reference_tokens={IDEOGRAM46_MAX_REFERENCE_TOKENS}"
            )));
        }
        if cond.num_text_tokens == 0 && num_ref == 0 {
            return Err(Error::Config(
                "Ideogram46Pipeline requires at least one text or reference token".into(),
            ));
        }

        let timesteps = v4_6_turbo_12_timesteps(
            params.width,
            params.height,
            params.steps,
            params.mu,
            params.std,
            params.alpha,
        );
        let steps = timesteps.len() - 1;
        let act_dtype = self.activation_dtype;
        let mut hw_budget = self.hw_budget;
        hw_budget.steps = steps.max(1);

        self.last_residency_modes.clear();
        self.last_step_downs = 0;

        // 1. Precompute or reuse step-invariant `[text | ref]` projected conditioning tokens.
        let cat_ref_bf16 = if num_ref > 0 {
            let ref_ch = self.config.ref_in_channels;
            let mut buf = Vec::with_capacity(num_ref * ref_ch * 2);
            for r in &cond.reference_latents {
                buf.extend_from_slice(&r.tokens_bf16);
            }
            Some(buf)
        } else {
            None
        };
        let cond_key = CondCacheKey {
            lora_epoch: self.lora_epoch,
            dtype: act_dtype,
            num_text: cond.num_text_tokens,
            ref_grids: ref_grids.clone(),
            llm_sha256: hex_digest(&cond.llm_features_bf16),
            ref_sha256: cat_ref_bf16.as_deref().map(hex_digest),
        };
        let cond_tokens_bytes = if let Some((ref ck, ref cached)) = self.cond_cache
            && ck == &cond_key
        {
            cached.clone()
        } else {
            let mut cond_inputs = Vec::new();
            if cond.num_text_tokens > 0 {
                cond_inputs.push(convert_bf16_bytes(&cond.llm_features_bf16, act_dtype)?);
                cond_inputs.push(self.indicators.text_ind.clone());
            }
            if let Some(ref rb) = cat_ref_bf16 {
                cond_inputs.push(convert_bf16_bytes(rb, act_dtype)?);
                cond_inputs.push(self.indicators.ref_ind.clone());
            }
            let plan_key = PlanCacheKey {
                kind: PlanKind::Conditioning,
                num_text: cond.num_text_tokens,
                num_ref,
                num_img: 0,
                dtype: act_dtype,
                usable_vram_bytes: hw_budget.usable_vram_bytes,
                vram_cap_bytes: hw_budget.vram_cap_bytes,
            };
            let (out, ids) = self.run_plan_inputs(plan_key, &hw_budget, cond_inputs, false)?;
            let bytes = out.outputs[&ids[0]].clone();
            self.cond_cache = Some((cond_key, bytes.clone()));
            bytes
        };

        // 2. Compute FP64 3D MRoPE tables + constant `[1, emb_dim]` ones once for the run.
        let positions =
            ideogram46_sequence_position_ids(cond.num_text_tokens, &ref_grids, grid_h, grid_w);
        let (cos_bytes, sin_bytes) = ideogram46_encode_mrope_cos_sin_f32(&self.config, &positions)?;
        let ones_bytes = encode_f32_slice(&vec![1.0_f32; self.config.emb_dim], act_dtype)
            .map_err(map_author_err)?;

        let step_plan_key = PlanCacheKey {
            kind: PlanKind::Step,
            num_text: cond.num_text_tokens,
            num_ref,
            num_img,
            dtype: act_dtype,
            usable_vram_bytes: hw_budget.usable_vram_bytes,
            vram_cap_bytes: hw_budget.vram_cap_bytes,
        };

        // 3. Execute strict-FP32 CFG-free logit-normal Euler denoising loop.
        let mut steps_executed = 0usize;
        let mut cancelled = false;
        let _loop_guard = yield_gate.map(|g| g.enter_loop());

        for step_idx in 0..steps {
            if is_cancelled() {
                cancelled = true;
                break;
            }
            let t_val = timesteps[step_idx];
            let s_val = timesteps[step_idx + 1];
            let delta = s_val - t_val;

            let img_bytes = encode_f32_slice(&latents_f32, act_dtype).map_err(map_author_err)?;
            let t_sin_bytes =
                ideogram46_sinusoidal_embedding_bytes(&[t_val], self.config.emb_dim, act_dtype)?;

            let step_inputs = vec![
                img_bytes,
                cond_tokens_bytes.clone(),
                t_sin_bytes,
                ones_bytes.clone(),
                self.indicators.img_ind.clone(),
                cos_bytes.clone(),
                sin_bytes.clone(),
            ];
            let (out, ids) =
                self.run_plan_inputs(step_plan_key.clone(), &hw_budget, step_inputs, true)?;
            let v_pred_f32 =
                decode_f32_slice(&out.outputs[&ids[0]], act_dtype).map_err(map_author_err)?;

            if step_idx == 0
                && let Some(tap_fn) = on_step0_velocity.as_deref_mut()
            {
                tap_fn(&v_pred_f32);
            }
            for (x, &v) in latents_f32.iter_mut().zip(v_pred_f32.iter()) {
                *x += delta * v;
            }

            steps_executed += 1;
            on_step(step_idx + 1, steps);

            if step_idx + 1 < steps
                && let Some(gate) = yield_gate
            {
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    cancel_token,
                    &mut self.backend,
                    |b| {
                        b.drain_and_release_ephemeral();
                        Ok(0)
                    },
                    |_| Ok(()),
                )?;
            }
        }

        Ok(Ideogram46DenoiseOutput {
            latents_f32,
            grid_h,
            grid_w,
            steps_executed,
            cancelled,
        })
    }

    /// Decode denoised FP32 Ideogram 4.6 tokens (`(ph, pw, C)` order) through the shared `Flux2Vae`
    /// into verified interleaved RGBA8 pixels.
    pub fn decode_latents_to_rgb8(
        &self,
        latents_f32: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<DecodedFlux2Image> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "Ideogram46Pipeline::decode_latents_to_rgb8 requires a loaded Flux2Vae".into(),
            )
        })?;
        let flux2_bf16 =
            ideogram46_tokens_to_flux2_bf16(latents_f32, grid_h, grid_w, &self.vae_bn_stats)?;
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let ctx = StepCtx::with_engine(Arc::clone(vae_engine), 64 * 1024 * 1024)?;
        ctx.begin_step();
        vae.decode_tokens_to_rgb8(
            &ctx,
            &flux2_bf16,
            grid_h as u32,
            grid_w as u32,
            self.tile_config,
        )
    }

    /// Run [`Self::generate_rgba8`] and encode the final image as PNG.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_rgb8<F, C>(
        &mut self,
        params: &Ideogram46GenerateParams,
        cond: &Ideogram46DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        first_reference: Option<&RgbImage>,
        snapback_mask: Option<(&[u8], usize, usize)>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Ideogram46GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        let mut out = self.generate_rgba8(
            params,
            cond,
            initial_latents_f32,
            first_reference,
            snapback_mask,
            on_step,
            is_cancelled,
        )?;
        if !out.cancelled {
            out.png_bytes =
                encode_png_rgba_auto(&out.image.rgba8, out.image.width, out.image.height)
                    .map_err(|e| Error::Kernel(e.to_string()))?;
        }
        Ok(out)
    }

    /// Denoise, decode and apply optional pixel-space snapback without encoding a container.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_rgba8<F, C>(
        &mut self,
        params: &Ideogram46GenerateParams,
        cond: &Ideogram46DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        first_reference: Option<&RgbImage>,
        snapback_mask: Option<(&[u8], usize, usize)>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Ideogram46GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        let denoise_out = self.denoise(params, cond, initial_latents_f32, on_step, is_cancelled)?;
        if denoise_out.cancelled {
            return Ok(Ideogram46GenerateOutput {
                image: DecodedFlux2Image {
                    rgba8: Vec::new(),
                    width: 0,
                    height: 0,
                    stats: strassen_media::image::PixelIntegrityStats {
                        width: 0,
                        height: 0,
                        elements: 0,
                        non_finite: 0,
                        min: 0.0,
                        max: 0.0,
                        mean: 0.0,
                        std: 0.0,
                    },
                },
                png_bytes: Vec::new(),
                steps_executed: denoise_out.steps_executed,
                cancelled: true,
            });
        }

        let mut decoded = self.decode_latents_to_rgb8(
            &denoise_out.latents_f32,
            denoise_out.grid_h,
            denoise_out.grid_w,
        )?;

        if params.snapback
            && let Some(ref0) = first_reference
            && decoded.width as usize == ref0.width
            && decoded.height as usize == ref0.height
        {
            let out_rgb = RgbImage {
                width: decoded.width as usize,
                height: decoded.height as usize,
                data: decoded.to_rgb8(),
            };
            let snapped =
                diff_snapback(&out_rgb, ref0, snapback_mask, None, params.snapback_params)?;
            for (dst, src) in decoded
                .rgba8
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(snapped.data.as_chunks::<3>().0)
            {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
            }
        }

        Ok(Ideogram46GenerateOutput {
            image: decoded,
            png_bytes: Vec::new(),
            steps_executed: denoise_out.steps_executed,
            cancelled: false,
        })
    }
}

pub(crate) fn default_hw_budget(
    engine: &Engine,
    usable_hint: Option<u64>,
    vram_cap_bytes: Option<u64>,
) -> HardwareBudget {
    let usable_vram_bytes = usable_hint
        .or_else(|| engine.mem_info().map(|(_, total)| total))
        .unwrap_or(DEFAULT_FALLBACK_VRAM_BYTES);
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: IDEOGRAM46_DEFAULT_STEPS,
        block_compute_ms_hint: 5.0,
    }
}

fn convert_bf16_bytes(bf16_bytes: &[u8], target: DType) -> Result<Vec<u8>> {
    if target == DType::Bf16 {
        return Ok(bf16_bytes.to_vec());
    }
    let vals = decode_f32_slice(bf16_bytes, DType::Bf16).map_err(map_author_err)?;
    encode_f32_slice(&vals, target).map_err(map_author_err)
}

fn map_author_err(err: AuthorError) -> Error {
    match err {
        AuthorError::Cancelled => Error::Cancelled,
        AuthorError::Strassen(e) => e,
        other => Error::Config(other.to_string()),
    }
}

fn map_plan_err(err: PlanError) -> Error {
    match err {
        PlanError::InfeasibleFloor { .. } => Error::OutOfMemory(err.to_string()),
        other => Error::Schedule(other.to_string()),
    }
}

fn map_exec_err(err: ExecError) -> Error {
    match err {
        ExecError::OutOfMemory {
            location,
            requested_bytes,
            available_bytes,
        } => Error::OutOfMemory(format!(
            "{location}: requested {requested_bytes} B > available {available_bytes} B"
        )),
        other => Error::Kernel(other.to_string()),
    }
}
