//! End-to-end Bria Fibo 2.0 denoising & VAE pipeline (`FlowMatchEulerDiscreteScheduler`,
//! strict-FP32 latents, 2-pass CFG, text-image noise gate `t <= 0.9`, `Flux2Vae`, and `LoraSet`).

use std::sync::Arc;

use strassen_components::vae::autoencoder_kl::{DecodedFlux2Image, Flux2Vae, VaeTileConfig};
use strassen::scheduler::f32_to_bf16_bits;
use strassen::v1::adapter::{AttentionPolicy, LoraSet};
use strassen::v1::ctx::StepCtx;
use strassen::v1::engine::Engine;
use strassen::v1::graph::{GraphStats, StepGraph};
use strassen::v1::nn::{self, RopeTable};
use strassen::v1::tensor::{DType, Tensor};
use strassen::{Error, Result};
use strassen_components::rope::{persist_rope, persist_tensor};
use strassen_media::image::{RgbImage, encode_png_rgb};

use crate::config::{
    FIBO2_DEV_DEFAULT_GUIDANCE, FIBO2_DEV_DEFAULT_STEPS, FIBO2_PIXEL_STRIDE,
    FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL, FIBO2_TURBO_DEFAULT_GUIDANCE, FIBO2_TURBO_DEFAULT_STEPS,
    fibo2_sigmas_with_terminal,
};
use crate::model::{
    BriaFibo2Transformer2DModel, Fibo2PrecomputedText, build_fibo2_image_rope,
    build_fibo2_joint_rope, lora_set_fingerprint,
};

/// Generation parameters for [`Fibo2Pipeline::denoise`] / [`Fibo2Pipeline::generate_rgb8`].
#[derive(Debug, Clone)]
pub struct Fibo2GenerateParams {
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
    /// Noise threshold `t <= text_images_max_noise_level` for enabling T2I `text_render` images
    /// (default `0.9`, matching Diffusers `BriaFibo2Pipeline.text_images_max_noise_level`).
    pub text_images_max_noise_level: f64,
}

impl Fibo2GenerateParams {
    pub fn dev(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: FIBO2_DEV_DEFAULT_STEPS,
            guidance_scale: FIBO2_DEV_DEFAULT_GUIDANCE,
            seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        }
    }

    pub fn edit_turbo(width: u32, height: u32, seed: u64) -> Self {
        Self {
            width,
            height,
            steps: FIBO2_TURBO_DEFAULT_STEPS,
            guidance_scale: FIBO2_TURBO_DEFAULT_GUIDANCE,
            seed,
            text_images_max_noise_level: FIBO2_TEXT_IMAGES_MAX_NOISE_LEVEL,
        }
    }
}

/// Packed BF16 latent tokens for one edit reference image (`[rows * cols, 128]`).
#[derive(Debug, Clone)]
pub struct Fibo2ContextLatent {
    pub tokens_bf16: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
}

/// Six-bundle text conditioning (`[6, seq_len, cap_feat_dim]` tightly packed BF16).
#[derive(Debug, Clone)]
pub struct Fibo2TextBundles {
    /// Tightly-packed BF16 bytes for 6 bundles, each `[seq_len, cap_feat_dim]`.
    pub bundles_bf16: [Vec<u8>; 6],
    pub seq_len: usize,
    pub cap_feat_dim: usize,
}

impl Fibo2TextBundles {
    pub fn validate(&self) -> Result<()> {
        if self.seq_len == 0 || self.cap_feat_dim == 0 {
            return Err(Error::Config(
                "Fibo2TextBundles seq_len and cap_feat_dim must be non-zero".into(),
            ));
        }
        let expected = self.seq_len * self.cap_feat_dim * 2;
        for (i, b) in self.bundles_bf16.iter().enumerate() {
            if b.len() != expected {
                return Err(Error::Config(format!(
                    "Fibo2TextBundles bundle[{i}] byte length {} != expected {expected} ([{}, {}] BF16)",
                    b.len(),
                    self.seq_len,
                    self.cap_feat_dim
                )));
            }
        }
        Ok(())
    }

    /// Upload all 6 bundles to persistent `[1, seq_len, cap_feat_dim]` BF16 tensors.
    pub fn upload(&self, ctx: &StepCtx) -> Result<Vec<Tensor>> {
        self.validate()?;
        let mut out = Vec::with_capacity(6);
        for raw in &self.bundles_bf16 {
            let t = ctx.from_host_bf16(raw, [1, self.seq_len, self.cap_feat_dim])?;
            out.push(persist_tensor(ctx, &t)?);
        }
        Ok(out)
    }
}

/// Complete conditioning bundle passed to [`Fibo2Pipeline::denoise`].
#[derive(Debug, Clone)]
pub struct Fibo2DenoiseConditioning {
    /// Primary prompt bundles (with edit images & text images if any).
    pub prompt: Fibo2TextBundles,
    /// Optional base T2I prompt bundles without `text_render` images (used while
    /// `sigma > text_images_max_noise_level`).
    pub base: Option<Fibo2TextBundles>,
    /// Optional negative prompt bundles (required when `guidance_scale > 1.0`).
    pub negative: Option<Fibo2TextBundles>,
    /// Optional encoded edit reference image latents (0..=5).
    pub context_latents: Vec<Fibo2ContextLatent>,
}

/// Output of [`Fibo2Pipeline::denoise`]: final denoised FP32 packed latent tokens.
#[derive(Debug, Clone)]
pub struct Fibo2DenoiseOutput {
    /// Final denoised packed tokens `[rows * cols, 128]` in FP32.
    pub latents_f32: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// Output of [`Fibo2Pipeline::generate_rgb8`] / [`Fibo2Pipeline::generate_png`].
#[derive(Debug, Clone)]
pub struct Fibo2GenerateOutput {
    pub image: DecodedFlux2Image,
    pub png_bytes: Vec<u8>,
    pub steps_executed: usize,
    pub cancelled: bool,
}

/// Strict-FP32 CFG + FlowMatch Euler update executed entirely on-device (GPU or CPU),
/// eliminating per-step D2H/H2D round-trips while keeping `latents_f32` in exact FP32:
/// - Non-CFG: `latents_f32 += dt * f32(pred_cond)`
/// - CFG: `latents_f32 += dt * (f32(pred_uncond) + guidance_scale * (f32(pred_cond) - f32(pred_uncond)))`
pub fn fibo2_gpu_cfg_euler_step_f32(
    ctx: &StepCtx,
    latents_f32: &mut Tensor,
    pred_cond: &Tensor,
    pred_uncond: Option<&Tensor>,
    guidance_scale: f32,
    dt: f32,
) -> Result<()> {
    ctx.scope(|s| {
        let mut v_cond = nn::to_dtype(s, pred_cond, DType::F32)?;
        if let Some(pu) = pred_uncond {
            let mut v_uncond = nn::to_dtype(s, pu, DType::F32)?;
            nn::scale_in_place(s, &mut v_cond, guidance_scale * dt)?;
            nn::scale_in_place(s, &mut v_uncond, (1.0 - guidance_scale) * dt)?;
            nn::add_in_place(s, &mut v_cond, &v_uncond)?;
            nn::add_in_place(s, latents_f32, &v_cond)
        } else {
            nn::scale_in_place(s, &mut v_cond, dt)?;
            nn::add_in_place(s, latents_f32, &v_cond)
        }
    })
}

/// Geometry key determining whether cached persistent staging buffers and captured
/// `StepGraph` instances in [`Fibo2Pipeline`] can be reused verbatim across steps & warm requests.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Fibo2CachedGeometry {
    rows: usize,
    cols: usize,
    cond_text_len: usize,
    cond_gist_tokens: usize,
    neg_text_len: usize,
    neg_gist_tokens: usize,
    do_cfg: bool,
    ctx_grids: Vec<(usize, usize)>,
    attn_policy: AttentionPolicy,
    lora_count: usize,
    lora_fingerprint: usize,
}

/// Maximum number of distinct geometry states (`StepGraph` + fixed-VA staging buffers) retained
/// in [`Fibo2Pipeline`]'s warm LRU cache.
///
/// Keeps both `base` and `prompt` T2I text-image noise-gate branches as well as alternating
/// prompt lengths/resolutions hot simultaneously without unsafe text-token padding (which would
/// alter unmasked cross-injection attention).
const FIBO2_WARM_GRAPH_LRU_CAPACITY: usize = 4;

/// Fixed-VA persistent buffers and captured [`StepGraph`] cached across steps and warm requests
/// on [`Fibo2Pipeline`] (sharing a single reusable `StepCtx` owned by [`Fibo2Pipeline`]).
///
/// Field declaration order is safety-critical: `graph` MUST drop before persistent tensors so
/// `cuGraphExecDestroy` always runs before freeing any device VAs baked into the graph.
struct Fibo2WarmGraphState {
    graph: StepGraph,
    geometry: Fibo2CachedGeometry,
    captured_scratch_capacity: usize,
    latents_f32: Tensor,
    pred_cond_bf16: Tensor,
    pred_uncond_bf16: Option<Tensor>,
    zero_shift: Tensor,
    img_rope: RopeTable,
    cond_rope: RopeTable,
    neg_rope: Option<RopeTable>,
    cond_text: Fibo2PrecomputedText,
    neg_text: Option<Fibo2PrecomputedText>,
    ctx_tensors: Vec<Tensor>,
}

fn copy_precomputed_text_into(
    ctx: &StepCtx,
    src: &Fibo2PrecomputedText,
    dst: &mut Fibo2PrecomputedText,
) -> Result<()> {
    nn::copy_into(ctx, &src.gist, &mut dst.gist)?;
    for (s, d) in src
        .injection_bundles
        .iter()
        .zip(dst.injection_bundles.iter_mut())
    {
        nn::copy_into(ctx, s, d)?;
    }
    Ok(())
}

fn allocate_staged_text(
    ctx: &StepCtx,
    src: &Fibo2PrecomputedText,
) -> Result<Fibo2PrecomputedText> {
    let mut gist = ctx.alloc_persistent(src.gist.dim_vec(), src.gist.dtype())?;
    nn::copy_into(ctx, &src.gist, &mut gist)?;
    let mut injection_bundles = Vec::with_capacity(src.injection_bundles.len());
    for b in &src.injection_bundles {
        let mut dst = ctx.alloc_persistent(b.dim_vec(), b.dtype())?;
        nn::copy_into(ctx, b, &mut dst)?;
        injection_bundles.push(dst);
    }
    Ok(Fibo2PrecomputedText {
        gist,
        num_gist_tokens: src.num_gist_tokens,
        injection_bundles,
    })
}

/// End-to-end Bria Fibo 2.0 pipeline (transformer + optional `Flux2Vae` + optional caller `LoraSet`
/// + persistent LRU `StepGraph` cache & strict-FP32 GPU Euler state).
pub struct Fibo2Pipeline {
    /// LRU cache (oldest at index `0`, MRU at back) of up to `FIBO2_WARM_GRAPH_LRU_CAPACITY`
    /// fixed-VA staging + `StepGraph` states. Dropped BEFORE `step_ctx`, `transformer`, and
    /// `engine` so every `StepGraph` (`cuGraphExecDestroy`) and persistent buffer releases before
    /// the shared scratch arena or CUDA context.
    warm_states: Vec<Fibo2WarmGraphState>,
    step_ctx: Option<StepCtx>,
    vae_ctx: std::sync::Mutex<Option<StepCtx>>,
    engine: Arc<Engine>,
    transformer: BriaFibo2Transformer2DModel,
    vae: Option<Arc<Flux2Vae>>,
    vae_engine: Option<Arc<Engine>>,
    tile_config: VaeTileConfig,
    attn_policy: AttentionPolicy,
    loras: Option<Arc<LoraSet>>,
    graphs_enabled: bool,
    last_graph_stats: GraphStats,
    graph_cache_hits: u64,
    graph_cache_misses: u64,
}

impl Fibo2Pipeline {
    pub fn new(engine: Arc<Engine>, transformer: BriaFibo2Transformer2DModel) -> Self {
        let tile_config = VaeTileConfig::for_vram(engine.vram_budget_bytes());
        Self {
            warm_states: Vec::new(),
            step_ctx: None,
            vae_ctx: std::sync::Mutex::new(None),
            engine,
            transformer,
            vae: None,
            vae_engine: None,
            tile_config,
            attn_policy: AttentionPolicy::auto(),
            loras: None,
            graphs_enabled: true,
            last_graph_stats: GraphStats::default(),
            graph_cache_hits: 0,
            graph_cache_misses: 0,
        }
    }

    pub fn with_vae(mut self, vae: Flux2Vae) -> Self {
        self.vae = Some(Arc::new(vae));
        self.vae_engine = None;
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
        self
    }

    /// Attach a shared resident [`Flux2Vae`] backed by its own `vae_engine` (reused across
    /// `flux-2`, `fibo-2`, and `flux-3-klein` via weight-tensor-hash keying).
    pub fn with_shared_vae(mut self, vae: Arc<Flux2Vae>, vae_engine: Arc<Engine>) -> Self {
        self.vae = Some(vae);
        self.vae_engine = Some(vae_engine);
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
        self
    }

    pub fn with_tile_config(mut self, tile_config: VaeTileConfig) -> Self {
        self.tile_config = tile_config;
        self
    }

    /// Attach an [`AttentionPolicy`] (defaults to lossless [`AttentionPolicy::auto()`], i.e.
    /// `InferenceProfile::Quality` -> cuDNN 9 BF16 FlashAttention).
    pub fn with_attn_policy(mut self, attn_policy: AttentionPolicy) -> Self {
        self.set_attn_policy(attn_policy);
        self
    }

    /// Update the active [`AttentionPolicy`] on a warm [`Fibo2Pipeline`], clearing cached
    /// `StepGraph`s only when the policy actually changes.
    pub fn set_attn_policy(&mut self, attn_policy: AttentionPolicy) {
        if self.attn_policy != attn_policy {
            self.clear_graph_cache();
            self.attn_policy = attn_policy;
        }
    }

    pub fn attn_policy(&self) -> &AttentionPolicy {
        &self.attn_policy
    }

    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self {
        self.set_loras(Some(loras));
        self
    }

    /// Hot-swap or clear the active runtime [`LoraSet`] on a warm [`Fibo2Pipeline`] without
    /// reloading base DiT or VAE weights.
    pub fn set_loras(&mut self, loras: Option<Arc<LoraSet>>) {
        self.clear_graph_cache();
        self.loras = loras;
    }

    /// Enable or disable per-block [`StepGraph`] capture/replay on CUDA.
    pub fn with_graphs_enabled(mut self, enabled: bool) -> Self {
        if self.graphs_enabled != enabled {
            self.clear_graph_cache();
            self.graphs_enabled = enabled;
        }
        self
    }

    /// Drop any cached warm `StepGraph` + persistent staging buffers cleanly.
    pub fn clear_graph_cache(&mut self) {
        if (!self.warm_states.is_empty() || self.step_ctx.is_some()) && self.engine.is_cuda() {
            let _ = self.engine.sync_compute();
        }
        for st in &mut self.warm_states {
            st.graph.invalidate_all();
        }
        self.warm_states.clear();
        self.step_ctx = None;
        if let Ok(mut guard) = self.vae_ctx.lock() {
            *guard = None;
        }
    }

    /// Number of warm geometry states currently resident in the LRU graph cache.
    pub fn cached_graph_count(&self) -> usize {
        self.warm_states.len()
    }

    /// Allocate the smallest unused `StepGraph` slot namespace in `0..FIBO2_WARM_GRAPH_LRU_CAPACITY`.
    fn next_free_slot_namespace(&self) -> u16 {
        for ns in 0..(FIBO2_WARM_GRAPH_LRU_CAPACITY as u16) {
            if !self
                .warm_states
                .iter()
                .any(|w| w.graph.slot_namespace() == ns)
            {
                return ns;
            }
        }
        0
    }

    /// Activate (or allocate and insert at MRU) a warm state matching `target_geom`, uploading
    /// `context_latents`, `cond_pre`, and optional `neg_pre` into its fixed-VA staging buffers.
    ///
    /// On a cache hit, moves the entry to the MRU back and returns `true`; on a miss (evicting
    /// the LRU entry if full), allocates fresh fixed-VA buffers + `StepGraph` and returns `false`.
    #[allow(clippy::too_many_arguments)]
    fn activate_warm_state(
        &mut self,
        target_geom: Fibo2CachedGeometry,
        graphs_active: bool,
        rows: usize,
        cols: usize,
        img_tokens: usize,
        patch_c: usize,
        context_latents: &[Fibo2ContextLatent],
        cond_pre: &Fibo2PrecomputedText,
        neg_pre: Option<&Fibo2PrecomputedText>,
    ) -> Result<bool> {
        let cur_cap = self
            .step_ctx
            .as_ref()
            .expect("step_ctx initialized")
            .scratch()
            .capacity_bytes();

        if let Some(pos) = self.warm_states.iter().position(|w| w.geometry == target_geom) {
            let is_valid = self.warm_states[pos].captured_scratch_capacity == cur_cap
                && self.warm_states[pos].graph.is_enabled() == graphs_active;
            if is_valid {
                let mut w = self.warm_states.remove(pos);
                let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
                step_ctx.begin_step();
                for (clat, dst) in context_latents.iter().zip(w.ctx_tensors.iter_mut()) {
                    step_ctx.upload_bf16_into(dst, &clat.tokens_bf16)?;
                }
                copy_precomputed_text_into(step_ctx, cond_pre, &mut w.cond_text)?;
                if let (Some(src_n), Some(dst_n)) = (neg_pre, w.neg_text.as_mut()) {
                    copy_precomputed_text_into(step_ctx, src_n, dst_n)?;
                }
                self.warm_states.push(w);
                self.graph_cache_hits += 1;
                return Ok(true);
            }
            // Stale entry (scratch capacity grew or graphs toggled): invalidate & drop before rebuild.
            if self.engine.is_cuda() {
                self.engine.sync_compute()?;
            }
            let mut stale = self.warm_states.remove(pos);
            stale.graph.invalidate_all();
            drop(stale);
        }

        while self.warm_states.len() >= FIBO2_WARM_GRAPH_LRU_CAPACITY {
            if self.engine.is_cuda() {
                self.engine.sync_compute()?;
            }
            let mut evicted = self.warm_states.remove(0);
            evicted.graph.invalidate_all();
            drop(evicted);
        }

        let ns = self.next_free_slot_namespace();
        let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
        step_ctx.begin_step();

        let latents_gpu = step_ctx.alloc_persistent([1, img_tokens, patch_c], DType::F32)?;
        let pred_cond_bf16 = step_ctx.alloc_persistent([1, img_tokens, patch_c], DType::Bf16)?;
        let pred_uncond_bf16 = if target_geom.do_cfg {
            Some(step_ctx.alloc_persistent([1, img_tokens, patch_c], DType::Bf16)?)
        } else {
            None
        };
        let zero_shift_tmp = step_ctx.from_host_f32_as_bf16(
            &vec![0.0_f32; self.transformer.config.dim],
            [1, self.transformer.config.dim],
        )?;
        let zero_shift = persist_tensor(step_ctx, &zero_shift_tmp)?;

        let mut ctx_tensors = Vec::with_capacity(context_latents.len());
        for clat in context_latents {
            let mut dst =
                step_ctx.alloc_persistent([1, clat.rows * clat.cols, patch_c], DType::Bf16)?;
            step_ctx.upload_bf16_into(&mut dst, &clat.tokens_bf16)?;
            ctx_tensors.push(dst);
        }

        let img_rope = persist_rope(
            step_ctx,
            &build_fibo2_image_rope(
                step_ctx,
                &self.transformer.config,
                rows,
                cols,
                &target_geom.ctx_grids,
            )?,
        )?;
        let cond_rope = persist_rope(
            step_ctx,
            &build_fibo2_joint_rope(
                step_ctx,
                &self.transformer.config,
                cond_pre.num_gist_tokens,
                rows,
                cols,
                &target_geom.ctx_grids,
            )?,
        )?;
        let neg_rope = match neg_pre {
            Some(np) => Some(persist_rope(
                step_ctx,
                &build_fibo2_joint_rope(
                    step_ctx,
                    &self.transformer.config,
                    np.num_gist_tokens,
                    rows,
                    cols,
                    &target_geom.ctx_grids,
                )?,
            )?),
            None => None,
        };
        let cond_text = allocate_staged_text(step_ctx, cond_pre)?;
        let neg_text = match neg_pre {
            Some(np) => Some(allocate_staged_text(step_ctx, np)?),
            None => None,
        };

        self.graph_cache_misses += 1;
        let cap = step_ctx.scratch().capacity_bytes();
        self.warm_states.push(Fibo2WarmGraphState {
            graph: StepGraph::with_slot_namespace(graphs_active, ns),
            geometry: target_geom,
            captured_scratch_capacity: cap,
            latents_f32: latents_gpu,
            pred_cond_bf16,
            pred_uncond_bf16,
            zero_shift,
            img_rope,
            cond_rope,
            neg_rope,
            cond_text,
            neg_text,
            ctx_tensors,
        });
        Ok(false)
    }

    /// [`StepGraph`] statistics from the most recent [`Self::denoise`] call.
    pub fn last_graph_stats(&self) -> GraphStats {
        self.last_graph_stats
    }

    /// Number of warm graph-cache hits across [`Self::denoise`] calls.
    pub fn graph_cache_hits(&self) -> u64 {
        self.graph_cache_hits
    }

    /// Number of warm graph-cache misses / geometry rebuilds across [`Self::denoise`] calls.
    pub fn graph_cache_misses(&self) -> u64 {
        self.graph_cache_misses
    }

    pub fn transformer(&self) -> &BriaFibo2Transformer2DModel {
        &self.transformer
    }

    pub fn vae(&self) -> Option<&Flux2Vae> {
        self.vae.as_deref()
    }

    /// Encode preprocessed edit crops through the shared `Flux2Vae` (BN-normalized packed BF16).
    pub fn encode_reference_crops(&self, crops: &[RgbImage]) -> Result<Vec<Fibo2ContextLatent>> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported("Fibo2Pipeline::encode_reference_crops requires a loaded Flux2Vae".into())
        })?;
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let mut guard = self.vae_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(StepCtx::with_engine(Arc::clone(vae_engine), 64 * 1024 * 1024)?);
        }
        let ctx = guard.as_ref().expect("Fibo2 vae_ctx initialized");
        let mut out = Vec::with_capacity(crops.len());
        for crop in crops {
            ctx.begin_step();
            let (tokens_bf16, rows, cols) = vae.encode_rgb8_to_tokens(
                ctx,
                &crop.data,
                crop.width as u32,
                crop.height as u32,
            )?;
            out.push(Fibo2ContextLatent {
                tokens_bf16,
                rows: rows as usize,
                cols: cols as usize,
            });
        }
        Ok(out)
    }

    /// Run Fibo 2.0's `FlowMatchEulerDiscreteScheduler` denoising loop on initial FP32 noise
    /// `initial_latents_f32` (`[rows * cols * patch_channels]`, exact `(c, dy, dx)` patch order).
    ///
    /// - Keeps `latents_f32` resident on-device in strict FP32 across all steps
    ///   (`latents += (sigma_next - sigma) * v`, zero per-step D2H/H2D round-trips!).
    /// - Precomputes Perceiver gist tokens & 3D RoPE tables ONCE before the loop.
    /// - Captures/replays a single cached [`StepGraph`] across `noise_refiner` + `layers`
    ///   (running both CFG branches inside one block-streaming pass) and reuses persistent
    ///   staging buffers across warm requests with matching geometry.
    /// - Switches between `base` and `prompt` at `sigma <= text_images_max_noise_level`.
    pub fn denoise<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        latents_f32: Vec<f32>,
        mut on_step: F,
        mut is_cancelled: C,
    ) -> Result<Fibo2DenoiseOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        if params.width == 0
            || params.height == 0
            || !params.width.is_multiple_of(FIBO2_PIXEL_STRIDE)
            || !params.height.is_multiple_of(FIBO2_PIXEL_STRIDE)
        {
            return Err(Error::Config(format!(
                "Fibo2Pipeline dimensions ({}x{}) must be positive multiples of {FIBO2_PIXEL_STRIDE}",
                params.width, params.height
            )));
        }
        let rows = (params.height / FIBO2_PIXEL_STRIDE) as usize;
        let cols = (params.width / FIBO2_PIXEL_STRIDE) as usize;
        let img_tokens = rows * cols;
        let patch_c = self.transformer.config.patch_channels();
        let expected_elems = img_tokens * patch_c;
        if latents_f32.len() != expected_elems {
            return Err(Error::Config(format!(
                "initial_latents_f32 length ({}) != expected {expected_elems} ([{rows}x{cols}, {patch_c}])",
                latents_f32.len()
            )));
        }

        let do_cfg = params.guidance_scale > 1.0;
        if do_cfg && cond.negative.is_none() {
            return Err(Error::Config(
                "Fibo2Pipeline requires negative text bundles when guidance_scale > 1.0".into(),
            ));
        }

        let ctx_grids: Vec<(usize, usize)> = cond
            .context_latents
            .iter()
            .map(|c| (c.rows, c.cols))
            .collect();

        // Ensure the reusable StepCtx exists (keeping the same scratch arena across warm calls!).
        if self.step_ctx.is_none() {
            let mut c = StepCtx::with_engine(Arc::clone(&self.engine), 256 * 1024 * 1024)?
                .with_attn_policy(self.attn_policy.clone());
            if let Some(ref loras) = self.loras {
                c = c.with_loras(Arc::clone(loras));
            }
            self.step_ctx = Some(c);
        }

        // Precompute Perceiver gist tokens ONCE before stepping using the shared StepCtx.
        let (prompt_pre, base_pre, neg_pre, lora_count, lora_fp) = {
            let prep_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
            prep_ctx.begin_step();
            let prompt_bundles = cond.prompt.upload(prep_ctx)?;
            let prompt_pre = self.transformer.precompute_text(prep_ctx, &prompt_bundles)?;
            let base_pre = match cond.base {
                Some(ref b) => {
                    prep_ctx.begin_step();
                    let bb = b.upload(prep_ctx)?;
                    Some(self.transformer.precompute_text(prep_ctx, &bb)?)
                }
                None => None,
            };
            let neg_pre = if do_cfg {
                prep_ctx.begin_step();
                let nb = cond
                    .negative
                    .as_ref()
                    .expect("checked above")
                    .upload(prep_ctx)?;
                Some(self.transformer.precompute_text(prep_ctx, &nb)?)
            } else {
                None
            };
            (
                prompt_pre,
                base_pre,
                neg_pre,
                prep_ctx.loras().len(),
                lora_set_fingerprint(prep_ctx),
            )
        };

        let sigmas = fibo2_sigmas_with_terminal(params.steps, img_tokens);
        let total_steps = params.steps.max(1);

        let initial_use_base =
            base_pre.is_some() && sigmas[0] > params.text_images_max_noise_level;
        let initial_cond_pre = if initial_use_base {
            base_pre.as_ref().expect("checked")
        } else {
            &prompt_pre
        };
        let initial_cond_text_len = initial_cond_pre
            .injection_bundles
            .first()
            .map_or(Ok(0), |t| t.dim(1))?;
        let (neg_text_len, neg_gist_tokens) = match neg_pre {
            Some(ref np) => (
                np.injection_bundles
                    .first()
                    .map_or(Ok(0), |t| t.dim(1))?,
                np.num_gist_tokens,
            ),
            None => (0, 0),
        };

        let target_geom = Fibo2CachedGeometry {
            rows,
            cols,
            cond_text_len: initial_cond_text_len,
            cond_gist_tokens: initial_cond_pre.num_gist_tokens,
            neg_text_len,
            neg_gist_tokens,
            do_cfg,
            ctx_grids: ctx_grids.clone(),
            attn_policy: self.attn_policy.clone(),
            lora_count,
            lora_fingerprint: lora_fp,
        };

        let graphs_active = self.graphs_enabled && self.engine.is_cuda();
        self.activate_warm_state(
            target_geom,
            graphs_active,
            rows,
            cols,
            img_tokens,
            patch_c,
            &cond.context_latents,
            initial_cond_pre,
            neg_pre.as_ref(),
        )?;

        // Upload initial FP32 noise into the active warm entry's fixed-VA `latents_f32`.
        {
            let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
            let active = self.warm_states.last_mut().expect("active warm state");
            step_ctx.begin_step();
            let lat_tmp = step_ctx.from_host_f32(&latents_f32, [1, img_tokens, patch_c])?;
            nn::copy_into(step_ctx, &lat_tmp, &mut active.latents_f32)?;
        }

        let mut active_is_base = initial_use_base;
        let mut steps_executed = 0usize;
        let mut cancelled = false;
        let _plan_guard = self.engine.denoise_plan_guard();

        for step_idx in 0..total_steps {
            if is_cancelled() {
                cancelled = true;
                break;
            }

            let sigma = sigmas[step_idx];
            let next_sigma = sigmas[step_idx + 1];
            let dt = (next_sigma - sigma) as f32;
            let t_f32 = [sigma as f32];

            // T2I text-image noise gate: switch `base` -> `prompt` once `sigma <= max_noise_level`.
            let use_base = base_pre.is_some() && sigma > params.text_images_max_noise_level;
            if use_base != active_is_base {
                let next_pre = if use_base {
                    base_pre.as_ref().expect("checked")
                } else {
                    &prompt_pre
                };
                let next_text_len = next_pre
                    .injection_bundles
                    .first()
                    .map_or(Ok(0), |t| t.dim(1))?;
                let same_text_geom = {
                    let active = self.warm_states.last().expect("active warm state");
                    next_text_len == active.geometry.cond_text_len
                        && next_pre.num_gist_tokens == active.geometry.cond_gist_tokens
                };
                if same_text_geom {
                    // Matching text geometry: update staging buffers in-place with ZERO graph switch!
                    let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
                    let active = self.warm_states.last_mut().expect("active warm state");
                    copy_precomputed_text_into(step_ctx, next_pre, &mut active.cond_text)?;
                } else {
                    // Text length or gist count changed: switch to (or allocate) the matching LRU
                    // entry while keeping BOTH `base` and `prompt` graphs warm across requests,
                    // carrying on-device FP32 `latents_f32` via async D2D copy!
                    let prev_latents = self
                        .warm_states
                        .last()
                        .expect("active warm state")
                        .latents_f32
                        .clone();
                    let next_geom = Fibo2CachedGeometry {
                        rows,
                        cols,
                        cond_text_len: next_text_len,
                        cond_gist_tokens: next_pre.num_gist_tokens,
                        neg_text_len,
                        neg_gist_tokens,
                        do_cfg,
                        ctx_grids: ctx_grids.clone(),
                        attn_policy: self.attn_policy.clone(),
                        lora_count,
                        lora_fingerprint: lora_fp,
                    };
                    self.activate_warm_state(
                        next_geom,
                        graphs_active,
                        rows,
                        cols,
                        img_tokens,
                        patch_c,
                        &cond.context_latents,
                        next_pre,
                        neg_pre.as_ref(),
                    )?;
                    let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
                    let active = self.warm_states.last_mut().expect("active warm state");
                    nn::copy_into(step_ctx, &prev_latents, &mut active.latents_f32)?;
                }
                active_is_base = use_base;
            }

            {
                let step_ctx = self.step_ctx.as_mut().expect("step_ctx initialized");
                let warm = self.warm_states.last_mut().expect("active warm state");
                step_ctx.begin_step();
                let hidden_bf16 = nn::to_dtype(step_ctx, &warm.latents_f32, DType::Bf16)?;
                let ctx_refs: Vec<&Tensor> = warm.ctx_tensors.iter().collect();
                self.transformer.forward_tokens_cfg_into(
                    step_ctx,
                    &hidden_bf16,
                    &ctx_refs,
                    &t_f32,
                    &warm.cond_text,
                    warm.neg_text.as_ref(),
                    &warm.img_rope,
                    &warm.cond_rope,
                    warm.neg_rope.as_ref(),
                    &warm.zero_shift,
                    step_idx,
                    total_steps,
                    Some(&mut warm.graph),
                    &mut warm.pred_cond_bf16,
                    warm.pred_uncond_bf16.as_mut(),
                )?;

                // Strict-FP32 CFG blend + FlowMatch Euler update 100% on-device!
                fibo2_gpu_cfg_euler_step_f32(
                    step_ctx,
                    &mut warm.latents_f32,
                    &warm.pred_cond_bf16,
                    warm.pred_uncond_bf16.as_ref(),
                    params.guidance_scale,
                    dt,
                )?;

                warm.captured_scratch_capacity = step_ctx.scratch().capacity_bytes();
            }
            steps_executed += 1;
            on_step(steps_executed, total_steps);
        }

        if self.engine.is_cuda() {
            self.engine.sync_compute()?;
        }
        let step_ctx = self.step_ctx.as_ref().expect("step_ctx initialized");
        let warm = self.warm_states.last().expect("active warm state");
        self.last_graph_stats = warm.graph.stats();
        let out_latents_f32 = step_ctx.to_host_f32(&warm.latents_f32)?;

        Ok(Fibo2DenoiseOutput {
            latents_f32: out_latents_f32,
            rows,
            cols,
            steps_executed,
            cancelled,
        })
    }

    /// Decode FP32 packed latent tokens `[rows * cols, 128]` via `Flux2Vae` (BN denorm +
    /// `check_finite_rgb`) and encode RGB8 PNG bytes via `strassen-media::image`.
    pub fn decode_latents_to_png(
        &self,
        latents_f32: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<(DecodedFlux2Image, Vec<u8>)> {
        let vae = self.vae.as_ref().ok_or_else(|| {
            Error::Unsupported("Fibo2Pipeline::decode_latents_to_png requires a loaded Flux2Vae".into())
        })?;
        let mut tokens_bf16 = Vec::with_capacity(latents_f32.len() * 2);
        for &v in latents_f32 {
            tokens_bf16.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let vae_engine = self.vae_engine.as_ref().unwrap_or(&self.engine);
        let mut guard = self.vae_ctx.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(StepCtx::with_engine(Arc::clone(vae_engine), 64 * 1024 * 1024)?);
        }
        let ctx = guard.as_ref().expect("Fibo2 vae_ctx initialized");
        ctx.begin_step();
        let decoded = vae.decode_tokens_to_rgb8(
            ctx,
            &tokens_bf16,
            rows as u32,
            cols as u32,
            self.tile_config,
        )?;
        let png = encode_png_rgb(&decoded.rgb8, decoded.width, decoded.height)
            .map_err(|e| Error::Kernel(format!("encode PNG failed: {e}")))?;
        Ok((decoded, png))
    }

    /// Full denoise + VAE decode + finite pixel check + PNG encode.
    pub fn generate_png<F, C>(
        &mut self,
        params: &Fibo2GenerateParams,
        cond: &Fibo2DenoiseConditioning,
        initial_latents_f32: Vec<f32>,
        on_step: F,
        is_cancelled: C,
    ) -> Result<Fibo2GenerateOutput>
    where
        F: FnMut(usize, usize),
        C: FnMut() -> bool,
    {
        let denoise = self.denoise(params, cond, initial_latents_f32, on_step, is_cancelled)?;
        if denoise.cancelled {
            return Ok(Fibo2GenerateOutput {
                image: DecodedFlux2Image {
                    rgb8: Vec::new(),
                    width: params.width,
                    height: params.height,
                    stats: strassen_media::image::PixelIntegrityStats {
                        width: params.width,
                        height: params.height,
                        elements: 0,
                        non_finite: 0,
                        min: 0.0,
                        max: 0.0,
                        mean: 0.0,
                        std: 0.0,
                    },
                },
                png_bytes: Vec::new(),
                steps_executed: denoise.steps_executed,
                cancelled: true,
            });
        }
        let (image, png_bytes) =
            self.decode_latents_to_png(&denoise.latents_f32, denoise.rows, denoise.cols)?;
        Ok(Fibo2GenerateOutput {
            image,
            png_bytes,
            steps_executed: denoise.steps_executed,
            cancelled: false,
        })
    }
}
