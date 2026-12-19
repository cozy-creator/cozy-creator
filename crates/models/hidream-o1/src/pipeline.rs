//! End-to-end pure-Rust HiDream-O1-Image pipeline (`generate` Full & `generate_turbo` Dev),
//! supporting T2I, 1-reference edit, multi-reference composition, and top-5 layout boxes.
//!
//! Uses pure-Rust [`strassen::tokenizer::Tokenizer`], stage-scoped [`PinnedModule`]s for
//! `embed_tokens` and `visual` (lazily loaded on CUDA so T2I never touches vision weights),
//! cached causal prefix K/V per branch, and per-branch [`StepGraph`] CUDA graph capture.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use strassen::adapter::{AttentionPolicy, QuantPolicy};
use strassen::ctx::StepCtx;
use strassen::diffusion::{CfgArgs, cfg_blend_slice_f32};
use strassen::engine::Engine;
use strassen::QuantLane;
use strassen::graph::StepGraph;
use strassen::graph_cache::{ExecutionRegime, GraphKey, RefSegmentMeta};
use strassen::nn::{RopeLayout, RopeTable, add_in_place, cat, copy_into};
use strassen::noise::Noise;
use strassen::scheduler::f32_to_bf16_bits;
use strassen::internal::tokenizer::Tokenizer;
use strassen::tensor::{DType, Tensor};
use strassen::weights::{PinnedModule, WeightLoader};
use strassen::yield_gate::StepYieldGate;
use strassen::{Error, Result};
use strassen_media::image::{RgbImage, encode_png_rgb};
#[cfg(feature = "cuda")]
use tensorfs::store::Checkpoint;

#[cfg(feature = "cuda")]
use crate::config::HIDREAM_O1_COMPONENT_NAME;
use crate::config::{
    HIDREAM_O1_DEFAULT_GUIDANCE, HIDREAM_O1_FULL_SHIFT,
    HIDREAM_O1_FULL_STEPS, HIDREAM_O1_GUIDED, HIDREAM_O1_MAX_GUIDANCE, HIDREAM_O1_MIN_GUIDANCE,
    HIDREAM_O1_SUBJECT_SHIFT, HIDREAM_O1_T_EPS, HIDREAM_O1_UNCONDITIONAL, HiDreamO1Config,
};
use crate::layout::{
    HiDreamSequence, PlacedReference, build_interleaved_mrope_cos_sin, build_sequence,
    chw_to_patch_rows, condition_image_with_side, patch_rows_to_rgb_image, prepare_layout,
    rgb_image_to_patch_rows,
};
use crate::model::HiDreamO1Weights;
use crate::sampling::{HiDreamRng, HiDreamSampler, HiDreamSamplerRecipe};
use crate::vision::{Qwen3VlVision, VisionOutputs, preprocess_condition_images};

/// Request parameters for [`HiDreamO1Pipeline::generate`].
#[derive(Debug, Clone)]
pub struct HiDreamO1GenerateParams {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub pictures: Vec<PlacedReference>,
    pub aspect_ratio: Option<f64>,
    pub megapixels: Option<f64>,
    /// Optional explicit `(width, height)` override (used by tests / direct API calls).
    pub explicit_size: Option<(u32, u32)>,
    /// `true` for `generate_turbo` (`hidream-o1-dev`, 28 steps, no CFG); `false` for `generate` (Full).
    pub turbo: bool,
    /// Optional step override for Full (`generate`); clamped to `[1, 200]`. Ignored on Dev (`28`).
    pub steps: Option<usize>,
    /// Optional CFG guidance scale for Full (`generate`); clamped to `[1.0, 20.0]`. Ignored on Dev.
    pub guidance: Option<f32>,
    /// Full model limited-interval guidance (CFG over first 80% of steps only). Default `true`.
    pub guidance_interval: bool,
    pub seed: u64,
}

impl HiDreamO1GenerateParams {
    pub fn full(prompt: impl Into<String>, seed: u64) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: None,
            pictures: Vec::new(),
            aspect_ratio: None,
            megapixels: None,
            explicit_size: None,
            turbo: false,
            steps: None,
            guidance: None,
            guidance_interval: true,
            seed,
        }
    }

    pub fn turbo(prompt: impl Into<String>, seed: u64) -> Self {
        Self {
            prompt: prompt.into(),
            negative_prompt: None,
            pictures: Vec::new(),
            aspect_ratio: None,
            megapixels: None,
            explicit_size: None,
            turbo: true,
            steps: None,
            guidance: None,
            guidance_interval: false,
            seed,
        }
    }
}

/// Output of [`HiDreamO1Pipeline::generate`].
#[derive(Debug, Clone)]
pub struct HiDreamO1GenerateOutput {
    pub image: RgbImage,
    pub png_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub prompt: String,
    pub steps_executed: usize,
    pub warnings: Vec<String>,
    pub cancelled: bool,
}

/// Cached causal prefix KV and sliced denoise RoPE for one caption branch (cond or uncond).
struct CachedPrefix {
    prefix_len: usize,
    k_layers: Vec<Tensor>,
    v_layers: Vec<Tensor>,
    rope_denoise: RopeTable,
}

/// Optional lazy vision loader invoked on the first I2I request so T2I never reads vision weights.
type LazyVisionLoader =
    Box<dyn Fn(&HiDreamO1Config) -> Result<PinnedModule<Qwen3VlVision>> + Send + Sync>;

/// Initial pixel-space noise PRNG selection for HiDream-O1 (`cr-402` / `cr-420`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HiDreamNoiseSource {
    /// Upstream `HiDreamRng(seed + 1)` PRNG (default, preserving exact legacy parity).
    #[default]
    HiDreamRngLegacy,
    /// Exact PyTorch CPU `MT19937` + ATen Box-Muller (`Noise::torch_cpu`, `--parity` mode).
    TorchCpu,
}

/// Optional parity-oracle tap snapshots captured during [`HiDreamO1Pipeline::generate_with_taps`].
#[derive(Debug, Clone, Default)]
pub struct HiDreamParityTaps {
    pub v_step0: Option<(Vec<usize>, Vec<f32>)>,
    pub latent_final: Option<(Vec<usize>, Vec<f32>)>,
}

/// End-to-end pure-Rust HiDream-O1-Image pipeline (CPU & CUDA).
pub struct HiDreamO1Pipeline {
    engine: Arc<Engine>,
    weights: HiDreamO1Weights,
    tokenizer: Arc<Tokenizer>,
    lazy_vision_loader: Option<LazyVisionLoader>,
    quant_policy: QuantPolicy,
    dit_lane: QuantLane,
    attn_policy: AttentionPolicy,
    use_graphs: bool,
    scratch_bytes: usize,
    yield_gate: Option<Arc<StepYieldGate>>,
    cancel_token: Option<Arc<AtomicBool>>,
    noise_source: HiDreamNoiseSource,
    instance_id: u64,
}

impl HiDreamO1Pipeline {
    pub fn new(
        engine: Arc<Engine>,
        weights: HiDreamO1Weights,
        tokenizer: Arc<Tokenizer>,
        use_graphs: bool,
    ) -> Self {
        Self {
            engine,
            weights,
            tokenizer,
            lazy_vision_loader: None,
            quant_policy: QuantPolicy::auto(),
            dit_lane: QuantLane::Bf16,
            attn_policy: AttentionPolicy::default(),
            use_graphs,
            scratch_bytes: 64 * 1024 * 1024,
            yield_gate: None,
            cancel_token: None,
            noise_source: HiDreamNoiseSource::HiDreamRngLegacy,
            instance_id: 0,
        }
    }

    /// Construct a live CUDA pipeline whose `visual` tower (`1.07 GiB`) is loaded lazily only
    /// when a request actually passes reference images (never loaded on T2I).
    #[cfg(feature = "cuda")]
    pub fn from_checkpoint_live(
        engine: Arc<Engine>,
        checkpoint: Arc<Checkpoint>,
        tokenizer: Arc<Tokenizer>,
        quant_policy: QuantPolicy,
        use_graphs: bool,
    ) -> Result<Self> {
        let comp = checkpoint
            .component(HIDREAM_O1_COMPONENT_NAME)
            .map_err(|e| Error::Weights(e.to_string()))?;
        let cfg = HiDreamO1Config::from_component(comp)?;
        let loader = WeightLoader::from_checkpoint_live(
            Arc::clone(&engine),
            Arc::clone(&checkpoint),
            HIDREAM_O1_COMPONENT_NAME,
            quant_policy.clone(),
        )?
        .with_vram_budget(engine.vram_budget_bytes(), 1024 * 1024 * 1024);

        let weights = HiDreamO1Weights::load_without_vision(&cfg, &loader)?;
        let dit_lane = loader.dominant_lane();

        let vis_engine = Arc::clone(&engine);
        let vis_ckpt = Arc::clone(&checkpoint);
        let vis_qp = quant_policy.clone();
        let lazy_vision: LazyVisionLoader = Box::new(move |cfg: &HiDreamO1Config| {
            let vis_loader = WeightLoader::from_checkpoint_live(
                Arc::clone(&vis_engine),
                Arc::clone(&vis_ckpt),
                HIDREAM_O1_COMPONENT_NAME,
                vis_qp.clone(),
            )?
            .with_vram_budget(vis_engine.vram_budget_bytes(), 512 * 1024 * 1024);
            HiDreamO1Weights::load_vision(cfg, &vis_loader)
        });

        let mut pipe = Self::new(engine, weights, tokenizer, use_graphs);
        pipe.quant_policy = quant_policy;
        pipe.dit_lane = dit_lane;
        pipe.lazy_vision_loader = Some(lazy_vision);
        Ok(pipe)
    }

    /// Construct a synthetic pipeline on `engine` (works on CPU and CUDA).
    pub fn synthetic(
        engine: Arc<Engine>,
        config: HiDreamO1Config,
        tokenizer: Arc<Tokenizer>,
        lane: QuantLane,
        seed: u64,
        use_graphs: bool,
    ) -> Result<Self> {
        let loader = WeightLoader::synthetic_on(Arc::clone(&engine), lane, seed);
        let weights = HiDreamO1Weights::load(&config, &loader)?;
        let mut pipe = Self::new(engine, weights, tokenizer, use_graphs);
        pipe.dit_lane = lane;
        Ok(pipe)
    }

    pub fn dit_lane(&self) -> QuantLane {
        self.dit_lane
    }

    pub fn with_quant_policy(mut self, policy: QuantPolicy) -> Self {
        self.quant_policy = policy;
        self
    }

    pub fn with_attn_policy(mut self, policy: AttentionPolicy) -> Self {
        self.attn_policy = policy;
        self
    }

    pub fn set_attn_policy(&mut self, policy: AttentionPolicy) {
        self.attn_policy = policy;
    }

    /// Attach or clear a Tier 2 cooperative [`StepYieldGate`] checked on every denoise step.
    pub fn set_yield_gate(&mut self, gate: Option<Arc<StepYieldGate>>) {
        self.yield_gate = gate;
    }

    /// Attach or clear a shared cancellation token polled during step-boundary yield pauses.
    pub fn set_cancel_token(&mut self, cancel: Option<Arc<AtomicBool>>) {
        self.cancel_token = cancel;
    }

    /// Select initial noise PRNG (`HiDreamRngLegacy` default vs `TorchCpu` parity).
    pub fn set_noise_source(&mut self, source: HiDreamNoiseSource) {
        self.noise_source = source;
    }

    /// Bind a session instance ID hashed into per-branch structural [`GraphKey`]s.
    pub fn set_instance_id(&mut self, id: u64) {
        self.instance_id = id;
    }

    pub fn with_scratch_bytes(mut self, bytes: usize) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    pub fn config(&self) -> &HiDreamO1Config {
        &self.weights.config
    }

    pub fn has_vision_loaded(&self) -> bool {
        self.weights.visual.is_some()
    }

    /// Ensure the stage-scoped `visual` tower is loaded (invoking the lazy loader on first I2I).
    fn ensure_vision_loaded(&mut self) -> Result<()> {
        if self.weights.visual.is_some() {
            return Ok(());
        }
        let Some(loader) = self.lazy_vision_loader.as_ref() else {
            return Err(Error::Config(
                "HiDreamO1Pipeline has no vision tower loaded and no lazy vision loader attached"
                    .into(),
            ));
        };
        let t0 = Instant::now();
        let vis = loader(&self.weights.config)?;
        tracing::info!(
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "HiDream-O1 lazily loaded Qwen3-VL vision tower for reference editing"
        );
        self.weights.attach_vision(vis);
        self.lazy_vision_loader = None;
        Ok(())
    }

    /// Resolve `(recipe, guidance, negative_prompt, interval)` exactly matching
    /// `packages/hidream-o1/hidream_o1/__init__.py::{generate, generate_turbo}`.
    fn resolve_sampling(
        params: &HiDreamO1GenerateParams,
        has_boxes: bool,
    ) -> (HiDreamSamplerRecipe, f32, Option<String>, bool) {
        if params.turbo {
            let recipe = if params.pictures.len() == 1 && !has_boxes {
                HiDreamSamplerRecipe::dev_euler()
            } else {
                HiDreamSamplerRecipe::dev_flash()
            };
            (recipe, 0.0, None, false)
        } else {
            let shift = if params.pictures.len() > 1 || has_boxes {
                HIDREAM_O1_SUBJECT_SHIFT
            } else {
                HIDREAM_O1_FULL_SHIFT
            };
            let guidance = params
                .guidance
                .unwrap_or(HIDREAM_O1_DEFAULT_GUIDANCE)
                .clamp(HIDREAM_O1_MIN_GUIDANCE, HIDREAM_O1_MAX_GUIDANCE);
            let cfg = guidance > 1.0;
            let negative = if cfg {
                Some(
                    params
                        .negative_prompt
                        .clone()
                        .unwrap_or_else(|| HIDREAM_O1_UNCONDITIONAL.to_owned()),
                )
            } else {
                None
            };
            let steps = params
                .steps
                .unwrap_or(HIDREAM_O1_FULL_STEPS)
                .clamp(1, 200);
            (
                HiDreamSamplerRecipe::unipc(steps, shift),
                guidance,
                negative,
                params.guidance_interval,
            )
        }
    }

    /// Stage 1: compute causal prefix K/V for one caption sequence (`_prefix` in `model.py`).
    fn compute_prefix(
        &mut self,
        ctx: &mut StepCtx,
        seq: &HiDreamSequence,
        vision: Option<&VisionOutputs>,
    ) -> Result<CachedPrefix> {
        let cfg = &self.weights.config;
        let d = cfg.text.hidden_size;
        let kv_heads = cfg.text.num_key_value_heads;
        let hd = cfg.text.head_dim;
        let prefix_len = seq.prefix_len;
        let total_len = seq.total_len();

        // Build full interleaved M-RoPE table and slice prefix vs denoise.
        let (cos_f32, sin_f32) = build_interleaved_mrope_cos_sin(&cfg.text, &seq.positions)?;
        let rope_full = RopeTable::from_cos_sin(
            ctx.from_host_f32(&cos_f32, [total_len, hd / 2])?,
            ctx.from_host_f32(&sin_f32, [total_len, hd / 2])?,
            hd,
            RopeLayout::SplitHalf,
        )?;
        let rope_prefix = rope_full.slice(0..prefix_len)?;
        let rope_denoise = rope_full.slice(prefix_len..total_len)?;

        // Stage-scoped `embed_tokens` lookup (pinned only for this block!).
        let mut h = ctx.alloc_persistent([1, prefix_len, d], DType::Bf16)?;
        self.weights.embed_tokens.with_pinned(ctx, |emb| {
            emb.forward(ctx, &seq.ids[..prefix_len], &mut h)
        })?;

        // Scatter vision `pooler_output` into `<|image_pad|>` runs.
        if let Some(vis) = vision {
            scatter_vision_runs(ctx, &mut h, &vis.pooler_output, &seq.image_pad_runs, false)?;
        }

        // Pre-allocate persistent per-layer prefix K/V caches `[1, prefix_len, kv_heads, hd]`.
        let num_layers = cfg.text.num_hidden_layers;
        let mut k_layers = Vec::with_capacity(num_layers);
        let mut v_layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_layers.push(ctx.alloc_persistent([1, prefix_len, kv_heads, hd], DType::Bf16)?);
            v_layers.push(ctx.alloc_persistent([1, prefix_len, kv_heads, hd], DType::Bf16)?);
        }

        // Stream through 36 decoder layers once, extracting prefix K/V and adding DeepStack
        // visual features after layers `0, 1, 2`.
        self.weights.layers.for_each(ctx, None, |c, idx, layer| {
            layer.forward_prefix(c, idx, &mut h, &rope_prefix, &mut k_layers[idx], &mut v_layers[idx])?;
            if let Some(vis) = vision
                && idx < vis.deepstack_features.len()
            {
                scatter_vision_runs(
                    c,
                    &mut h,
                    &vis.deepstack_features[idx],
                    &seq.image_pad_runs,
                    true,
                )?;
            }
            Ok(())
        })?;

        Ok(CachedPrefix {
            prefix_len,
            k_layers,
            v_layers,
            rope_denoise,
        })
    }

    /// Execute end-to-end HiDream-O1 generation (`generate` or `generate_turbo`).
    pub fn generate(
        &mut self,
        params: &HiDreamO1GenerateParams,
        on_step: impl FnMut(usize, usize),
        is_cancelled: impl Fn() -> bool,
    ) -> Result<HiDreamO1GenerateOutput> {
        self.generate_with_taps(params, None, on_step, is_cancelled)
    }

    /// Execute end-to-end HiDream-O1 generation with optional [`HiDreamParityTaps`] capture (`cr-420`).
    pub fn generate_with_taps(
        &mut self,
        params: &HiDreamO1GenerateParams,
        mut parity_taps: Option<&mut HiDreamParityTaps>,
        mut on_step: impl FnMut(usize, usize),
        is_cancelled: impl Fn() -> bool,
    ) -> Result<HiDreamO1GenerateOutput> {
        let cfg = self.weights.config.clone();
        let patch = cfg.patch_size;
        let vis_step = cfg.vision.patch_size * cfg.vision.spatial_merge_size;

        // 1. Resolve output size, prepared references, and layout canvas (if any boxes).
        let layout = prepare_layout(
            &params.pictures,
            params.aspect_ratio,
            params.megapixels,
            params.explicit_size,
            patch as u32,
        )?;
        let (width, height) = (layout.width, layout.height);
        let rows = (height as usize) / patch;
        let cols = (width as usize) / patch;
        let n_target = rows * cols;
        let patch_dim = cfg.patch_dim();

        // 2. Resolve sampling recipe, CFG, and negative prompt.
        let (recipe, guidance, negative, interval) =
            Self::resolve_sampling(params, layout.has_boxes);

        // 3. Prepare condition images for the vision tower (only when references exist!).
        let has_refs = !layout.references.is_empty();
        if has_refs {
            self.ensure_vision_loaded()?;
        }

        let condition_images: Vec<RgbImage> = if has_refs {
            layout
                .references
                .iter()
                .map(|r| {
                    condition_image_with_side(
                        r,
                        layout.references.len(),
                        cfg.vision.condition_image_size,
                        vis_step,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let vision_inputs = if has_refs {
            Some(preprocess_condition_images(&condition_images, &cfg.vision)?)
        } else {
            None
        };
        let cond_merged_grids: Vec<(usize, usize, usize)> = vision_inputs
            .as_ref()
            .map_or_else(Vec::new, |vi| vi.merged_grids.clone());
        let ref_patch_grids: Vec<(usize, usize)> = layout
            .references
            .iter()
            .map(|r| (r.height / patch, r.width / patch))
            .collect();

        let captions: Vec<&str> = match negative.as_deref() {
            Some(neg) => vec![params.prompt.as_str(), neg],
            None => vec![params.prompt.as_str()],
        };
        let sequences: Vec<HiDreamSequence> = captions
            .iter()
            .map(|cap| {
                build_sequence(
                    &self.tokenizer,
                    cap,
                    &cond_merged_grids,
                    &ref_patch_grids,
                    rows,
                    cols,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let mut ctx = StepCtx::with_engine(Arc::clone(&self.engine), self.scratch_bytes)?
            .with_quant_policy(self.quant_policy.clone())
            .with_attn_policy(self.attn_policy.clone());

        // 4. Stage 1a: Run stage-scoped Qwen3-VL vision tower ONCE (only when references exist!).
        let vision_out: Option<VisionOutputs> = if let Some(ref vi) = vision_inputs {
            let vis_mod = self
                .weights
                .visual
                .as_ref()
                .expect("vision tower loaded for reference request");
            Some(vis_mod.with_pinned(&ctx, |v| v.forward(&ctx, vi))?)
        } else {
            None
        };

        // 5. Stage 1b: Compute cached causal prefix K/V for cond (and uncond if CFG).
        let mut prefixes = Vec::with_capacity(sequences.len());
        for seq in &sequences {
            if is_cancelled() {
                return Ok(cancelled_output(width, height, params, layout.warnings));
            }
            prefixes.push(self.compute_prefix(&mut ctx, seq, vision_out.as_ref())?);
        }
        // Drop vision intermediate tensors before denoising loop to free VRAM.
        drop(vision_out);

        // 6. Pack reference patch rows once as BF16 `[1, N_refs, patch_dim]`.
        let n_refs: usize = ref_patch_grids.iter().map(|&(rh, rw)| rh * rw).sum();
        let refs_tensor: Option<Tensor> = if n_refs > 0 {
            let mut ref_f32 = Vec::with_capacity(n_refs * patch_dim);
            for r in &layout.references {
                ref_f32.extend_from_slice(&rgb_image_to_patch_rows(r, patch)?);
            }
            let ref_bf16: Vec<u8> = ref_f32
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            Some(ctx.from_host_bf16(&ref_bf16, [1, n_refs, patch_dim])?)
        } else {
            None
        };

        // 7. Initial noise (`seed + 1` legacy or `Noise::torch_cpu` parity, scaled by `recipe.noise_scale()`).
        let mut rng = HiDreamRng::from_seed(params.seed);
        let scale = recipe.noise_scale();
        let raw_noise = match self.noise_source {
            HiDreamNoiseSource::HiDreamRngLegacy => {
                rng.randn_f32(3 * (height as usize) * (width as usize))
            }
            HiDreamNoiseSource::TorchCpu => {
                Noise::torch_cpu(params.seed).randn_f32(3 * (height as usize) * (width as usize))
            }
        };
        let init_chw: Vec<f32> = raw_noise.into_iter().map(|v| v * scale).collect();
        let init_rows_f32 = chw_to_patch_rows(&init_chw, height as usize, width as usize, patch)?;
        // Upstream casts initial noise to BF16 before step 0 (`z = to_rows(noise[0].to(bf16))`).
        let mut z_bf16_bytes: Vec<u8> = init_rows_f32
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let mut z_f32: Vec<f32> = z_bf16_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| strassen::scheduler::bf16_bits_to_f32(u16::from_le_bytes(b)))
            .collect();

        let mut sampler = HiDreamSampler::from_recipe(recipe);
        let timesteps: Vec<i64> = sampler.timesteps().to_vec();
        let total_steps = timesteps.len();
        let guided_steps = if interval {
            (HIDREAM_O1_GUIDED * (total_steps as f64)).round_ties_even() as usize
        } else {
            total_steps
        };

        // Persistent fixed-VA buffers for `StepGraph` capture across denoising steps.
        let denoise_seq = 1 + n_target + n_refs;
        let d = cfg.text.hidden_size;
        let mut z_buf = ctx.alloc_persistent([1, n_target, patch_dim], DType::Bf16)?;
        let mut t_sin_buf = ctx.alloc_persistent([1, cfg.timestep_frequencies], DType::Bf16)?;
        let mut h_init_buf = ctx.alloc_persistent([1, denoise_seq, d], DType::Bf16)?;
        let mut h_buf = ctx.alloc_persistent([1, denoise_seq, d], DType::Bf16)?;
        let mut x0_buf = ctx.alloc_persistent([1, n_target, patch_dim], DType::Bf16)?;

        // One `StepGraph` per prefix branch with distinct `slot_namespace` (cond = 0, uncond = 1)
        // keyed by complete structural [`GraphKey`] (`cr-416`, zero manual geometry hashing).
        let mut step_graphs = make_branch_step_graphs(self.use_graphs, prefixes.len());
        let attn_hash = hash_attention_policy(&self.attn_policy);
        let branch_ghs: Vec<u64> = prefixes
            .iter()
            .enumerate()
            .map(|(b_idx, p)| {
                build_branch_graph_key(
                    self.instance_id,
                    b_idx,
                    params.turbo,
                    p.prefix_len,
                    n_target,
                    n_refs,
                    d,
                    attn_hash,
                )
                .fingerprint()
            })
            .collect();

        // 8. Stage 2: Denoising loop with cooperative `StepYieldGate` on every step.
        let _plan_guard = self.engine.denoise_plan_guard();
        let yield_gate = self.yield_gate.clone();
        let cancel_token = self.cancel_token.clone();
        let _yield_loop_guard = yield_gate.as_ref().map(|g| g.enter_loop());
        let mut steps_executed = 0usize;
        for (step_idx, &step_t_int) in timesteps.iter().enumerate() {
            if is_cancelled() {
                return Ok(cancelled_output(width, height, params, layout.warnings));
            }
            ctx.begin_step();

            let t_val = (step_t_int as f32) / 1000.0;
            let sigma = t_val.max(HIDREAM_O1_T_EPS);
            let t_model = 1.0 - t_val;

            ctx.upload_bf16_into(&mut z_buf, &z_bf16_bytes)?;
            let t_sin_bytes = self.weights.heads.sinusoidal_bf16(t_model);
            ctx.upload_bf16_into(&mut t_sin_buf, &t_sin_bytes)?;

            // Compute shared `[t_emb, x_emb]` once per step into persistent `h_init_buf`
            // (identical for cond & uncond branches, zero per-step persistent VRAM allocations).
            self.weights.heads.with_pinned(&ctx, |heads| {
                ctx.scope(|s| {
                    let t_emb = heads.embed_timestep(s, &t_sin_buf)?;
                    let inputs = match &refs_tensor {
                        Some(r) => cat(s, &[&z_buf, r], 1)?,
                        None => z_buf.clone(),
                    };
                    let x_emb = heads.embed_patches(s, &inputs)?;
                    let combined = cat(s, &[&t_emb, &x_emb], 1)?;
                    copy_into(s, &combined, &mut h_init_buf)
                })
            })?;

            let active_branches = if prefixes.len() == 2 && step_idx < guided_steps {
                2
            } else {
                1
            };

            let mut velocities: Vec<Vec<f32>> = Vec::with_capacity(active_branches);
            for branch in 0..active_branches {
                copy_into(&ctx, &h_init_buf, &mut h_buf)?;
                let pref = &prefixes[branch];
                let gh = branch_ghs[branch];
                let sg = &mut step_graphs[branch];

                self.weights.layers.for_each_with_geometry(
                    &mut ctx,
                    gh,
                    Some(sg),
                    |c, layer_idx, layer| {
                        layer.forward_denoise(
                            c,
                            layer_idx,
                            step_idx,
                            total_steps,
                            &mut h_buf,
                            &pref.rope_denoise,
                            &pref.k_layers[layer_idx],
                            &pref.v_layers[layer_idx],
                        )
                    },
                )?;

                self.weights.heads.with_pinned(&ctx, |heads| {
                    let h_target = h_buf.narrow(1, 1, n_target)?;
                    heads.project_pixels(&ctx, &h_target, &mut x0_buf)
                })?;

                let x0_f32 = ctx.to_host_f32(&x0_buf)?;
                let inv_sigma = 1.0 / sigma;
                let vel: Vec<f32> = x0_f32
                    .iter()
                    .zip(z_f32.iter())
                    .map(|(&x0_v, &z_v)| (x0_v - z_v) * inv_sigma)
                    .collect();
                velocities.push(vel);
            }

            // Named CFG blend (`CfgArgs`, never positional) & negated flow (`-velocity`) into sampler.
            let guided_vel: Vec<f32> = if velocities.len() == 2 {
                let mut blended = vec![0.0_f32; velocities[0].len()];
                cfg_blend_slice_f32(
                    CfgArgs {
                        cond: &velocities[0],
                        uncond: &velocities[1],
                        scale: guidance,
                    },
                    &mut blended,
                )?;
                blended
            } else {
                velocities.swap_remove(0)
            };
            if step_idx == 0
                && let Some(taps) = parity_taps.as_deref_mut()
            {
                taps.v_step0 = Some((vec![1, n_target, patch_dim], guided_vel.clone()));
            }
            let neg_flow: Vec<f32> = guided_vel.iter().map(|&v| -v).collect();

            let z_next_f32 = sampler.step(step_idx, &neg_flow, &z_f32, &mut rng)?;
            // Upstream casts `z` back to BF16 between steps.
            z_bf16_bytes.clear();
            z_bf16_bytes.reserve(z_next_f32.len() * 2);
            z_f32.clear();
            for &v in &z_next_f32 {
                let bits = f32_to_bf16_bits(v);
                z_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
                z_f32.push(strassen::scheduler::bf16_bits_to_f32(bits));
            }

            steps_executed += 1;
            on_step(step_idx + 1, total_steps);

            if let Some(ref gate) = yield_gate
                && step_idx + 1 < total_steps
            {
                let allow_plan_activate = !self.use_graphs || step_idx >= 1;
                let engine = Arc::clone(&self.engine);
                let loras = Arc::clone(ctx.loras());
                gate.maybe_yield_at_step_boundary_with(
                    step_idx,
                    cancel_token.as_deref(),
                    &mut self.weights.layers,
                    |layers| {
                        engine.sync_compute()?;
                        layers.deactivate_plan();
                        Ok(engine.reclaim_own_vmm_weights() as u64)
                    },
                    |layers| layers.resume_plan(&loras, allow_plan_activate),
                )?;
            }
        }
        drop(_yield_loop_guard);

        if let Some(taps) = parity_taps {
            taps.latent_final = Some((vec![1, n_target, patch_dim], z_f32.clone()));
        }

        // 9. Unpatch pixel-space output directly into RGB8 & PNG (no VAE!).
        let image = patch_rows_to_rgb_image(&z_f32, height as usize, width as usize, patch)?;
        let png_bytes = encode_png_rgb(&image.data, width, height)
            .map_err(|e| Error::Media(format!("encode_png_rgb: {e}")))?;

        Ok(HiDreamO1GenerateOutput {
            image,
            png_bytes,
            width,
            height,
            seed: params.seed,
            prompt: params.prompt.clone(),
            steps_executed,
            warnings: layout.warnings,
            cancelled: false,
        })
    }
}

/// Build a structural [`GraphKey`] (`cr-416`) for one HiDream-O1 denoise branch.
#[allow(clippy::too_many_arguments)]
pub fn build_branch_graph_key(
    instance_id: u64,
    branch_idx: usize,
    turbo: bool,
    prefix_len: usize,
    n_target: usize,
    n_refs: usize,
    hidden_size: usize,
    attn_policy_hash: u64,
) -> GraphKey {
    let tag = match (turbo, branch_idx) {
        (true, _) => "dev_distilled",
        (false, 0) => "full_cond",
        (false, _) => "full_uncond",
    };
    let mut segs = vec![
        RefSegmentMeta {
            role_tag: 1,
            token_len: prefix_len,
            start_offset: 0,
        },
        RefSegmentMeta {
            role_tag: 2,
            token_len: n_target,
            start_offset: prefix_len + 1,
        },
    ];
    if n_refs > 0 {
        segs.push(RefSegmentMeta {
            role_tag: 3,
            token_len: n_refs,
            start_offset: prefix_len + 1 + n_target,
        });
    }
    segs.push(RefSegmentMeta {
        role_tag: 0x4844_0000 | (branch_idx as u32),
        token_len: hidden_size,
        start_offset: 0,
    });
    let regime = ExecutionRegime::new(tag).with_segments(segs);
    GraphKey::builder(0, branch_idx as u16)
        .model_instance_id(instance_id)
        .regime(&regime)
        .attention_policy_hash(attn_policy_hash)
        .build()
}

fn hash_attention_policy(policy: &AttentionPolicy) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let repr = format!("{policy:?}");
    let mut h = FNV_OFFSET;
    for &b in repr.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Construct per-branch [`StepGraph`] instances with distinct `slot_namespace` (`0, 1, ...`)
/// so CFG cond/uncond CUDA graphs never collide in `GraphSlotTable::resolve`.
pub(crate) fn make_branch_step_graphs(use_graphs: bool, branch_count: usize) -> Vec<StepGraph> {
    (0..branch_count)
        .map(|branch| StepGraph::with_slot_namespace(use_graphs, branch as u16))
        .collect()
}

/// Scatter (overwrite or add) `[N_vis, D]` visual rows into `[1, S, D]` hidden states at
/// contiguous `<|image_pad|>` runs `(start, len)`.
fn scatter_vision_runs(
    ctx: &StepCtx,
    h: &mut Tensor,
    vis: &Tensor,
    runs: &[(usize, usize)],
    additive: bool,
) -> Result<()> {
    let total_run_len: usize = runs.iter().map(|&(_, len)| len).sum();
    let vis_rows = vis.dim(0)?;
    let d = vis.dim(1)?;
    if total_run_len != vis_rows {
        return Err(Error::Config(format!(
            "scatter_vision_runs: image_pad total length ({total_run_len}) != vision tokens ({vis_rows})"
        )));
    }
    let mut src_off = 0usize;
    for &(dst_start, len) in runs {
        if len == 0 {
            continue;
        }
        let src_slice = vis.narrow(0, src_off, len)?.view([1, len, d])?;
        let mut dst_slice = h.narrow(1, dst_start, len)?;
        if additive {
            add_in_place(ctx, &mut dst_slice, &src_slice)?;
        } else {
            copy_into(ctx, &src_slice, &mut dst_slice)?;
        }
        src_off += len;
    }
    Ok(())
}

fn cancelled_output(
    width: u32,
    height: u32,
    params: &HiDreamO1GenerateParams,
    warnings: Vec<String>,
) -> HiDreamO1GenerateOutput {
    HiDreamO1GenerateOutput {
        image: RgbImage {
            width: 0,
            height: 0,
            data: Vec::new(),
        },
        png_bytes: Vec::new(),
        width,
        height,
        seed: params.seed,
        prompt: params.prompt.clone(),
        steps_executed: 0,
        warnings,
        cancelled: true,
    }
}
