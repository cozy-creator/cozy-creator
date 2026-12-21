//! Single platform authoring framework (`ImageDiffusionModel` + `ImagePipeline<M>`) implementing
//! [`ModelPlugin`] ONCE for all image diffusion models.

#![forbid(unsafe_code)]

use std::{any::Any, cell::Cell, collections::BTreeMap, sync::Arc};
use cozy_plugin_spec::{ImageFormat, ModelInputs, ModelOutput, ModelSpec, OutputArtifact, StagedInputs};
use serde_json::{Value, json};
use strassen::adapter::{AttentionPolicy, InferenceProfile, LoraSet, ModelWorkload, QuantPolicy};
use strassen::diffusion::{CfgArgs, DiffusionSolver, PredictionKind, SigmaScheduleSpec, SolverKind, TimestepSchedule, cfg_blend_f32, cfg_blend_f32_or_bf16};
use strassen::noise::Noise;
use strassen::plan::{DevicePrepPlan, MapWorkspaceResolver};
use strassen::{DType, DenoiseGeometry, Engine, QuantLane, StepCtx, Tensor, WeightLoader, nn};
use strassen_media::image::{RgbImage, RgbaImage};
use tensorfs::store::Checkpoint;

use crate::ctx::{BoundReferenceRecord, NoopProgressSink, RunCtx};
use crate::denoise::{DenoiseConfig, DenoiseLoop, DenoiseStepOutput, SlotPool, StepVerifierSchedule};
use crate::error::{ModelError, Result};
use crate::output::{ImageTaps, emit_rgb8_image, emit_rgba8_image_with_taps};
use crate::plugin::{CompanionSlotSpec, DryRunOptions, ModelPlugin, ModelSession, PrepareMeta, PreparedInvocation, WarmSessionKeySpec, dry_run_weight_loader};
use crate::prepare::{check_retired_fields, normalize_reference_maps};
use crate::preview::LatentRgbPreviewer;
use crate::text_encoder::{TextEncodeOutput, TextEncodeRequest, TextEncoderService};
use crate::vae::{VaeExecutionHelper, VaeHandle};
use crate::vae_window::ReferenceMemo;
use crate::weights::{WeightSlots, open_component_loader};

/// Optional [`WeightSlots`] resource key injecting a pre-built [`StepVerifierSchedule`].
pub const STEP_VERIFIER_RESOURCE_KEY: &str = "image_pipeline.step_verifier";
const SLOT_LATENT: &str = "image_pipeline.latent";
const SLOT_CFG_COND: &str = "image_pipeline.cfg_cond";
const SLOT_CFG_UNCOND: &str = "image_pipeline.cfg_uncond";

/// Alias for [`StagedInputs`] matching model-author terminology.
pub type StagedAssets = StagedInputs;

/// Classifier-free guidance mode declared by an [`ImageDiffusionModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CfgMode { #[default] None, Standard, Embedded, DualGuidance }

/// Normalized wire invocation passed to [`ImageDiffusionModel::prepare_request`].
#[derive(Debug, Clone)]
pub struct PluginRequest<'a> { pub entrypoint: &'a str, pub payload: Value, pub meta: &'a PrepareMeta }

/// Common execution plan extracted from a model's [`ImageDiffusionModel::Prepared`] request.
#[derive(Debug, Clone)]
pub struct ImagePlan {
    pub entrypoint: String, pub prompt: String, pub negative_prompt: Option<String>,
    pub width: u32, pub height: u32, pub steps: usize, pub seed: u64,
    pub guidance_scale: f32, pub secondary_guidance_scale: Option<f32>, pub num_images: u32,
    pub format: ImageFormat, pub cfg_mode: CfgMode, pub turbo: bool, pub geometry: DenoiseGeometry,
    pub text_pre_encode: Option<TextEncodeRequest>, pub lora_activations: BTreeMap<String, f32>,
    pub session_key_tags: BTreeMap<String, String>, pub features: BTreeMap<String, Value>,
    pub adjustments: Vec<Value>, pub references: Vec<BoundReferenceRecord>,
}
impl ImagePlan {
    pub fn new(entrypoint: impl Into<String>, prompt: impl Into<String>, width: u32, height: u32, steps: usize, seed: u64) -> Self {
        Self {
            entrypoint: entrypoint.into(), prompt: prompt.into(), negative_prompt: None, width, height, steps: steps.max(1), seed,
            guidance_scale: 1.0, secondary_guidance_scale: None, num_images: 1, format: ImageFormat::Webp, cfg_mode: CfgMode::None,
            turbo: false, geometry: DenoiseGeometry::image(width, height), text_pre_encode: None, lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(), features: BTreeMap::new(), adjustments: Vec::new(), references: Vec::new(),
        }
    }
    pub fn with_guidance(mut self, guidance_scale: f32, cfg_mode: CfgMode) -> Self { self.guidance_scale = guidance_scale; self.cfg_mode = cfg_mode; self }
    pub fn with_format(mut self, format: ImageFormat) -> Self { self.format = format; self }
    pub fn with_geometry(mut self, geometry: DenoiseGeometry) -> Self { self.geometry = geometry; self }
    pub fn with_text_pre_encode(mut self, req: TextEncodeRequest) -> Self { self.text_pre_encode = Some(req); self }
    pub fn with_lora_activation(mut self, slot: impl Into<String>, strength: f32) -> Self { self.lora_activations.insert(slot.into(), strength); self }
    pub fn with_turbo(mut self, turbo: bool) -> Self { self.turbo = turbo; self }
}

/// Decoded image buffer returned by [`ImageDiffusionModel::decode_output`].
#[derive(Debug, Clone)]
pub enum DecodedOutputImage { Rgb(RgbImage), Rgba { image: RgbaImage, keep_alpha: bool } }
impl From<RgbImage> for DecodedOutputImage { fn from(image: RgbImage) -> Self { Self::Rgb(image) } }

/// Context passed into [`ImageDiffusionModel::load_weights`] for both live loading and `Engine::dry_run`.
pub struct LoadCtx<'a> { engine: Arc<Engine>, weights: &'a WeightSlots, quant_policy: QuantPolicy, warm_key: Option<&'a WarmSessionKeySpec> }
impl<'a> LoadCtx<'a> {
    pub fn new(engine: Arc<Engine>, weights: &'a WeightSlots, quant_policy: QuantPolicy, warm_key: Option<&'a WarmSessionKeySpec>) -> Self { Self { engine, weights, quant_policy, warm_key } }
    #[inline] pub fn engine(&self) -> &Arc<Engine> { &self.engine }
    #[inline] pub fn weights(&self) -> &'a WeightSlots { self.weights }
    #[inline] pub fn quant_policy(&self) -> &QuantPolicy { &self.quant_policy }
    #[inline] pub fn warm_key(&self) -> Option<&'a WarmSessionKeySpec> { self.warm_key }
    #[inline] pub fn is_dry_run(&self) -> bool { self.engine.is_dry_run() }
    #[inline] pub fn vram_budget_bytes(&self) -> u64 { self.engine.vram_budget_bytes() }
    pub fn resource<T: Any + Send + Sync + 'static>(&self, key: &str) -> Option<Arc<T>> { self.weights.resource::<T>(key) }
    pub fn checkpoint(&self, slot_names: &[&str]) -> Option<&Arc<Checkpoint>> { slot_names.iter().find_map(|s| self.weights.checkpoint(s)) }
    pub fn open_loader(&self, slot_names: &[&str], component: &str) -> Result<WeightLoader> { self.open_loader_with_policy(slot_names, component, self.quant_policy.clone()) }
    pub fn open_loader_with_policy(&self, slot_names: &[&str], component: &str, policy: QuantPolicy) -> Result<WeightLoader> {
        if self.engine.is_dry_run() { return dry_run_weight_loader(&self.engine, self.weights, slot_names, component); }
        for &slot in slot_names { if let Some(loader) = self.weights.loader(slot) { return Ok((**loader).clone()); } }
        if let Some(ckpt) = self.checkpoint(slot_names) { return Ok(open_component_loader(&self.engine, ckpt, component, policy)?.with_vram_budget(self.engine.vram_budget_bytes(), 512 * 1024 * 1024)); }
        Err(ModelError::Weights(format!("missing weight slot (tried {slot_names:?}) for component `{component}`")))
    }
}

/// Pure math + declarative specification trait implemented by every image diffusion model crate.
pub trait ImageDiffusionModel: Send + Sync + 'static {
    type Inputs: ModelInputs + Send + 'static;
    type Prepared: Clone + Send + Sync + 'static;
    type Weights: Send + 'static;
    type Conditioning: Send + 'static;
    type StepState: Send + 'static;

    fn spec(&self) -> &'static ModelSpec;
    fn plugin_id(&self) -> &'static str { self.spec().id }
    fn prepare_inputs(&self, inputs: Self::Inputs, meta: &PrepareMeta) -> Result<Self::Prepared>;
    fn prepare_request(&self, req: &PluginRequest<'_>) -> Result<Self::Prepared> {
        let ep = if req.entrypoint.is_empty() { Self::Inputs::ENTRYPOINT } else { req.entrypoint };
        if ep != Self::Inputs::ENTRYPOINT { return Err(ModelError::InvalidInput(format!("plugin `{}` does not support entrypoint `{ep}` (expected `{}`)", self.plugin_id(), Self::Inputs::ENTRYPOINT))); }
        check_retired_fields(self.spec(), ep, &req.payload)?;
        let mut payload = if req.payload.is_null() { Value::Object(Default::default()) } else { req.payload.clone() };
        normalize_reference_maps(&mut payload);
        self.prepare_inputs(Self::Inputs::from_wire_value(payload)?, req.meta)
    }
    fn plan(&self, prepared: &Self::Prepared) -> ImagePlan;
    fn resolve_staged(&self, _prepared: &mut Self::Prepared, _staged: &StagedAssets) -> Result<()> { Ok(()) }
    fn dry_run_prepared(&self, geom: &DenoiseGeometry) -> Result<Self::Prepared> {
        let meta = PrepareMeta::default();
        for payload in [json!({"prompt": ""}), json!({})] { if let Ok(p) = self.prepare_request(&PluginRequest { entrypoint: Self::Inputs::ENTRYPOINT, payload, meta: &meta }) { return Ok(p); } }
        Err(ModelError::InvalidInput(format!("plugin `{}` must override `dry_run_prepared` for {}x{}", self.plugin_id(), geom.width, geom.height)))
    }
    fn load_weights(&self, ctx: &mut LoadCtx<'_>) -> Result<Self::Weights>;
    fn encode_conditioning(&self, ctx: &mut RunCtx<'_>, prepared: &Self::Prepared, weights: &mut Self::Weights) -> Result<Self::Conditioning>;
    fn dry_run_conditioning(&self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &mut Self::Weights, prepared: &Self::Prepared) -> Result<Self::Conditioning> {
        let (te, w, staged, mut sink) = (DryRunTextEncoder { text_tokens: geom.text_tokens.max(1) as usize }, WeightSlots::new(), StagedInputs::default(), NoopProgressSink);
        let sc = StepCtx::with_engine(Arc::clone(ctx.engine()), 64 * 1024)?;
        let mut rc = RunCtx::new(Arc::clone(ctx.engine()), sc, &w, &te, &staged, &mut sink, crate::oracle::TapRecorder::disabled(), None, Arc::new(Default::default()));
        self.encode_conditioning(&mut rc, prepared, weights)
    }
    fn conditioning_cache_key(&self, _prepared: &Self::Prepared) -> Option<String> { None }
    fn conditioning_byte_size(&self, _cond: &Self::Conditioning) -> usize { 1024 * 1024 }
    fn build_schedule(&self, prepared: &Self::Prepared, cond: &Self::Conditioning) -> Result<(SigmaScheduleSpec, SolverKind)>;
    fn customize_schedule(&self, _prepared: &Self::Prepared, _cond: &Self::Conditioning, schedule: TimestepSchedule) -> Result<TimestepSchedule> { Ok(schedule) }
    fn configure_solver(&self, _prepared: &Self::Prepared, _cond: &Self::Conditioning, solver: DiffusionSolver) -> Result<DiffusionSolver> { Ok(solver) }
    fn init_latents(&self, ctx: &mut StepCtx, prepared: &Self::Prepared, cond: &Self::Conditioning, sigmas: &[f64]) -> Result<(Tensor, Self::StepState)>;
    fn init_latents_for_image(&self, ctx: &mut StepCtx, prepared: &Self::Prepared, cond: &Self::Conditioning, sigmas: &[f64], _image_index: u32) -> Result<(Tensor, Self::StepState)> { self.init_latents(ctx, prepared, cond, sigmas) }
    #[allow(clippy::too_many_arguments)]
    fn forward_step(&self, ctx: &mut StepCtx, weights: &mut Self::Weights, latents: &Tensor, sigma: f64, step_index: usize, cond: &Self::Conditioning, state: &mut Self::StepState) -> Result<Tensor>;
    #[allow(clippy::too_many_arguments)]
    fn forward_step_uncond(&self, ctx: &mut StepCtx, weights: &mut Self::Weights, latents: &Tensor, sigma: f64, step_index: usize, cond: &Self::Conditioning, state: &mut Self::StepState) -> Result<Tensor> { self.forward_step(ctx, weights, latents, sigma, step_index, cond, state) }
    #[allow(clippy::too_many_arguments)]
    fn forward_step_secondary(&self, ctx: &mut StepCtx, weights: &mut Self::Weights, latents: &Tensor, sigma: f64, step_index: usize, cond: &Self::Conditioning, state: &mut Self::StepState) -> Result<Tensor> { self.forward_step_uncond(ctx, weights, latents, sigma, step_index, cond, state) }
    #[allow(clippy::too_many_arguments)]
    fn custom_step_update(&self, _ctx: &mut StepCtx, _weights: &mut Self::Weights, _latent_f32: &mut [f32], _pred: &Tensor, _sigma_now: f64, _sigma_next: f64, _step_index: usize, _prepared: &Self::Prepared, _cond: &Self::Conditioning, _state: &mut Self::StepState) -> Result<bool> { Ok(false) }
    fn on_after_denoise(&self, _ctx: &mut RunCtx<'_>, _weights: &mut Self::Weights, _latents: &mut Tensor, _prepared: &Self::Prepared, _cond: &Self::Conditioning, _state: &mut Self::StepState) -> Result<()> { Ok(()) }
    fn vae(&self, _weights: &Self::Weights) -> Option<VaeHandle> { None }
    fn vae_helper(&self) -> VaeExecutionHelper { VaeExecutionHelper::default() }
    fn previewer(&self) -> Option<LatentRgbPreviewer> { None }
    fn preview_every(&self) -> Option<usize> { Some(4) }
    fn decode_latents(&self, ctx: &mut RunCtx<'_>, weights: &mut Self::Weights, latents: &Tensor, _prepared: &Self::Prepared, _state: &mut Self::StepState) -> Result<RgbImage> {
        let vae = self.vae(weights).ok_or_else(|| ModelError::Weights(format!("plugin `{}` must implement `vae()` or override `decode_latents()`", self.plugin_id())))?;
        self.vae_helper().decode_to_rgb_image(ctx, &vae, latents)
    }
    fn decode_output(&self, ctx: &mut RunCtx<'_>, weights: &mut Self::Weights, latents: &Tensor, prepared: &Self::Prepared, state: &mut Self::StepState) -> Result<DecodedOutputImage> { Ok(self.decode_latents(ctx, weights, latents, prepared, state)?.into()) }
    fn post_decode_image(&self, _ctx: &mut RunCtx<'_>, image: DecodedOutputImage, _prepared: &Self::Prepared, _state: &mut Self::StepState) -> Result<DecodedOutputImage> { Ok(image) }
    fn suspend_weights(&self, _weights: &mut Self::Weights) {}
    fn resume_weights(&self, _weights: &mut Self::Weights, _loras: &Arc<LoraSet>, _allow_prefetch: bool) -> Result<()> { Ok(()) }
    fn dominant_lane(&self, _weights: &Self::Weights) -> QuantLane { QuantLane::Bf16 }
    fn companion_specs(&self) -> &'static [&'static ModelSpec] { &[] }
    fn companion_slots(&self) -> &'static [CompanionSlotSpec] { &[] }
    fn manages_own_adapters(&self) -> bool { false }
    fn is_excluded_adapter_slot(&self, _slot_name: &str) -> bool { false }
    fn resolve_entrypoint_alias(&self, _app: &str, _ep: &str, _payload: &Value) -> Option<&'static str> { None }
    fn default_profile(&self, _prepared: &Self::Prepared) -> InferenceProfile { InferenceProfile::Quality }
    fn warm_session_key(&self, _prepared: &Self::Prepared, _weights: &WeightSlots, _profile: InferenceProfile) -> Option<WarmSessionKeySpec> { None }
    fn validate_before_load(&self, _prepared: &Self::Prepared, _weights: &WeightSlots) -> Result<()> { Ok(()) }
}

/// Warm [`ModelSession`] owned by [`ImagePipeline<M>`]. `engine` drops LAST for GPU safety.
pub struct ImagePipelineSession<M: ImageDiffusionModel> {
    pub weights: M::Weights, pub slots: SlotPool,
    conditioning_memo: ReferenceMemo<String, M::Conditioning>, loras: Arc<LoraSet>, engine: Arc<Engine>,
}
impl<M: ImageDiffusionModel> ModelSession for ImagePipelineSession<M> {
    fn engines(&self) -> Vec<Arc<Engine>> { vec![Arc::clone(&self.engine)] }
    fn set_loras(&mut self, loras: Arc<LoraSet>) -> Result<()> { let _ = self.engine.sync_compute(); self.loras = loras; Ok(()) }
    fn release_scratch(&mut self) { let _ = self.engine.sync_compute(); self.slots.clear(); self.conditioning_memo.clear(); self.engine.release_ephemeral_buffers(); }
    fn as_any_mut(&mut self) -> &mut dyn Any { self }
}

/// Platform image-diffusion [`ModelPlugin`] wrapper eliminating per-model runtime boilerplate.
#[derive(Debug, Clone)]
pub struct ImagePipeline<M: ImageDiffusionModel> { model: M, use_cuda_graphs: bool, verify_step0: bool }
impl<M: ImageDiffusionModel> ImagePipeline<M> {
    pub fn new(model: M) -> Self { Self { model, use_cuda_graphs: true, verify_step0: false } }
    pub fn with_cuda_graphs(mut self, enabled: bool) -> Self { self.use_cuda_graphs = enabled; self }
    pub fn with_step_verification(mut self, enabled: bool) -> Self { self.verify_step0 = enabled; self }
    #[inline] pub fn model(&self) -> &M { &self.model }

    fn build_prepared_invocation(&self, prepared: M::Prepared) -> PreparedInvocation {
        let plan = self.model.plan(&prepared);
        let mut features = plan.features;
        for (k, v) in [("width", json!(plan.width)), ("height", json!(plan.height)), ("steps", json!(plan.steps)), ("guidance_scale", json!(plan.guidance_scale)), ("seed", json!(plan.seed)), ("num_images", json!(plan.num_images)), ("output_format", json!(plan.format.as_str()))] { features.entry(k.into()).or_insert(v); }
        PreparedInvocation { entrypoint: plan.entrypoint, request: Box::new(prepared), features, geometry: Some(plan.geometry), adjustments: plan.adjustments, text_pre_encode: plan.text_pre_encode, turbo: plan.turbo, variant_override: None, lora_activations: plan.lora_activations, session_key_tags: plan.session_key_tags }
    }

    fn preallocate_cfg_slots(sc: &StepCtx, slots: &mut SlotPool, plan: &ImagePlan, shape: &[usize], dtype: DType) -> Result<()> {
        match plan.cfg_mode {
            CfgMode::Standard if plan.guidance_scale > 1.0 => {
                let _ = slots.allocate_or_reuse(sc, SLOT_CFG_COND, shape, dtype)?;
            }
            CfgMode::DualGuidance => {
                let _ = slots.allocate_or_reuse(sc, SLOT_CFG_COND, shape, dtype)?;
                let _ = slots.allocate_or_reuse(sc, SLOT_CFG_UNCOND, shape, dtype)?;
            }
            CfgMode::None | CfgMode::Embedded | CfgMode::Standard => {}
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_prediction(&self, sc: &mut StepCtx, slots: &mut SlotPool, w: &mut M::Weights, lat: &Tensor, sigma: f64, idx: usize, plan: &ImagePlan, cond: &M::Conditioning, st: &mut M::StepState) -> Result<Tensor> {
        let c_pred = sc.run_step("denoise.cond", &[lat], |s| self.model.forward_step(s, w, lat, sigma, idx, cond, st).map_err(map_model_to_strassen))?;
        match plan.cfg_mode {
            CfgMode::None | CfgMode::Embedded => Ok(c_pred),
            CfgMode::Standard if plan.guidance_scale <= 1.0 => Ok(c_pred),
            CfgMode::Standard => {
                let (mut c_buf, _) = slots.allocate_or_reuse(sc, SLOT_CFG_COND, c_pred.shape(), c_pred.dtype())?;
                nn::copy_into(sc, &c_pred, &mut c_buf)?;
                let u = sc.run_step("denoise.uncond", &[lat], |s| self.model.forward_step_uncond(s, w, lat, sigma, idx, cond, st).map_err(map_model_to_strassen))?;
                Ok(cfg_blend_f32_or_bf16(sc, CfgArgs { cond: &c_buf, uncond: &u, scale: plan.guidance_scale })?)
            }
            CfgMode::DualGuidance => {
                let (mut c_buf, _) = slots.allocate_or_reuse(sc, SLOT_CFG_COND, c_pred.shape(), c_pred.dtype())?;
                nn::copy_into(sc, &c_pred, &mut c_buf)?;
                let u = sc.run_step("denoise.uncond", &[lat], |s| self.model.forward_step_uncond(s, w, lat, sigma, idx, cond, st).map_err(map_model_to_strassen))?;
                let (mut u_buf, _) = slots.allocate_or_reuse(sc, SLOT_CFG_UNCOND, u.shape(), u.dtype())?;
                nn::copy_into(sc, &u, &mut u_buf)?;
                let sec = sc.run_step("denoise.secondary", &[lat], |s| self.model.forward_step_secondary(s, w, lat, sigma, idx, cond, st).map_err(map_model_to_strassen))?;
                let mut base = cfg_blend_f32_or_bf16(sc, CfgArgs { cond: &sec, uncond: &u_buf, scale: plan.secondary_guidance_scale.unwrap_or(1.0) })?;
                let txt = cfg_blend_f32_or_bf16(sc, CfgArgs { cond: &c_buf, uncond: &sec, scale: plan.guidance_scale })?;
                nn::euler_step_in_place(sc, &mut base, &txt, 1.0)?;
                nn::euler_step_in_place(sc, &mut base, &sec, -1.0)?;
                Ok(base)
            }
        }
    }

    fn resolve_loras(&self, ctx: &RunCtx<'_>, sess_loras: &Arc<LoraSet>, plan: &ImagePlan) -> Result<Arc<LoraSet>> {
        let base = if !ctx.loras().is_empty() { Arc::clone(ctx.loras()) } else { Arc::clone(sess_loras) };
        if plan.lora_activations.is_empty() { return Ok(base); }
        let mut combined = LoraSet::empty();
        for ad in base.adapters() { combined.push(ad.clone()); }
        for (slot, &strength) in &plan.lora_activations {
            if let Some(ckpt) = ctx.weights().checkpoint_by_leaf(slot) { for ad in ctx.load_lora_checkpoint(self.model.plugin_id(), slot, ckpt, strength)?.adapters() { combined.push(ad.clone()); } }
        }
        Ok(Arc::new(combined))
    }

    fn execute_prepared(&self, ctx: &mut RunCtx<'_>, prepared: M::Prepared) -> Result<ModelOutput> {
        if ctx.is_cancelled() { return Err(ModelError::Cancelled); }
        let (plan, engine) = (self.model.plan(&prepared), Arc::clone(ctx.engine()));
        if ctx.session_mut().is_none() { let s = self.load_session(Arc::clone(&engine), ctx.weights())?; ctx.set_local_session(s); }
        let (dominant_lane, session_loras) = { let s = ctx.session_as_mut::<ImagePipelineSession<M>>()?; (self.model.dominant_lane(&s.weights), Arc::clone(&s.loras)) };
        let qp = ctx.quant_policy().clone();
        let mut ap = AttentionPolicy::from_table_for_lane(ModelWorkload::ImageDit, ctx.profile(), engine.arch(), qp.resolve_lane("", dominant_lane, engine.arch()));
        if let Some(b) = ctx.attention_backend() { ap = ap.with_validated_backend(b, engine.arch())?; }
        let (eff_loras, prev_loras) = (self.resolve_loras(ctx, &session_loras, &plan)?, Arc::clone(ctx.step_ctx().loras()));
        {
            let cancel = Arc::clone(ctx.cancellation());
            let sc = ctx.step_ctx_mut();
            sc.replace_quant_policy(qp); sc.replace_attn_policy(ap); sc.set_loras(Arc::clone(&eff_loras));
            sc.set_cancel(cancel); sc.set_cuda_graphs_enabled(self.use_cuda_graphs && engine.is_cuda());
            if !Arc::ptr_eq(&prev_loras, &eff_loras) { sc.invalidate_graphs(); }
            sc.begin_step();
        }
        let memo_key = self.model.conditioning_cache_key(&prepared);
        let cond = match memo_key.as_ref().and_then(|k| ctx.session_as_mut::<ImagePipelineSession<M>>().ok().and_then(|s| s.conditioning_memo.remove(k))) {
            Some(c) => c,
            None => { ctx.set_stage("encoding"); ctx.with_session_split(|sd, rc| self.model.encode_conditioning(rc, &prepared, &mut downcast_session::<M>(sd)?.weights)).ok_or_else(|| ModelError::Execution("ImagePipelineSession missing".into()))?? }
        };
        let (schedule_spec, solver_kind) = self.model.build_schedule(&prepared, &cond)?;
        let schedule = self.model.customize_schedule(&prepared, &cond, schedule_spec.build(plan.steps)?)?;
        let active_steps = schedule.steps();
        engine.set_planned_denoise_steps(Some(active_steps));
        let verifier = if let Some(s) = ctx.weights().resource::<StepVerifierSchedule>(STEP_VERIFIER_RESOURCE_KEY) { Some((*s).clone()) }
        else if self.verify_step0 {
            let pinv = self.build_prepared_invocation(prepared.clone());
            let opts = DryRunOptions::default().with_quant_policy(ctx.quant_policy().clone()).with_loras(Arc::clone(&eff_loras)).with_vram_budget_bytes(engine.vram_budget_bytes());
            let tape = self.build_dry_run_tape_with_options(engine.arch(), 1, 0, &plan.geometry, ctx.weights(), Some(&pinv), &opts)?;
            Some(StepVerifierSchedule::new(tape.clone(), DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1)))
        } else { None };
        let (prev_every, vae_helper, has_lin_prev) = (self.model.preview_every(), self.model.vae_helper(), self.model.previewer().is_some());
        let mut denoiser = DenoiseLoop::new(DenoiseConfig { preview_every: prev_every, world_size: ctx.ulysses_world_size() }).with_slots(std::mem::take(&mut ctx.session_as_mut::<ImagePipelineSession<M>>()?.slots));
        if let Some(p) = self.model.previewer() { denoiser = denoiser.with_previewer(p); }
        if let Some(v) = verifier { denoiser = denoiser.with_step_verifier_schedule(v); }
        let (num_images, total_steps_all) = (plan.num_images.max(1), (plan.num_images.max(1) as usize).saturating_mul(active_steps));
        let (mut artifacts, mut peak_vram_bytes, mut final_dims, mut final_has_alpha) = (Vec::with_capacity(num_images as usize), 0u64, (plan.width, plan.height), false);
        let run_res: Result<()> = (|| {
            for img_idx in 0..num_images {
                if ctx.is_cancelled() { return Err(ModelError::Cancelled); }
                let img_seed = plan.seed.wrapping_add(u64::from(img_idx));
                let mut solver = self.model.configure_solver(&prepared, &cond, DiffusionSolver::from_kind(solver_kind))?;
                let (init_t, mut state) = self.model.init_latents_for_image(ctx.step_ctx_mut(), &prepared, &cond, schedule.sigmas(), img_idx)?;
                let (mut lat_f32, lat_dtype) = (ctx.step_ctx().to_host_f32(&init_t)?, init_t.dtype());
                let (mut lat_slot, _) = denoiser.slots_mut().allocate_or_reuse(ctx.step_ctx(), SLOT_LATENT, init_t.shape(), lat_dtype)?;
                Self::preallocate_cfg_slots(ctx.step_ctx(), denoiser.slots_mut(), &plan, init_t.shape(), lat_dtype)?;
                nn::copy_into(ctx.step_ctx(), &init_t, &mut lat_slot)?;
                denoiser.set_progress_window((img_idx as usize) * active_steps, Some(total_steps_all));
                ctx.set_stage("denoising");
                let _plan_guard = engine.denoise_plan_guard();
                let (loras_resume, last_step, use_graphs, mut step_rng) = (Arc::clone(&eff_loras), Cell::new(0usize), self.use_cuda_graphs, Noise::torch_cpu(img_seed ^ 0x5354_4550_4e4f_4953));
                denoiser.run(ctx, &schedule,
                    |c| { let e = Arc::clone(c.engine()); e.sync_compute()?; self.model.suspend_weights(&mut c.session_as_mut::<ImagePipelineSession<M>>()?.weights); Ok(e.reclaim_own_vmm_weights() as u64) },
                    |c| self.model.resume_weights(&mut c.session_as_mut::<ImagePipelineSession<M>>()?.weights, &loras_resume, !use_graphs || last_step.get() >= 1).map_err(map_model_to_strassen),
                    |c, slots, step| {
                        let mut slot = slots.get(SLOT_LATENT).cloned().ok_or_else(|| ModelError::Execution("missing persistent latent slot".into()))?;
                        let pred = { let (sc, so) = c.step_ctx_and_session_mut(); self.execute_prediction(sc, slots, &mut downcast_opt::<M>(so)?.weights, &slot, step.sigma_now, step.step_index, &plan, &cond, &mut state)? };
                        let custom = { let (sc, so) = c.step_ctx_and_session_mut(); self.model.custom_step_update(sc, &mut downcast_opt::<M>(so)?.weights, &mut lat_f32, &pred, step.sigma_now, step.sigma_next, step.step_index, &prepared, &cond, &mut state)? };
                        let mut preview_latent = None;
                        if !custom {
                            let pred_f32 = c.step_ctx().to_host_f32(&pred)?;
                            if step.step_index == 0 && c.tap_enabled() { c.tap_f32("v.step0", Some(0), pred.shape().to_vec(), &pred_f32); }
                            let step_1b = step.step_index + 1;
                            if has_lin_prev && c.wants_previews() && prev_every.filter(|&n| n > 0).is_some_and(|n| step_1b.is_multiple_of(n) || step_1b == step.total_steps) {
                                preview_latent = Some(c.step_ctx().from_host_f32(&estimate_clean_latent(&lat_f32, &pred_f32, step.sigma_now, solver.prediction()), slot.shape())?);
                            }
                            let noise = needs_step_noise(solver.kind(), step.sigma_next).then(|| step_rng.randn_f32(lat_f32.len()));
                            solver.step_indexed(&mut lat_f32, &pred_f32, Some(&schedule), step.step_index, noise.as_deref())?;
                        }
                        match lat_dtype { DType::Bf16 => c.step_ctx().upload_f32_as_bf16_into(&mut slot, &lat_f32)?, _ => c.step_ctx().upload_f32_into(&mut slot, &lat_f32)? }
                        if !has_lin_prev && c.wants_previews() && vae_helper.should_emit_preview(step.step_index + 1, step.total_steps)
                            && let Some(vae) = c.session_as_mut::<ImagePipelineSession<M>>().ok().and_then(|s| self.model.vae(&s.weights))
                        { let frame = vae_helper.decode_preview(c, &vae, &slot, (img_idx as usize) * active_steps + step.step_index + 1, total_steps_all)?; c.preview(frame); }
                        last_step.set(step.step_index);
                        Ok(DenoiseStepOutput { preview_latent })
                    },
                )?;
                drop(_plan_guard);
                engine.sync_compute()?;
                peak_vram_bytes = peak_vram_bytes.max(ctx.step_ctx().telemetry().scratch_high_water_bytes as u64).max(engine.mem_info().map_or(0, |(u, _)| u));
                let mut final_lat = denoiser.slots().get(SLOT_LATENT).cloned().ok_or_else(|| ModelError::Execution("missing final latent".into()))?;
                if ctx.tap_enabled() { ctx.tap_f32("latent.final", None, final_lat.shape().to_vec(), &lat_f32); }
                let decoded = ctx.with_session_split(|sd, rc| -> Result<DecodedOutputImage> {
                    let s = downcast_session::<M>(sd)?;
                    self.model.on_after_denoise(rc, &mut s.weights, &mut final_lat, &prepared, &cond, &mut state)?;
                    let img = self.model.decode_output(rc, &mut s.weights, &final_lat, &prepared, &mut state)?;
                    self.model.post_decode_image(rc, img, &prepared, &mut state)
                }).ok_or_else(|| ModelError::Execution("ImagePipelineSession missing".into()))??;
                artifacts.push(match decoded {
                    DecodedOutputImage::Rgb(img) => { final_dims = (img.width as u32, img.height as u32); emit_rgb8_image(ctx, &img.data, final_dims.0, final_dims.1, plan.format, Some(img_seed), Some(plan.prompt.clone()))? }
                    DecodedOutputImage::Rgba { image, keep_alpha } => { final_dims = (image.width as u32, image.height as u32); final_has_alpha |= keep_alpha; emit_rgba8_image_with_taps(ctx, &image.data, final_dims.0, final_dims.1, plan.format, Some(img_seed), Some(plan.prompt.clone()), keep_alpha, ImageTaps::Every)? }
                });
            }
            Ok(())
        })();
        let slots = denoiser.into_slots();
        if let Ok(sess) = ctx.session_as_mut::<ImagePipelineSession<M>>() {
            sess.slots = slots;
            if let Some(key) = memo_key { let b = self.model.conditioning_byte_size(&cond); sess.conditioning_memo.insert(key, cond, b); }
        }
        ctx.step_ctx_mut().set_loras(prev_loras);
        run_res?;
        let meta = ctx.run_meta_mut();
        (meta.prompt, meta.width, meta.height, meta.steps, meta.guidance_scale, meta.seed, meta.format, meta.has_alpha, meta.references, meta.peak_vram_bytes, meta.adjustments) =
            (plan.prompt, final_dims.0, final_dims.1, active_steps, plan.guidance_scale, plan.seed, plan.format, final_has_alpha, plan.references, peak_vram_bytes, plan.adjustments);
        if artifacts.len() == 1 { Ok(ModelOutput::Image(artifacts.remove(0))) } else { Ok(ModelOutput::Multi { artifacts: artifacts.into_iter().map(OutputArtifact::Image).collect() }) }
    }
}

impl<M: ImageDiffusionModel> ModelPlugin for ImagePipeline<M> {
    type Inputs = M::Inputs;
    fn spec(&self) -> &'static ModelSpec { self.model.spec() }
    fn companion_specs(&self) -> &'static [&'static ModelSpec] { self.model.companion_specs() }
    fn companion_slots(&self) -> &'static [CompanionSlotSpec] { self.model.companion_slots() }
    fn manages_own_adapters(&self) -> bool { self.model.manages_own_adapters() }
    fn is_excluded_adapter_slot(&self, slot_name: &str) -> bool { self.model.is_excluded_adapter_slot(slot_name) }
    fn resolve_entrypoint_alias(&self, app: &str, ep: &str, payload: &Value) -> Option<&'static str> { self.model.resolve_entrypoint_alias(app, ep, payload) }
    fn default_profile_for_prepared(&self, prepared: &PreparedInvocation) -> InferenceProfile { prepared.request.downcast_ref::<M::Prepared>().map_or(InferenceProfile::Quality, |p| self.model.default_profile(p)) }
    fn validate_before_load(&self, prepared: &PreparedInvocation, weights: &WeightSlots) -> Result<()> { if let Some(p) = prepared.request.downcast_ref::<M::Prepared>() { self.model.validate_before_load(p, weights)?; } Ok(()) }
    fn warm_session_key(&self, prepared: &PreparedInvocation, weights: &WeightSlots, profile: InferenceProfile) -> Option<WarmSessionKeySpec> { prepared.request.downcast_ref::<M::Prepared>().and_then(|p| self.model.warm_session_key(p, weights, profile)) }
    fn load_session_for(&self, engine: Arc<Engine>, weights: &WeightSlots, key: Option<&WarmSessionKeySpec>) -> Result<Box<dyn ModelSession>> {
        let mut lc = LoadCtx::new(Arc::clone(&engine), weights, weights.quant_policy(), key);
        Ok(Box::new(ImagePipelineSession::<M> { weights: self.model.load_weights(&mut lc)?, slots: SlotPool::new(), conditioning_memo: ReferenceMemo::new(4, 64 * 1024 * 1024), loras: LoraSet::empty_arc(), engine }))
    }
    fn load_session(&self, engine: Arc<Engine>, weights: &WeightSlots) -> Result<Box<dyn ModelSession>> { self.load_session_for(engine, weights, None) }
    fn prepare(&self, entrypoint: &str, payload: Value, meta: &PrepareMeta) -> Result<PreparedInvocation> { Ok(self.build_prepared_invocation(self.model.prepare_request(&PluginRequest { entrypoint, payload, meta })?)) }
    fn resolve_staged_prepared(&self, prepared: &mut PreparedInvocation, staged: &StagedInputs) -> Result<()> {
        let req = prepared.request_mut::<M::Prepared>()?;
        self.model.resolve_staged(req, staged)?;
        let r = self.model.plan(req);
        (prepared.geometry, prepared.text_pre_encode, prepared.lora_activations) = (Some(r.geometry), r.text_pre_encode, r.lora_activations);
        Ok(())
    }
    fn run_prepared(&self, ctx: &mut RunCtx<'_>, prepared: PreparedInvocation) -> Result<ModelOutput> { self.execute_prepared(ctx, prepared.into_request::<M::Prepared>()?) }
    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput> { let mut req = self.model.prepare_inputs(inputs, &PrepareMeta::default())?; self.model.resolve_staged(&mut req, ctx.staged_inputs())?; self.execute_prepared(ctx, req) }
    fn dry_run_step(&self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots) -> Result<()> { self.dry_run_step_for_prepared(ctx, geom, weights, None, &DryRunOptions::default()) }
    fn dry_run_step_for_prepared(&self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots, prepared: Option<&PreparedInvocation>, options: &DryRunOptions) -> Result<()> {
        let mut lc = LoadCtx::new(Arc::clone(ctx.engine()), weights, options.quant_policy.clone(), None);
        let mut mw = self.model.load_weights(&mut lc)?;
        let req = match prepared.and_then(|p| p.request.downcast_ref::<M::Prepared>()) { Some(p) => p.clone(), None => self.model.dry_run_prepared(geom)? };
        let (plan, cond) = (self.model.plan(&req), self.model.dry_run_conditioning(ctx, geom, &mut mw, &req)?);
        let (spec, _) = self.model.build_schedule(&req, &cond)?;
        let schedule = self.model.customize_schedule(&req, &cond, spec.build(plan.steps)?)?;
        let (lat, mut st) = self.model.init_latents(ctx, &req, &cond, schedule.sigmas())?;
        let mut dry_slots = SlotPool::new();
        let (lat_slot, _) = dry_slots.allocate_or_reuse(ctx, SLOT_LATENT, lat.shape(), lat.dtype())?;
        Self::preallocate_cfg_slots(ctx, &mut dry_slots, &plan, lat.shape(), lat.dtype())?;
        let _ = self.execute_prediction(ctx, &mut dry_slots, &mut mw, &lat_slot, schedule.sigmas().first().copied().unwrap_or(1.0), 0, &plan, &cond, &mut st)?;
        Ok(())
    }
}

struct DryRunTextEncoder { text_tokens: usize }
impl TextEncoderService for DryRunTextEncoder {
    fn encode(&self, req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
        let (seq, dim) = (if req.max_tokens > 0 { self.text_tokens.min(req.max_tokens).max(1) } else { self.text_tokens.max(1) }, req.expected_hidden_dim.unwrap_or(16).max(1));
        Ok(TextEncodeOutput { hidden_states: vec![0.0_f32; seq * dim], hidden_states_bf16: None, shape: vec![seq, dim], attention_mask: Some(vec![1u8; seq]), image_pad_mask: req.return_image_pad_mask.then(|| vec![false; seq]), pooled: None, token_count: seq })
    }
}

fn downcast_session<M: ImageDiffusionModel>(s: &mut dyn ModelSession) -> Result<&mut ImagePipelineSession<M>> { s.as_any_mut().downcast_mut::<ImagePipelineSession<M>>().ok_or_else(|| ModelError::Execution("mismatched ImagePipelineSession".into())) }
fn downcast_opt<M: ImageDiffusionModel>(s: Option<&mut dyn ModelSession>) -> Result<&mut ImagePipelineSession<M>> { downcast_session::<M>(s.ok_or_else(|| ModelError::Execution("ImagePipelineSession missing".into()))?) }
fn estimate_clean_latent(x: &[f32], pred: &[f32], sigma: f64, kind: PredictionKind) -> Vec<f32> {
    let s = sigma as f32;
    match kind {
        PredictionKind::Sample => pred.to_vec(),
        PredictionKind::Velocity | PredictionKind::Epsilon => x.iter().zip(pred).map(|(&xi, &pi)| xi - s * pi).collect(),
        PredictionKind::VPrediction => { let (d, inv) = (s * s + 1.0, 1.0 / (s * s + 1.0).sqrt()); x.iter().zip(pred).map(|(&xi, &vi)| vi * (-s * inv) + xi / d).collect() }
    }
}
fn needs_step_noise(kind: SolverKind, sigma_next: f64) -> bool { sigma_next > 0.0 && match kind { SolverKind::EulerAncestral | SolverKind::DpmPlusPlus2M { use_sde: true, .. } | SolverKind::FlashSampler => true, SolverKind::Ddim { eta } => eta > 0.0, _ => false } }
fn map_model_to_strassen(err: ModelError) -> strassen::Error { match err { ModelError::Strassen(e) => e, ModelError::Cancelled => strassen::Error::Cancelled, other => strassen::Error::Runtime(other.to_string()) } }
/// Convenience helper for host FP32 CFG blending (`uncond + scale * (cond - uncond)`).
pub fn blend_cfg_host_f32(cond: &[f32], uncond: &[f32], scale: f32) -> Result<Vec<f32>> { let mut out = vec![0.0_f32; cond.len()]; cfg_blend_f32(CfgArgs { cond, uncond, scale }, &mut out)?; Ok(out) }

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use cozy_plugin_spec::{OutputKind, PromptingSpec, RuntimeKind, entrypoint_spec};
    use strassen::{QuantLane, SmArch};
    use super::*;
    use crate::{ctx::{LocalRunHarness, RunProgressSink}, vae::ImageVae};
    #[derive(ModelInputs)]
    #[cozy(entrypoint = "generate", summary = "Tiny dummy image diffusion model")]
    struct DummyInputs {
        prompt: String, #[cozy(default = 8)] width: u32, #[cozy(default = 8)] height: u32,
        #[cozy(default = 4, range(1..=16))] steps: u32, #[cozy(default = 1.0)] guidance: f64,
        #[cozy(default = 42)] seed: u64, #[cozy(default = "png")] format: String,
    }
    const DUMMY_EPS: &[cozy_plugin_spec::EntrypointSpec] = &[entrypoint_spec::<DummyInputs>(OutputKind::Image)];
    const DUMMY_SPEC: ModelSpec = ModelSpec {
        id: "_/dummy-image-pipeline", aliases: &["dummy-img"], release: "0.29.0", revision: 1, updated_at: "2026-12-20",
        title: "Dummy ImagePipeline Model", summary: "E2E test model", runtime: RuntimeKind::Strassen, family: "dummy-img",
        application: "dummy:img", entrypoints: DUMMY_EPS, slots: &[], parallel_degrees: &[1], canvas: None,
        prompting: PromptingSpec { dialect: "plain", edit_first: false, native_rewriter: None, supports_negative: true },
        prompting_profiles: &[], recipes: &[], retired_fields: &[],
    };
    #[derive(Clone)] struct DummyPrepared { prompt: String, w: u32, h: u32, steps: usize, guidance: f32, seed: u64, format: ImageFormat }
    struct DummyVae;
    impl ImageVae for DummyVae {
        fn encode(&self, _: &StepCtx, x: &Tensor) -> Result<Tensor> { Ok(x.clone()) }
        fn decode(&self, _: &StepCtx, x: &Tensor) -> Result<Tensor> { Ok(x.clone()) }
        fn latent_channels(&self) -> usize { 3 }
        fn spatial_downsample(&self) -> usize { 1 }
    }
    struct DummyWeights { proj: nn::Linear, vae: VaeHandle }
    struct DummyCond { cond_bias: f32, uncond_bias: f32 }
    struct DummyModel { uncond_calls: Arc<AtomicUsize>, te_calls: Arc<AtomicUsize> }
    impl ImageDiffusionModel for DummyModel {
        type Inputs = DummyInputs; type Prepared = DummyPrepared; type Weights = DummyWeights; type Conditioning = DummyCond; type StepState = ();
        fn spec(&self) -> &'static ModelSpec { &DUMMY_SPEC }
        fn prepare_inputs(&self, inputs: Self::Inputs, _: &PrepareMeta) -> Result<Self::Prepared> {
            let DummyInputsFields { prompt, width, height, steps, guidance, seed, format } = inputs.into_fields();
            Ok(DummyPrepared { prompt, w: width, h: height, steps: steps as usize, guidance: guidance as f32, seed, format: if format == "webp" { ImageFormat::Webp } else { ImageFormat::Png } })
        }
        fn plan(&self, p: &Self::Prepared) -> ImagePlan { ImagePlan::new("generate", &p.prompt, p.w, p.h, p.steps, p.seed).with_guidance(p.guidance, if p.guidance > 1.0 { CfgMode::Standard } else { CfgMode::None }).with_format(p.format) }
        fn load_weights(&self, ctx: &mut LoadCtx<'_>) -> Result<Self::Weights> { Ok(DummyWeights { proj: ctx.open_loader(&["transformer"], "transformer")?.linear("proj", 3, 3)?, vae: VaeHandle::new(DummyVae) }) }
        fn conditioning_cache_key(&self, p: &Self::Prepared) -> Option<String> { Some(p.prompt.clone()) }
        fn encode_conditioning(&self, ctx: &mut RunCtx<'_>, p: &Self::Prepared, _: &mut Self::Weights) -> Result<Self::Conditioning> {
            if !ctx.engine().is_dry_run() { self.te_calls.fetch_add(1, Ordering::Relaxed); }
            let out = ctx.text_encoder().encode(&TextEncodeRequest::new(&p.prompt, 16).with_expected_hidden_dim(4))?;
            Ok(DummyCond { cond_bias: out.to_f32_vec().first().copied().unwrap_or(0.25), uncond_bias: -0.25 })
        }
        fn build_schedule(&self, _: &Self::Prepared, _: &Self::Conditioning) -> Result<(SigmaScheduleSpec, SolverKind)> { Ok((SigmaScheduleSpec::Linear, SolverKind::FlowMatchEuler)) }
        fn init_latents(&self, ctx: &mut StepCtx, p: &Self::Prepared, _: &Self::Conditioning, _: &[f64]) -> Result<(Tensor, ())> {
            Ok((ctx.from_host_f32_as_bf16(&Noise::torch_cpu(p.seed).randn_f32(3 * (p.h as usize) * (p.w as usize)), [1, 3, p.h as usize, p.w as usize])?, ()))
        }
        fn forward_step(&self, ctx: &mut StepCtx, w: &mut Self::Weights, lat: &Tensor, sigma: f64, _: usize, c: &Self::Conditioning, _: &mut ()) -> Result<Tensor> {
            let [_, ch, h, wi] = [lat.dim(0)?, lat.dim(1)?, lat.dim(2)?, lat.dim(3)?];
            let h1 = nn::silu(ctx, &w.proj.forward(ctx, &lat.permute(&[0, 2, 3, 1])?.contiguous(ctx)?.view([h * wi, ch])?)?)?;
            let mut out = h1.view([1, h, wi, ch])?.permute(&[0, 3, 1, 2])?.contiguous(ctx)?;
            nn::scale_in_place(ctx, &mut out, (sigma as f32) * 0.1 + c.cond_bias)?;
            Ok(out)
        }
        fn forward_step_uncond(&self, ctx: &mut StepCtx, w: &mut Self::Weights, lat: &Tensor, sigma: f64, i: usize, c: &Self::Conditioning, st: &mut ()) -> Result<Tensor> {
            if !ctx.engine().is_dry_run() { self.uncond_calls.fetch_add(1, Ordering::Relaxed); }
            self.forward_step(ctx, w, lat, sigma, i, &DummyCond { cond_bias: c.uncond_bias, uncond_bias: c.uncond_bias }, st)
        }
        fn vae(&self, w: &Self::Weights) -> Option<VaeHandle> { Some(w.vae.clone()) }
        fn previewer(&self) -> Option<LatentRgbPreviewer> { Some(LatentRgbPreviewer::identity_rgb()) }
        fn preview_every(&self) -> Option<usize> { Some(2) }
    }
    struct StubTe;
    impl TextEncoderService for StubTe { fn encode(&self, r: &TextEncodeRequest) -> Result<TextEncodeOutput> { Ok(TextEncodeOutput::from_f32(vec![0.4_f32; 4], 1, r.expected_hidden_dim.unwrap_or(4))) } }
    #[test]
    fn image_pipeline_e2e_dry_run_png_webp_determinism_cfg_memo_and_cancel() {
        let (uncond_calls, te_calls, meta) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)), PrepareMeta::default());
        let pipeline = ImagePipeline::new(DummyModel { uncond_calls: Arc::clone(&uncond_calls), te_calls: Arc::clone(&te_calls) }).with_cuda_graphs(false).with_step_verification(true);
        let prep = pipeline.prepare("generate", json!({"prompt": "sunset", "width": 4, "height": 4, "steps": 4, "seed": 99}), &meta).unwrap();
        let tape = pipeline.build_dry_run_tape_with_options(SmArch::Sm89, 1, 0, prep.geometry.as_ref().unwrap(), &WeightSlots::new(), Some(&prep), &DryRunOptions::default()).unwrap();
        assert!(!tape.ops.is_empty() && DevicePrepPlan::prepare(&tape, &MapWorkspaceResolver::new(), 1).activation_peak_bytes > 0);
        let (engine, mut weights) = (Engine::cpu(SmArch::Sm89), WeightSlots::new());
        weights.insert_loader("transformer", Arc::new(WeightLoader::synthetic_on(Arc::clone(&engine), QuantLane::Bf16, 7)));
        let mut harness = LocalRunHarness::new().with_engine(Arc::clone(&engine)).with_text_encoder(StubTe).with_session(pipeline.load_session(Arc::clone(&engine), &weights).unwrap());
        harness.weights = weights.clone();
        let (png_a, png_b, webp_bytes, cfg_bytes) = {
            let mut ctx = harness.ctx().unwrap();
            let out1 = pipeline.run_prepared(&mut ctx, prep).unwrap();
            assert!(matches!(out1, ModelOutput::Image(ref img) if img.width == 4 && img.height == 4 && img.format == ImageFormat::Png));
            let b1 = ctx.take_emitted_images().pop().unwrap().bytes;
            let _ = pipeline.run_prepared(&mut ctx, pipeline.prepare("generate", json!({"prompt": "sunset", "width": 4, "height": 4, "steps": 4, "seed": 99}), &meta).unwrap()).unwrap();
            let b2 = ctx.take_emitted_images().pop().unwrap().bytes;
            let _ = pipeline.run_prepared(&mut ctx, pipeline.prepare("generate", json!({"prompt": "sunset", "width": 4, "height": 4, "steps": 4, "seed": 100, "format": "webp"}), &meta).unwrap()).unwrap();
            let b3 = ctx.take_emitted_images().pop().unwrap().bytes;
            let _ = pipeline.run_prepared(&mut ctx, pipeline.prepare("generate", json!({"prompt": "sunset", "width": 4, "height": 4, "steps": 4, "seed": 99, "guidance": 3.5}), &meta).unwrap()).unwrap();
            (b1, b2, b3, ctx.take_emitted_images().pop().unwrap().bytes)
        };
        assert!(png_a.starts_with(b"\x89PNG\r\n\x1a\n") && png_a == png_b && png_a != cfg_bytes && webp_bytes.starts_with(b"RIFF") && &webp_bytes[8..12] == b"WEBP");
        assert!(te_calls.load(Ordering::Relaxed) == 1 && uncond_calls.load(Ordering::Relaxed) == 4 && harness.sink.progress_events.len() == 16 && harness.sink.previews.len() == 8);
        assert_eq!(blend_cfg_host_f32(&[3.0], &[1.0], 2.5).unwrap(), vec![6.0]);
        struct CancelOnStep2 { cancel: Arc<AtomicBool>, steps_seen: usize }
        impl RunProgressSink for CancelOnStep2 { fn on_progress(&mut self, step: usize, _: usize, _: Option<f64>) { self.steps_seen += 1; if step >= 2 { self.cancel.store(true, Ordering::Release); } } }
        let (cancel, staged, sc) = (Arc::new(AtomicBool::new(false)), StagedInputs::default(), StepCtx::with_engine(Arc::clone(&engine), 4 * 1024 * 1024).unwrap());
        let mut cancel_sink = CancelOnStep2 { cancel: Arc::clone(&cancel), steps_seen: 0 };
        let mut rctx = RunCtx::new(Arc::clone(&engine), sc, &weights, &StubTe, &staged, &mut cancel_sink, crate::oracle::TapRecorder::disabled(), None, cancel);
        let p_cancel = pipeline.prepare("generate", json!({"prompt": "abort", "width": 4, "height": 4, "steps": 6, "seed": 7}), &meta).unwrap();
        assert!(matches!(pipeline.run_prepared(&mut rctx, p_cancel), Err(ModelError::Cancelled)) && cancel_sink.steps_seen == 2);
    }
}
