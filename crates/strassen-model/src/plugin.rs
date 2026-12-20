//! Acyclic `ModelPlugin`, `ModelSession`, and object-safe `ErasedModelPlugin` traits (`cr-402`).
//!
//! Model crates implement [`ModelPlugin`] cleanly with ZERO dependency on `cozy-runtime`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_plugin_spec::{InputFieldSpec, ModelInputs, ModelOutput, ModelSpec, StagedInputs};
use serde_json::Value;
use strassen::adapter::{AttentionBackend, AttentionPolicy, InferenceProfile, LoraSet, QuantPolicy};
use strassen::engine::ProcessGroup;
use strassen::plan::DryRunTape;
use strassen::{DenoiseGeometry, Engine, QuantLane, SmArch, StepCtx, WeightLoader};

use crate::ctx::RunCtx;
use crate::error::{ModelError, Result};
use crate::text_encoder::TextEncodeRequest;
use crate::weights::{LoadedAdapterSlot, WeightSlots};

/// Resident warm execution session owned by a [`ModelPlugin`] and managed by the host's
/// warm cache (e.g. `ConstructionWarmCache` in `cozy-runtime`).
pub trait ModelSession: Any + Send + 'static {
    /// Every [`Engine`] owned by this session (for VRAM accounting & host-RAM demotion).
    fn engines(&self) -> Vec<Arc<Engine>>;

    /// Whether this session's weights are VMM-backed and can be demoted to host RAM.
    fn supports_host_ram_demotion(&self) -> bool {
        self.engines().iter().any(|e| e.use_vmm_streaming())
    }

    /// Hot-swap runtime LoRAs in-place without reloading base weights.
    fn set_loras(&mut self, _loras: Arc<LoraSet>) -> Result<()> {
        Ok(())
    }

    /// Returns `true` when this session wants per-slot [`LoadedAdapterSlot`] delivery via
    /// [`Self::set_adapter_slots`] instead of a single merged [`LoraSet`] via [`Self::set_loras`].
    fn wants_per_slot_adapters(&self) -> bool {
        false
    }

    /// Hot-swap runtime LoRAs with per-slot checkpoint metadata and per-slot [`LoraSet`]s,
    /// returning the effective combined [`LoraSet`] for `StepCtx` / `RunCtx::loras()`.
    fn set_adapter_slots(&mut self, slots: &[LoadedAdapterSlot]) -> Result<Arc<LoraSet>> {
        let mut combined = LoraSet::empty();
        for slot in slots {
            for ad in slot.loras.adapters() {
                combined.push(ad.clone());
            }
        }
        let combined = Arc::new(combined);
        self.set_loras(Arc::clone(&combined))?;
        Ok(combined)
    }

    /// Returns `true` when this session manages specialized adapter stacks (such as Fun Acc PDD,
    /// `img_in.modules_to_save`, or request-conditional built-in adapters) directly from
    /// [`WeightSlots`] (`ADAPTER_SLOTS_RESOURCE_KEY`), telling `PluginHost` to skip generic
    /// blanket `set_loras` merging.
    fn handles_own_adapters(&self) -> bool {
        false
    }

    /// Release ephemeral GPU scratch buffers, cached contexts, and detached shared resources
    /// without unmapping resident VMM weights.
    fn release_scratch(&mut self);

    /// Demote resident VMM weight pages to host RAM.
    fn demote(&mut self) {
        let engines = self.engines();
        self.release_scratch();
        for engine in engines {
            let _ = engine.reclaim_own_vmm_weights();
        }
    }

    /// Type-erased mutable access for plugin downcasting.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Default no-op session for stateless plugins that do not persist GPU weights across invokes.
pub struct StatelessSession {
    engine: Arc<Engine>,
}

impl StatelessSession {
    pub fn new(engine: Arc<Engine>) -> Self {
        Self { engine }
    }
}

impl ModelSession for StatelessSession {
    fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(&self.engine)]
    }

    fn supports_host_ram_demotion(&self) -> bool {
        false
    }

    fn release_scratch(&mut self) {
        self.engine.release_ephemeral_buffers();
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Host construction metadata supplied during [`ModelPlugin::prepare`] (`PrepareRequest`).
#[derive(Debug, Clone, Default)]
pub struct PrepareMeta {
    pub application: String,
    pub variant_name: String,
    pub block_count: usize,
    pub residency_mode: Option<Value>,
    pub single_image_output: bool,
    pub encode_only: bool,
}

/// Validated, pre-parsed invocation returned by [`ModelPlugin::prepare`] before staged media
/// paths arrive on `Invoke`.
pub struct PreparedInvocation {
    pub entrypoint: String,
    pub request: Box<dyn Any + Send>,
    pub features: BTreeMap<String, Value>,
    pub geometry: Option<DenoiseGeometry>,
    pub adjustments: Vec<Value>,
    pub text_pre_encode: Option<TextEncodeRequest>,
    /// Hint selecting the turbo/distilled slot (`model`) vs full/base slot (`full`).
    pub turbo: bool,
    pub variant_override: Option<String>,
    /// Explicit companion LoRA slot activations `(slot_name -> strength)` requested by the plugin
    /// for this invocation (e.g., `"turbo_lora" => 1.0`, `"edit_lora" => 1.0`, `"depth" => 0.85`).
    pub lora_activations: BTreeMap<String, f32>,
    /// Optional warm-session cache discriminator tags (e.g. `"mode" => "vsr"`, `"ulysses" => "2"`).
    pub session_key_tags: BTreeMap<String, String>,
}

impl std::fmt::Debug for PreparedInvocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedInvocation")
            .field("entrypoint", &self.entrypoint)
            .field("features", &self.features)
            .field("geometry", &self.geometry)
            .field("adjustments", &self.adjustments)
            .field("has_text_pre_encode", &self.text_pre_encode.is_some())
            .field("turbo", &self.turbo)
            .field("variant_override", &self.variant_override)
            .field("lora_activations", &self.lora_activations)
            .field("session_key_tags", &self.session_key_tags)
            .finish()
    }
}

/// Optional warm session cache key overrides returned by [`ModelPlugin::warm_session_key`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WarmSessionKeySpec {
    pub primary_sha: Option<String>,
    pub vae_tag: Option<String>,
    pub extra_flags: BTreeMap<String, String>,
}

impl WarmSessionKeySpec {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_primary_sha(mut self, sha: impl Into<String>) -> Self {
        self.primary_sha = Some(sha.into());
        self
    }

    pub fn with_vae_tag(mut self, tag: impl Into<String>) -> Self {
        self.vae_tag = Some(tag.into());
        self
    }

    pub fn with_flag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_flags.insert(key.into(), value.into());
        self
    }
}

/// Declarative companion checkpoint slot discovered from active bound checkpoints by component
/// name (or fallback slot name) and indexed into [`WeightSlots`] + warm-cache keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompanionSlotSpec {
    /// Canonical [`WeightSlots`] & warm-key slot name (e.g. `"latent_upscaler"`).
    pub slot_name: &'static str,
    /// `cozytensors/1` component name searched on active bound checkpoints.
    pub component_name: &'static str,
    /// Optional fallback standard companion slot names (e.g. `&["latent_upsampler"]`).
    pub fallback_slots: &'static [&'static str],
    /// Slot leaf names whose explicit unbinding suppresses this companion slot.
    pub unbound_leaves: &'static [&'static str],
    /// Whether to include this companion checkpoint's SHA256 in the host warm-cache key.
    pub include_in_warm_key: bool,
}

/// Outcome of [`ModelPlugin::delegate_prepared`] for cross-package workflow delegation.
pub enum PreparedDelegation {
    /// Execute directly on this plugin (the default for all concrete model plugins).
    Local(PreparedInvocation),
    /// Re-dispatch live GPU execution to another registered plugin (reusing its warm session
    /// cache, Ulysses multi-rank driver, VRAM reliever, and adapter pipeline).
    Delegate {
        target_plugin: &'static str,
        target_plugin_id: &'static str,
        entrypoint: String,
        invocation: PreparedInvocation,
    },
}

/// Open a zero-byte dry-run [`WeightLoader`] for `component` on an [`Engine::dry_run`] engine.
///
/// Uses [`WeightLoader::dry_run_from_checkpoint`] whenever a bound checkpoint in `weights`
/// contains `component` (reading exact quantized stored bytes from its CBOR header with zero
/// chunk I/O), and falls back to a zero-byte synthetic dry-run loader otherwise.
pub fn dry_run_weight_loader(
    engine: &Arc<Engine>,
    weights: &WeightSlots,
    slot_names: &[&str],
    component: &str,
) -> Result<WeightLoader> {
    if !engine.is_dry_run() {
        return Err(ModelError::Strassen(strassen::Error::Config(
            "dry_run_weight_loader requires an Engine::dry_run engine".into(),
        )));
    }
    for &slot in slot_names {
        if let Some(ck) = weights.checkpoint(slot)
            && ck.header().component(component).is_some()
        {
            return Ok(WeightLoader::dry_run_from_checkpoint(ck, component, engine)?);
        }
    }
    for ck in weights.all_checkpoints() {
        if ck.header().component(component).is_some() {
            return Ok(WeightLoader::dry_run_from_checkpoint(&ck, component, engine)?);
        }
    }
    Ok(
        WeightLoader::synthetic_on(Arc::clone(engine), QuantLane::Bf16, 0)
            .with_vram_budget(u64::MAX, 0),
    )
}

/// Effective runtime execution options threaded into Stage-1 [`DryRunTape`] recording so
/// admission uses the same VRAM budget, quant/attention policies, and LoRAs as live execution.
#[derive(Debug, Clone)]
pub struct DryRunOptions {
    pub vram_budget_bytes: Option<u64>,
    pub quant_policy: QuantPolicy,
    pub attn_policy: Option<AttentionPolicy>,
    pub loras: Arc<LoraSet>,
    pub has_active_loras: bool,
    pub profile: Option<InferenceProfile>,
    pub attention_backend: Option<AttentionBackend>,
}

impl Default for DryRunOptions {
    fn default() -> Self {
        Self {
            vram_budget_bytes: None, quant_policy: QuantPolicy::auto(), attn_policy: None,
            loras: LoraSet::empty_arc(), has_active_loras: false, profile: None, attention_backend: None,
        }
    }
}

impl DryRunOptions {
    pub fn with_vram_budget_bytes(mut self, bytes: u64) -> Self { self.vram_budget_bytes = (bytes > 0).then_some(bytes); self }
    pub fn with_quant_policy(mut self, policy: QuantPolicy) -> Self { self.quant_policy = policy; self }
    pub fn with_attn_policy(mut self, policy: AttentionPolicy) -> Self { self.attn_policy = Some(policy); self }
    pub fn with_loras(mut self, loras: Arc<LoraSet>) -> Self { self.has_active_loras |= !loras.is_empty(); self.loras = loras; self }
    pub fn with_has_active_loras(mut self, active: bool) -> Self { self.has_active_loras = active; self }
    pub fn with_profile(mut self, profile: InferenceProfile) -> Self { self.profile = Some(profile); self }
    pub fn with_attention_backend(mut self, backend: Option<AttentionBackend>) -> Self { self.attention_backend = backend; self }
    #[inline] pub fn has_active_loras(&self) -> bool { self.has_active_loras || !self.loras.is_empty() }
}

/// Record a Stage-1 [`DryRunTape`] (`cr-415`) on a values-free [`Engine::dry_run`] + [`StepCtx`]
/// configured with exact logical `(world_size, rank)` and [`DryRunOptions`].
pub fn record_dry_run_tape_with_options(
    label: &str,
    arch: SmArch,
    world_size: usize,
    rank: usize,
    options: &DryRunOptions,
    f: impl FnOnce(&mut StepCtx) -> Result<()>,
) -> Result<DryRunTape> {
    let eff_world = world_size.max(1);
    if rank >= eff_world {
        return Err(ModelError::InvalidInput(format!("dry-run rank {rank} out of range for world_size {eff_world}")));
    }
    let engine = Engine::dry_run(arch, eff_world, rank);
    engine.set_dry_run_label(label);
    let mut ctx = StepCtx::with_engine(Arc::clone(&engine), 64 * 1024)?
        .with_quant_policy(options.quant_policy.clone())
        .with_loras(Arc::clone(&options.loras));
    if let Some(ref attn) = options.attn_policy { ctx = ctx.with_attn_policy(attn.clone()); }
    if let Some(budget) = options.vram_budget_bytes.filter(|&b| b > 0) { ctx = ctx.with_vram_budget_bytes(budget); }
    if eff_world > 1 { ctx = ctx.with_dist(ProcessGroup::simulated_cpu(eff_world, rank)?); }
    ctx.begin_step();
    f(&mut ctx)?;
    Ok(engine.finish_dry_run_tape()?)
}

/// Record a Stage-1 [`DryRunTape`] (`cr-415`) using default [`DryRunOptions`].
pub fn record_dry_run_tape(
    label: &str, arch: SmArch, world_size: usize, rank: usize, f: impl FnOnce(&mut StepCtx) -> Result<()>,
) -> Result<DryRunTape> {
    record_dry_run_tape_with_options(label, arch, world_size, rank, &DryRunOptions::default(), f)
}

/// Strongly-typed model execution contract implemented by every migrated model crate.
pub trait ModelPlugin: Send + Sync {
    /// Single-source-of-truth `#[derive(ModelInputs)]` schema type for the primary entrypoint.
    type Inputs: ModelInputs + Send + 'static;

    /// Canonical static specification (`slug`, aliases, entrypoints, slots, canvas/prompting).
    fn spec(&self) -> &'static ModelSpec;

    /// Supported multi-GPU parallel degrees for this plugin (defaults to `self.spec().parallel_degrees`).
    fn parallel_degrees(&self) -> &'static [usize] {
        self.spec().parallel_degrees
    }

    /// Default [`InferenceProfile`] used when the caller did not specify an explicit `profile`
    /// or `attention_kernel` override (defaults to [`InferenceProfile::Quality`]).
    fn default_profile_for_prepared(&self, _prepared: &PreparedInvocation) -> InferenceProfile {
        InferenceProfile::Quality
    }

    /// Returns `true` when this plugin manages its own internal adapter stack (e.g. MiniMax-H3
    /// PDD-8 / Plate / ORB360 / user LoRAs) instead of using `PluginHost`'s generic `set_loras`.
    fn manages_own_adapters(&self) -> bool {
        false
    }

    /// Full wire [`InputFieldSpec`] slice accepted by `entrypoint` (including any runtime/wire-only
    /// compatibility fields flattened onto the plugin's `#[derive(ModelInputs)]` contract).
    ///
    /// Defaults to the public catalog entrypoint fields from [`ModelPlugin::spec`].
    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        self.spec().entrypoint(entrypoint).map(|ep| ep.fields)
    }

    /// Optional companion [`ModelSpec`]s served by this same plugin family (e.g. `_/rmbg-3`
    /// sharing `family = "fibo-2"`), so `PluginRegistry` validates companion manifests and routes
    /// their IDs/aliases cleanly without mutating the primary `ModelSpec`.
    fn companion_specs(&self) -> &'static [&'static ModelSpec] {
        &[]
    }

    /// Declarative companion checkpoint slots discovered by component name and mirrored into
    /// [`WeightSlots`] (and optionally the host warm-cache key).
    fn companion_slots(&self) -> &'static [CompanionSlotSpec] {
        &[]
    }

    /// Returns `true` when `slot_name` names a specialized model-owned adapter slot that must be
    /// excluded from `PluginHost`'s generic blanket `LoraSet` extraction (for example, a
    /// stage-conditional detailing IC-LoRA).
    fn is_excluded_adapter_slot(&self, _slot_name: &str) -> bool {
        false
    }

    /// Resolve any plugin-specific entrypoint alias or request-conditional routing override during
    /// `PrepareRequest` (returning `Some("canonical_ep")` to rewrite the entrypoint before
    /// host-field filtering and [`Self::prepare`]).
    fn resolve_entrypoint_alias(
        &self,
        _application: &str,
        _entrypoint: &str,
        _payload: &Value,
    ) -> Option<&'static str> {
        None
    }

    /// Optional cross-package workflow delegation hook invoked by `PluginHost::execute_prepared`
    /// before warm-session acquisition. Concrete model plugins inherit [`PreparedDelegation::Local`].
    fn delegate_prepared(&self, prepared: PreparedInvocation) -> Result<PreparedDelegation> {
        Ok(PreparedDelegation::Local(prepared))
    }

    /// Execute one validated primary-entrypoint invocation against `ctx`.
    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput>;

    /// Fast pre-load validation hook executed BEFORE warm cache lookup or GPU weight allocation.
    fn validate_before_load(
        &self,
        _prepared: &PreparedInvocation,
        _weights: &WeightSlots,
    ) -> Result<()> {
        Ok(())
    }

    /// Optional warm cache key specification overriding primary SHA, VAE tag, or extra flags.
    fn warm_session_key(
        &self,
        _prepared: &PreparedInvocation,
        _weights: &WeightSlots,
        _profile: InferenceProfile,
    ) -> Option<WarmSessionKeySpec> {
        None
    }

    /// Construct a resident warm [`ModelSession`] for reuse across invokes on the same device &
    /// checkpoint set. Stateless plugins inherit the default [`StatelessSession`].
    fn load_session(
        &self,
        engine: Arc<Engine>,
        _weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Ok(Box::new(StatelessSession::new(engine)))
    }

    /// Construct a resident warm [`ModelSession`] with access to the resolved [`WarmSessionKeySpec`].
    fn load_session_for(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
        _key: Option<&WarmSessionKeySpec>,
    ) -> Result<Box<dyn ModelSession>> {
        self.load_session(engine, weights)
    }

    /// Construct a DiT-only follower [`ModelSession`] for multi-GPU Ulysses Sequence Parallelism
    /// on follower ranks `1..P-1`, sharing the same primary DiT loader & quantization policy as
    /// Rank 0's [`Self::load_session`] while omitting rank-0-only companions.
    fn load_follower_session(
        &self,
        _engine: Arc<Engine>,
        _weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Err(ModelError::Strassen(strassen::Error::Unsupported(format!(
            "plugin `{}` does not support multi-GPU follower sessions",
            self.spec().id
        ))))
    }

    /// Validate and prepare a wire payload for `entrypoint` before staged files arrive.
    ///
    /// Multi-entrypoint plugins override [`Self::prepare`], [`Self::resolve_staged_prepared`], and
    /// [`Self::run_prepared`] so every declared entrypoint parses its own `#[derive(ModelInputs)]`
    /// struct and destructures every field exhaustively.
    fn prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        _meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        let expected = Self::Inputs::ENTRYPOINT;
        if !entrypoint.is_empty() && entrypoint != expected {
            return Err(ModelError::InvalidInput(format!(
                "plugin `{}` does not support entrypoint `{entrypoint}` (expected `{expected}`)",
                self.spec().id
            )));
        }
        let inputs = crate::NormalizedModelPlugin::parse_inputs::<Self::Inputs>(self, payload)?;
        Ok(PreparedInvocation::new(expected, inputs))
    }

    /// Resolve staged media references inside a [`PreparedInvocation`] once `Invoke.inputs` arrive.
    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        let inputs = prepared.request.downcast_mut::<Self::Inputs>().ok_or_else(|| {
            ModelError::InvalidInput(format!(
                "plugin `{}` received mismatched prepared request type",
                self.spec().id
            ))
        })?;
        inputs.resolve_staged(staged)?;
        inputs.validate()?;
        Ok(())
    }

    /// Execute a previously prepared & staged-resolved invocation against `ctx`.
    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        let inputs = *prepared.request.downcast::<Self::Inputs>().map_err(|_| {
            ModelError::InvalidInput(format!(
                "plugin `{}` received mismatched prepared request type",
                self.spec().id
            ))
        })?;
        self.run(ctx, inputs)
    }

    /// Execute one values-free model forward step on [`Engine::dry_run`] so `strassen`
    /// automatically records every real op, tensor allocation, alias group, scope lifetime,
    /// weight transfer, vendor workspace tag (`sdpa:`, `conv2d:`, `conv3d:`), and any declared
    /// [`strassen::plan::DynamicBound`] onto the engine's [`DryRunTape`] (`cr-415`).
    fn dry_run_step(
        &self,
        _ctx: &mut StepCtx,
        _geom: &DenoiseGeometry,
        _weights: &WeightSlots,
    ) -> Result<()> {
        Err(ModelError::Strassen(strassen::Error::Unsupported(format!(
            "plugin `{}` has not implemented Engine::dry_run step recording",
            self.spec().id
        ))))
    }

    /// Execute one dry-run step with optional prepared request and [`DryRunOptions`].
    fn dry_run_step_for_prepared(
        &self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots,
        _prepared: Option<&PreparedInvocation>, _options: &DryRunOptions,
    ) -> Result<()> {
        self.dry_run_step(ctx, geom, weights)
    }

    /// Record a Stage-1 [`DryRunTape`] (`cr-415`) with logical `(world_size, rank)`, optional
    /// prepared request, and effective [`DryRunOptions`].
    #[allow(clippy::too_many_arguments)]
    fn build_dry_run_tape_with_options(
        &self, arch: SmArch, world_size: usize, rank: usize, geom: &DenoiseGeometry,
        weights: &WeightSlots, prepared: Option<&PreparedInvocation>, options: &DryRunOptions,
    ) -> Result<DryRunTape> {
        record_dry_run_tape_with_options(self.spec().family, arch, world_size, rank, options, |ctx| {
            self.dry_run_step_for_prepared(ctx, geom, weights, prepared, options)
        })
    }

    /// Record a Stage-1 [`DryRunTape`] (`cr-415`) by running [`Self::dry_run_step`] on an
    /// [`Engine::dry_run`] + [`StepCtx::with_engine`] and calling [`Engine::finish_dry_run_tape`].
    fn build_dry_run_tape(
        &self, arch: SmArch, world_size: usize, rank: usize, geom: &DenoiseGeometry, weights: &WeightSlots,
    ) -> Result<DryRunTape> {
        self.build_dry_run_tape_with_options(arch, world_size, rank, geom, weights, None, &DryRunOptions::default())
    }
}

/// Object-safe erased plugin contract hosted inside `cozy-runtime`'s `PluginRegistry`.
pub trait ErasedModelPlugin: Send + Sync {
    /// Static model specification.
    fn plugin_spec(&self) -> &'static ModelSpec;

    /// Supported multi-GPU parallel degrees.
    fn parallel_degrees(&self) -> &'static [usize];

    /// Default inference profile for a prepared invocation when caller did not override `profile`.
    fn default_profile_for_prepared(&self, prepared: &PreparedInvocation) -> InferenceProfile;

    /// Whether this plugin manages its own adapter stack internally.
    fn manages_own_adapters(&self) -> bool;

    /// Full wire [`InputFieldSpec`] slice accepted by `entrypoint`.
    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]>;

    /// Optional companion model specifications served by this same plugin.
    fn plugin_companion_specs(&self) -> &'static [&'static ModelSpec] {
        &[]
    }

    /// Declarative companion checkpoint slots discovered by component name.
    fn companion_slots(&self) -> &'static [CompanionSlotSpec] {
        &[]
    }

    /// Whether `slot_name` should be excluded from generic blanket `LoraSet` extraction.
    fn is_excluded_adapter_slot(&self, _slot_name: &str) -> bool {
        false
    }

    /// Optional entrypoint alias / routing override evaluated during `PrepareRequest`.
    fn resolve_entrypoint_alias(
        &self,
        _application: &str,
        _entrypoint: &str,
        _payload: &Value,
    ) -> Option<&'static str> {
        None
    }

    /// Optional cross-package workflow delegation before warm-session acquisition.
    fn delegate_prepared(&self, prepared: PreparedInvocation) -> Result<PreparedDelegation> {
        Ok(PreparedDelegation::Local(prepared))
    }

    /// Pre-load validation executed BEFORE warm cache lookup or GPU weight allocation.
    fn validate_before_load(
        &self,
        prepared: &PreparedInvocation,
        weights: &WeightSlots,
    ) -> Result<()>;

    /// Optional warm cache key override specification.
    fn warm_session_key(
        &self,
        prepared: &PreparedInvocation,
        weights: &WeightSlots,
        profile: InferenceProfile,
    ) -> Option<WarmSessionKeySpec>;

    /// Construct a resident warm [`ModelSession`] from `engine` and `weights`.
    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>>;

    /// Construct a resident warm [`ModelSession`] with access to the resolved [`WarmSessionKeySpec`].
    fn load_session_for(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
        key: Option<&WarmSessionKeySpec>,
    ) -> Result<Box<dyn ModelSession>>;

    /// Construct a DiT-only multi-GPU follower [`ModelSession`] for ranks `1..P-1`.
    fn load_follower_session(
        &self,
        _engine: Arc<Engine>,
        _weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Err(ModelError::Strassen(strassen::Error::Unsupported(format!(
            "plugin `{}` does not support multi-GPU follower sessions",
            self.plugin_spec().id
        ))))
    }

    /// Validate and prepare a wire payload before staged inputs arrive (`PrepareRequest`).
    fn prepare_wire(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation>;

    /// Resolve staged media references inside `prepared` once `Invoke.inputs` arrive.
    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()>;

    /// Execute a previously prepared & resolved invocation.
    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput>;

    /// Single-shot convenience: prepare wire JSON, resolve staged inputs from `ctx`, and execute.
    fn run_wire(
        &self,
        ctx: &mut RunCtx<'_>,
        entrypoint: &str,
        payload: Value,
    ) -> Result<ModelOutput>;

    /// Execute one values-free model forward step on an [`Engine::dry_run`] [`StepCtx`] (`cr-415`).
    fn dry_run_step(
        &self,
        ctx: &mut StepCtx,
        geom: &DenoiseGeometry,
        weights: &WeightSlots,
    ) -> Result<()>;

    /// Execute one dry-run step with optional prepared request and [`DryRunOptions`].
    fn dry_run_step_for_prepared(
        &self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots,
        prepared: Option<&PreparedInvocation>, options: &DryRunOptions,
    ) -> Result<()>;

    /// Record a Stage-1 [`DryRunTape`] with logical `(world_size, rank)`, prepared request, and options.
    #[allow(clippy::too_many_arguments)]
    fn build_dry_run_tape_with_options(
        &self, arch: SmArch, world_size: usize, rank: usize, geom: &DenoiseGeometry,
        weights: &WeightSlots, prepared: Option<&PreparedInvocation>, options: &DryRunOptions,
    ) -> Result<DryRunTape>;

    /// Record a Stage-1 [`DryRunTape`] (`cr-415`) via [`Self::dry_run_step`] on [`Engine::dry_run`].
    fn build_dry_run_tape(
        &self,
        arch: SmArch,
        world_size: usize,
        rank: usize,
        geom: &DenoiseGeometry,
        weights: &WeightSlots,
    ) -> Result<DryRunTape>;
}

impl<P: ModelPlugin> ErasedModelPlugin for P {
    fn plugin_spec(&self) -> &'static ModelSpec {
        ModelPlugin::spec(self)
    }

    fn parallel_degrees(&self) -> &'static [usize] {
        ModelPlugin::parallel_degrees(self)
    }

    fn default_profile_for_prepared(&self, prepared: &PreparedInvocation) -> InferenceProfile {
        ModelPlugin::default_profile_for_prepared(self, prepared)
    }

    fn manages_own_adapters(&self) -> bool {
        ModelPlugin::manages_own_adapters(self)
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        ModelPlugin::wire_fields_for_entrypoint(self, entrypoint)
    }

    fn plugin_companion_specs(&self) -> &'static [&'static ModelSpec] {
        ModelPlugin::companion_specs(self)
    }

    fn companion_slots(&self) -> &'static [CompanionSlotSpec] {
        ModelPlugin::companion_slots(self)
    }

    fn is_excluded_adapter_slot(&self, slot_name: &str) -> bool {
        ModelPlugin::is_excluded_adapter_slot(self, slot_name)
    }

    fn resolve_entrypoint_alias(
        &self,
        application: &str,
        entrypoint: &str,
        payload: &Value,
    ) -> Option<&'static str> {
        ModelPlugin::resolve_entrypoint_alias(self, application, entrypoint, payload)
    }

    fn delegate_prepared(&self, prepared: PreparedInvocation) -> Result<PreparedDelegation> {
        ModelPlugin::delegate_prepared(self, prepared)
    }

    fn validate_before_load(
        &self,
        prepared: &PreparedInvocation,
        weights: &WeightSlots,
    ) -> Result<()> {
        ModelPlugin::validate_before_load(self, prepared, weights)
    }

    fn warm_session_key(
        &self,
        prepared: &PreparedInvocation,
        weights: &WeightSlots,
        profile: InferenceProfile,
    ) -> Option<WarmSessionKeySpec> {
        ModelPlugin::warm_session_key(self, prepared, weights, profile)
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        ModelPlugin::load_session(self, engine, weights)
    }

    fn load_session_for(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
        key: Option<&WarmSessionKeySpec>,
    ) -> Result<Box<dyn ModelSession>> {
        ModelPlugin::load_session_for(self, engine, weights, key)
    }

    fn load_follower_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        ModelPlugin::load_follower_session(self, engine, weights)
    }

    fn prepare_wire(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<PreparedInvocation> {
        ModelPlugin::prepare(self, entrypoint, payload, meta)
    }

    fn resolve_staged_prepared(
        &self,
        prepared: &mut PreparedInvocation,
        staged: &StagedInputs,
    ) -> Result<()> {
        ModelPlugin::resolve_staged_prepared(self, prepared, staged)
    }

    fn run_prepared(
        &self,
        ctx: &mut RunCtx<'_>,
        prepared: PreparedInvocation,
    ) -> Result<ModelOutput> {
        ModelPlugin::run_prepared(self, ctx, prepared)
    }

    fn run_wire(
        &self,
        ctx: &mut RunCtx<'_>,
        entrypoint: &str,
        payload: Value,
    ) -> Result<ModelOutput> {
        let meta = PrepareMeta::default();
        let mut prepared = self.prepare_wire(entrypoint, payload, &meta)?;
        self.resolve_staged_prepared(&mut prepared, ctx.staged_inputs())?;
        self.run_prepared(ctx, prepared)
    }

    fn dry_run_step(
        &self,
        ctx: &mut StepCtx,
        geom: &DenoiseGeometry,
        weights: &WeightSlots,
    ) -> Result<()> {
        ModelPlugin::dry_run_step(self, ctx, geom, weights)
    }

    fn dry_run_step_for_prepared(
        &self, ctx: &mut StepCtx, geom: &DenoiseGeometry, weights: &WeightSlots,
        prepared: Option<&PreparedInvocation>, options: &DryRunOptions,
    ) -> Result<()> {
        ModelPlugin::dry_run_step_for_prepared(self, ctx, geom, weights, prepared, options)
    }

    fn build_dry_run_tape_with_options(
        &self, arch: SmArch, world_size: usize, rank: usize, geom: &DenoiseGeometry,
        weights: &WeightSlots, prepared: Option<&PreparedInvocation>, options: &DryRunOptions,
    ) -> Result<DryRunTape> {
        ModelPlugin::build_dry_run_tape_with_options(self, arch, world_size, rank, geom, weights, prepared, options)
    }

    fn build_dry_run_tape(
        &self,
        arch: SmArch,
        world_size: usize,
        rank: usize,
        geom: &DenoiseGeometry,
        weights: &WeightSlots,
    ) -> Result<DryRunTape> {
        ModelPlugin::build_dry_run_tape(self, arch, world_size, rank, geom, weights)
    }
}
