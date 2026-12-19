//! Acyclic `ModelPlugin`, `ModelSession`, and object-safe `ErasedModelPlugin` traits (`cr-402`).
//!
//! Model crates implement [`ModelPlugin`] cleanly with ZERO dependency on `cozy-runtime`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use cozy_plugin_spec::{InputFieldSpec, ModelInputs, ModelOutput, ModelSpec, StagedInputs};
use serde_json::Value;
use strassen::adapter::LoraSet;
use strassen::{DenoiseGeometry, Engine};

use crate::ctx::RunCtx;
use crate::error::{ModelError, Result};
use crate::text_encoder::TextEncodeRequest;
use crate::weights::WeightSlots;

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

/// Strongly-typed model execution contract implemented by every migrated model crate.
pub trait ModelPlugin: Send + Sync {
    /// Single-source-of-truth `#[derive(ModelInputs)]` schema type for the primary entrypoint.
    type Inputs: ModelInputs + Send + 'static;

    /// Canonical static specification (`slug`, aliases, entrypoints, slots, canvas/prompting).
    fn spec(&self) -> &'static ModelSpec;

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

    /// Execute one validated primary-entrypoint invocation against `ctx`.
    fn run(&self, ctx: &mut RunCtx<'_>, inputs: Self::Inputs) -> Result<ModelOutput>;

    /// Construct a resident warm [`ModelSession`] for reuse across invokes on the same device &
    /// checkpoint set. Stateless plugins inherit the default [`StatelessSession`].
    fn load_session(
        &self,
        engine: Arc<Engine>,
        _weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        Ok(Box::new(StatelessSession::new(engine)))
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
        if let Some(obj) = payload.as_object() {
            for k in obj.keys() {
                self.spec().check_retired_field(Some(expected), k)?;
            }
        }
        let inputs = Self::Inputs::from_wire_value(payload)?;
        Ok(PreparedInvocation {
            entrypoint: expected.to_owned(),
            request: Box::new(inputs),
            features: BTreeMap::new(),
            geometry: None,
            adjustments: Vec::new(),
            text_pre_encode: None,
            turbo: false,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
        })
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
}

/// Object-safe erased plugin contract hosted inside `cozy-runtime`'s `PluginRegistry`.
pub trait ErasedModelPlugin: Send + Sync {
    /// Static model specification.
    fn plugin_spec(&self) -> &'static ModelSpec;

    /// Full wire [`InputFieldSpec`] slice accepted by `entrypoint`.
    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]>;

    /// Optional companion model specifications served by this same plugin.
    fn plugin_companion_specs(&self) -> &'static [&'static ModelSpec] {
        &[]
    }

    /// Construct a resident warm [`ModelSession`] from `engine` and `weights`.
    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>>;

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
}

impl<P: ModelPlugin> ErasedModelPlugin for P {
    fn plugin_spec(&self) -> &'static ModelSpec {
        ModelPlugin::spec(self)
    }

    fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        ModelPlugin::wire_fields_for_entrypoint(self, entrypoint)
    }

    fn plugin_companion_specs(&self) -> &'static [&'static ModelSpec] {
        ModelPlugin::companion_specs(self)
    }

    fn load_session(
        &self,
        engine: Arc<Engine>,
        weights: &WeightSlots,
    ) -> Result<Box<dyn ModelSession>> {
        ModelPlugin::load_session(self, engine, weights)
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
}
