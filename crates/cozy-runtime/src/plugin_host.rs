//! Thin `cozy-runtime` `PluginRegistry` + `PluginHost` dispatch layer (`cr-402` S6, `cr-406`,
//! `cr-410` Wave 5, `cr-419`).
//!
//! 100% of built-in non-LLM models resolve and execute exclusively through [`PluginRegistry`] and
//! Strassen v1 [`ModelPlugin`] (zero legacy `ModelApp`, `AppRegistry`, or `ModelFamily` layers).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cozy_plugin_spec::{
    ImageFormat as PluginImageFormat, MediaKind, ModelOutput, ModelSpec, ResolvedStagedMedia,
    SchemaError, StagedInputs as PluginStagedInputs,
};
use serde_json::Value;
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet};
use strassen::engine::Engine;
use strassen::{
    DenoiseGeometry, DitArchitecture, Error, InspectPlanReport, Result, SmArch,
    inspect_header_with_architecture,
};
use strassen_model::{
    EmittedSidecar, EmittedVideo, ErasedModelPlugin, ModelError, ModelPlugin, ModelSession,
    PrepareMeta as PluginPrepareMeta, PreparedInvocation, RunCtx as PluginRunCtx, RunProgressSink,
    TextEncodeOutput, TextEncodeRefMedia, TextEncodeRequest, TextEncoderService, UlyssesContext,
    VramReliever,
};
use tensorfs::format::{Component, Header};
use thiserror::Error;

use crate::host_binding::{
    AppBinding, AppImageItem, AppOutputs, AppSidecarArtifact, LoadCtx,
    PrepareMeta as HostPrepareMeta, ResolvePreparedError, RunCtx as HostRunCtx,
    strip_unconsumed_host_fields_with_adjustments,
};
use crate::llm_client::{
    CozyLlamaClient, ExtractedHiddenStates, LlmClientConfig, LlmHiddenStateQuery, LlmRefMedia,
    LlmRgbImage, LlmVideoClip, Qwen3VlMode, SharedLlmClientCache, resolve_hidden_states_cached,
    resolve_hidden_states_cached_with_stage, resolve_hidden_states_f32_cached,
    resolve_hidden_states_with_client,
};
use crate::media_io::{
    BoundReference, ImageFormat as RuntimeImageFormat, ReferenceRole, StagedInputError,
    parse_sha256_digest,
};
use crate::server::{
    GeneratedImage, OutputSchema, send_progress_frame, send_stage_frame,
    send_stage_frame_with_phase, send_text_delta,
};
use crate::warm_cache::{ConstructionWarmCache, WarmAdapterKey};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::{SharedFlux2VaeEntry, SharedVaeKey, WarmRunner, WarmRunnerKey};

#[path = "native_te_adapter.rs"]
pub mod native_te_adapter;

pub use native_te_adapter::{
    HybridTextEncoder, NATIVE_TE_QUALIFIED_ARCHES, NativeTeCacheKey, NativeTeEligibility,
    NativeTeFallbackReason, NativeTeSourceKind, ResolvedNativeTeSource, SharedNativeTeCache,
    TeLayerParityMetrics, TeParityMetrics, TeParityQualification, TeParityQualifyConfig,
    evaluate_native_te_eligibility, evaluate_native_te_eligibility_with_qualified,
    is_native_te_arch_eligible, is_native_te_candidate_arch, resolve_native_te_source,
    te_parity_diff, te_parity_qualify,
};

/// Typed errors returned by [`PluginRegistry`] and [`PluginHost`].
#[derive(Debug, Error)]
pub enum PluginHostError {
    #[error("plugin `{id}` is already registered in PluginRegistry")]
    DuplicatePlugin { id: String },
    #[error("plugin `{id}` alias `{alias}` collides with already-registered plugin `{existing}`")]
    AliasCollision {
        id: String,
        alias: String,
        existing: String,
    },
    #[error("no ModelPlugin registered for `{query}`")]
    UnknownPlugin { query: String },
    #[error("plugin `{id}` does not declare entrypoint `{entrypoint}`")]
    UnsupportedEntrypoint { id: String, entrypoint: String },
    #[error(transparent)]
    Model(#[from] ModelError),
}

fn normalize_lookup_key(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed.strip_prefix("_/").unwrap_or(trimmed).to_owned()
}

/// Registry mapping canonical [`ModelSpec::id`], `spec.family`, short family slugs, and aliases
/// to [`ErasedModelPlugin`] instances (`cr-402` S6, `cr-406`).
#[derive(Default)]
pub struct PluginRegistry {
    by_canonical_id: BTreeMap<&'static str, Arc<dyn ErasedModelPlugin>>,
    lookup: BTreeMap<String, &'static str>,
}

impl std::fmt::Debug for PluginRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginRegistry")
            .field("ids", &self.by_canonical_id.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl PluginRegistry {
    /// Construct an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct the default built-in registry of migrated [`ModelPlugin`]s.
    ///
    /// Waves 1–4 add one `reg.register(...)` line per migrated model crate while deleting its
    /// `*_app.rs` wrapper in the same PR series (`cr-406`, `cr-407`, `cr-419` Option (a)).
    pub fn default_builtin() -> Self {
        let mut reg = Self::new();
        reg.register(flux_3_klein::Flux3KleinPlugin::new())
            .expect("built-in Flux3KleinPlugin registration must never collide");
        reg.register(flux_2::Flux2Plugin::new())
            .expect("built-in Flux2Plugin registration must never collide");
        reg.register(moss_image::MossImagePlugin::new())
            .expect("built-in MossImagePlugin registration must never collide");
        reg.register(ltx_2_5::Ltx25Plugin::new())
            .expect("built-in Ltx25Plugin registration must never collide");
        reg.register(kandinsky_6::Kandinsky6Plugin::new())
            .expect("built-in Kandinsky6Plugin registration must never collide");
        reg.register(hunyuan_image_3::HunyuanImage3Plugin::new())
            .expect("built-in HunyuanImage3Plugin registration must never collide");
        reg.register(hy_nomas::HyNomasPlugin::new())
            .expect("built-in HyNomasPlugin registration must never collide");
        reg.register(hidream_o1::HiDreamO1Plugin::new())
            .expect("built-in HiDreamO1Plugin registration must never collide");
        reg.register(anima::AnimaPlugin::new())
            .expect("built-in AnimaPlugin registration must never collide");
        reg.register(qwen_image_2::QwenImage2Plugin::new())
            .expect("built-in QwenImage2Plugin registration must never collide");
        reg.register(ideogram_4_6::Ideogram46Plugin::new())
            .expect("built-in Ideogram46Plugin registration must never collide");
        reg.register(fibo_2::Fibo2Plugin::new())
            .expect("built-in Fibo2Plugin registration must never collide");
        reg.register(krea_2::Krea2Plugin::new())
            .expect("built-in Krea2Plugin registration must never collide");
        reg.register(sdxl::SdxlPlugin::new())
            .expect("built-in SdxlPlugin registration must never collide");
        reg.register(birefnet::BiRefNetPlugin::new())
            .expect("built-in BiRefNetPlugin registration must never collide");
        reg.register(face_swap::FaceIdentityPlugin::new())
            .expect("built-in FaceIdentityPlugin registration must never collide");
        reg.register(upscale_dat2::UpscaleDat2Plugin::new())
            .expect("built-in UpscaleDat2Plugin registration must never collide");
        reg.register(relayvsr::RelayVsrPlugin::new())
            .expect("built-in RelayVsrPlugin registration must never collide");
        reg.register(minimax_h3::MinimaxH3Plugin::new())
            .expect("built-in MinimaxH3Plugin registration must never collide");
        reg.register(minimax_h3::MinimaxH3ImagePlugin::new())
            .expect("built-in MinimaxH3ImagePlugin registration must never collide");
        reg.register(minimax_h3::PH3ImagePlugin::new())
            .expect("built-in PH3ImagePlugin registration must never collide");
        reg.register(qwen_lm::NativeLlmPlugin)
            .expect("built-in NativeLlmPlugin registration must never collide");
        reg
    }

    /// Register a strongly-typed [`ModelPlugin`].
    pub fn register<P: ModelPlugin + 'static>(
        &mut self,
        plugin: P,
    ) -> std::result::Result<(), PluginHostError> {
        self.register_erased(Arc::new(plugin))
    }

    /// Register an erased plugin, refusing duplicate canonical IDs or alias collisions loudly.
    pub fn register_erased(
        &mut self,
        plugin: Arc<dyn ErasedModelPlugin>,
    ) -> std::result::Result<(), PluginHostError> {
        let spec = plugin.plugin_spec();
        if self.by_canonical_id.contains_key(spec.id) {
            return Err(PluginHostError::DuplicatePlugin {
                id: spec.id.to_owned(),
            });
        }

        // Pre-validate all lookup keys (canonical id, short slug, family slug, aliases, plus any
        // companion ModelSpecs sharing this plugin family) atomically.
        // Cross-package workflow plugins (e.g. `_/orbit` sharing `family: "minimax-h3"` and
        // calling `minimax-h3/ref2va_segment`) do NOT claim their delegated `spec.family` slug
        // so the base model family continues resolving to its own plugin/app.
        let mut keys = Vec::with_capacity(4 + spec.aliases.len() * 2);
        let mut push_spec_keys = |s: &'static ModelSpec| {
            let is_cross_package_workflow = s.entrypoints.iter().any(|ep| !ep.calls.is_empty());
            keys.push(s.id.to_owned());
            keys.push(normalize_lookup_key(s.id));
            if !is_cross_package_workflow && !s.family.trim().is_empty() {
                keys.push(s.family.trim().to_owned());
                keys.push(normalize_lookup_key(s.family));
            }
            for &alias in s.aliases {
                keys.push(alias.to_owned());
                keys.push(normalize_lookup_key(alias));
            }
        };
        push_spec_keys(spec);
        for &comp in plugin.plugin_companion_specs() {
            push_spec_keys(comp);
        }
        keys.sort();
        keys.dedup();

        for key in &keys {
            if let Some(&existing) = self.lookup.get(key) {
                return Err(PluginHostError::AliasCollision {
                    id: spec.id.to_owned(),
                    alias: key.clone(),
                    existing: existing.to_owned(),
                });
            }
        }

        for key in keys {
            self.lookup.insert(key, spec.id);
        }
        self.by_canonical_id.insert(spec.id, plugin);
        Ok(())
    }

    /// Resolve a registered plugin by canonical `id`, `family` slug, short name (without `_/`),
    /// or alias.
    pub fn resolve(&self, id_or_alias: &str) -> Option<&Arc<dyn ErasedModelPlugin>> {
        let q = id_or_alias.trim();
        if q.is_empty() {
            return None;
        }
        let canonical = self
            .lookup
            .get(q)
            .or_else(|| self.lookup.get(&normalize_lookup_key(q)))?;
        self.by_canonical_id.get(canonical)
    }

    /// Returns `true` if `id_or_alias` resolves to a migrated [`ModelPlugin`].
    pub fn contains(&self, id_or_alias: &str) -> bool {
        self.resolve(id_or_alias).is_some()
    }

    /// Number of registered plugins.
    pub fn len(&self) -> usize {
        self.by_canonical_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_canonical_id.is_empty()
    }

    /// Every package the registered plugins serve, companions included, sorted by id.
    pub fn packages(&self) -> Vec<&'static ModelSpec> {
        let mut out: Vec<&'static ModelSpec> = self
            .by_canonical_id
            .values()
            .flat_map(|p| {
                std::iter::once(p.plugin_spec()).chain(p.plugin_companion_specs().iter().copied())
            })
            .collect();
        out.sort_by_key(|spec| spec.id);
        out
    }

    /// Validate a `cozy.package/1` interface document against a registered plugin's [`ModelSpec`]
    /// at `Load` time before opening checkpoints.
    ///
    /// Supports flat and nested `cozy.package/1` field declarations and the
    /// compact `functions[*].inputs` object format used by unit tests.
    pub fn validate_package_interface(
        &self,
        id_or_alias: &str,
        interface_doc: &Value,
    ) -> std::result::Result<(), String> {
        let Some(plugin) = self.resolve(id_or_alias) else {
            return Ok(());
        };
        let primary_spec = plugin.plugin_spec();
        let companion_specs = plugin.plugin_companion_specs();
        for raw in api::interface::entrypoints(interface_doc) {
            let func = api::interface::normalized_function(raw)?;
            let Some(ep_name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            let is_weights_derive = ep_name == "quantize"
                || func
                    .get("weights_outputs")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| !arr.is_empty())
                || func
                    .get("module")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        func.get("invocable")
                            .and_then(|inv| inv.get("module"))
                            .and_then(Value::as_str)
                    })
                    .is_some_and(|m| {
                        m.starts_with("cozy_runtime.derive.") || m.ends_with(".lanes")
                    });
            if is_weights_derive {
                continue;
            }
            let resolved_ep = primary_spec
                .entrypoint(ep_name)
                .map(|ep| (primary_spec, ep))
                .or_else(|| {
                    companion_specs
                        .iter()
                        .find_map(|cs| cs.entrypoint(ep_name).map(|ep| (*cs, ep)))
                });
            let wire_fields = plugin.wire_fields_for_entrypoint(ep_name);
            if resolved_ep.is_none() && wire_fields.is_none() {
                return Err(format!(
                    "manifest for plugin `{}` declares unknown entrypoint `{ep_name}`",
                    primary_spec.id
                ));
            }
            let (spec, ep_spec) = match resolved_ep {
                Some((s, e)) => (s, Some(e)),
                None => (primary_spec, None),
            };

            let mut declared_fields: Vec<String> = Vec::new();
            if let Some(fields) = func
                .get("request")
                .and_then(|r| r.get("fields"))
                .and_then(Value::as_array)
            {
                for f in fields {
                    if let Some(name) = f.get("name").and_then(Value::as_str) {
                        declared_fields.push(name.to_owned());
                    }
                }
            }
            if let Some(inputs) = func.get("inputs").and_then(Value::as_object) {
                for name in inputs.keys() {
                    declared_fields.push(name.clone());
                }
            }

            let ep_retired = ep_spec.map(|e| e.retired_fields).unwrap_or(&[]);
            let accepted_fields = wire_fields
                .or_else(|| ep_spec.map(|e| e.fields))
                .unwrap_or(&[]);
            for field_name in &declared_fields {
                if let Some(retired) = ep_retired
                    .iter()
                    .chain(spec.retired_fields.iter())
                    .find(|r| r.name == field_name)
                {
                    return Err(format!(
                        "manifest for plugin `{}` entrypoint `{ep_name}` declares retired field `{field_name}`: {}",
                        spec.id, retired.reason
                    ));
                }
                let accepted = accepted_fields
                    .iter()
                    .any(|f| f.name == field_name || f.aliases.contains(&field_name.as_str()));
                if !accepted {
                    return Err(format!(
                        "manifest for plugin `{}` entrypoint `{ep_name}` declares field `{field_name}` not accepted by its ModelInputs schema",
                        spec.id
                    ));
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Checkpoint Architecture Identification & Offline VMM Plan Inspection
// ============================================================================

/// Identified model metadata from a `cozytensors/1` [`Header`]: canonical [`ModelSpec::family`]
/// slug, variant name, primary component name, and optional [`DitArchitecture`] for VMM schedule
/// planning (`cr-410` Wave 5, replacing legacy `dispatch.rs` & `enum ModelFamily`).
pub struct ResolvedCheckpoint {
    family: &'static str,
    variant: String,
    component: String,
    dit: Option<Box<dyn DitArchitecture>>,
}

impl ResolvedCheckpoint {
    pub fn from_dit(arch: Box<dyn DitArchitecture>) -> Self {
        let family = arch.family();
        let variant = arch.variant_name();
        let component = arch.component_name().to_owned();
        Self {
            family,
            variant,
            component,
            dit: Some(arch),
        }
    }

    pub fn non_dit(
        family: &'static str,
        variant: impl Into<String>,
        component: impl Into<String>,
    ) -> Self {
        Self {
            family,
            variant: variant.into(),
            component: component.into(),
            dit: None,
        }
    }

    #[inline]
    pub fn family(&self) -> &'static str {
        self.family
    }

    #[inline]
    pub fn variant_name(&self) -> &str {
        &self.variant
    }

    #[inline]
    pub fn component_name(&self) -> &str {
        &self.component
    }

    #[inline]
    pub fn as_dit(&self) -> Option<&dyn DitArchitecture> {
        self.dit.as_deref()
    }
}

/// A single list of ordinary transformer constructors. A selected built-in binds by its
/// existing catalog ID. Bare checkpoint inspection and legacy bindings have no package, so
/// only that path consults foreign class names or structural detectors.
enum TransformerSource<'a> {
    Package(&'a ModelSpec),
    Inspect(&'a Component),
}

type TransformerLoader = fn(&Component) -> Result<Box<dyn DitArchitecture>>;

fn transformer_loader(source: TransformerSource<'_>) -> Option<TransformerLoader> {
    use cozy_model_catalog::models;
    macro_rules! candidate {
        ($package:ident, $detect:path, $model:ty) => {
            if match source {
                TransformerSource::Package(spec) => spec.id == models::$package::SPEC.id,
                TransformerSource::Inspect(comp) => $detect(comp),
            } {
                return Some(|comp| {
                    let model = <$model>::from_component(comp)
                        .map_err(|e| Error::Config(e.to_string()))?;
                    Ok(Box::new(model))
                });
            }
        };
    }
    candidate!(flux_2, flux_2::looks_like_flux2_component, flux_2::Flux2Model);
    candidate!(flux_3_klein, flux_3_klein::looks_like_flux3_klein_component, flux_3_klein::Flux3KleinModel);
    candidate!(hunyuan_image_3, hunyuan_image_3::looks_like_hunyuan_image_3_component, hunyuan_image_3::HunyuanImage3Model);
    candidate!(krea_2, krea_2::looks_like_krea2_component, krea_2::Krea2Model);
    candidate!(anima, anima::looks_like_anima_component, anima::AnimaModel);
    candidate!(moss_image, moss_image::looks_like_moss_image_component, moss_image::MossImageModel);
    candidate!(fibo_2, fibo_2::looks_like_fibo2_component, fibo_2::Fibo2Model);
    candidate!(ideogram_4_6, ideogram_4_6::looks_like_ideogram46_component, ideogram_4_6::Ideogram46Model);
    candidate!(hidream_o1, hidream_o1::looks_like_hidream_o1_component, hidream_o1::HiDreamO1Model);
    candidate!(hy_nomas, hy_nomas::looks_like_hy_nomas_component, hy_nomas::HyNomasModel);
    None
}

/// Use the same binding at prewarm and load. The component list is essential: a LoRA,
/// a control net or an encoder may contain tensors under a transformer prefix too.
pub(crate) struct DeclaredTransformer {
    spec: &'static ModelSpec,
    load: TransformerLoader,
    component: &'static str,
}

impl DeclaredTransformer {
    /// Keep every declared main slot. Canvas can switch between full and turbo
    /// after load, so the second slot must be validated even when it is idle.
    pub(crate) fn selections(
        bindings: &[&executor_api::Binding],
        fallback_app: &str,
    ) -> Result<BTreeMap<usize, Self>> {
        let mut required_by = None;
        let selections: BTreeMap<_, _> = bindings.iter().enumerate().filter_map(|(index, binding)| {
            let app = if binding.application.is_empty() { fallback_app } else { &binding.application };
            let spec = cozy_model_catalog::find_spec_by_application(app)?;
            let load = transformer_loader(TransformerSource::Package(spec))?;
            let (function, name) = binding.model_binding_path.rsplit_once(".models.")?;
            let entry = spec.entrypoint(function)?;
            let direct_slots = entry.slots.unwrap_or(spec.slots);
            let promoted_slots = entry.calls.iter()
                .filter(|call| spec.matches_id(call.package))
                .flat_map(|call| call.models);
            if direct_slots.iter().chain(promoted_slots.clone())
                .any(|slot| slot.primary_transformer_component().is_some())
            {
                required_by = Some((spec.id, entry.name));
            }
            let direct = direct_slots.iter().find(|s| s.name == name);
            let component = if let Some(slot) = direct {
                slot.primary_transformer_component()?
            } else {
                // Engine can promote a same-package child slot onto the parent.
                // Accept only a role shared by all matching declarations.
                let mut promoted = promoted_slots.filter(|slot| slot.name == name);
                let first = promoted.next()?;
                let component = first.primary_transformer_component()?;
                if !promoted.all(|slot| slot.class == first.class
                    && slot.primary_transformer_component() == Some(component)) {
                    return None;
                }
                component
            };
            Some((index, Self { spec, load, component }))
        }).collect();
        // A prewarm hint may carry only the companions of an on-demand
        // network. Never run the legacy detector on those checkpoints.
        if selections.is_empty() && let Some((package, function)) = required_by {
            return Err(Error::Weights(format!(
                "{package}/{function} requires a main checkpoint, only companions were supplied"
            )));
        }
        Ok(selections)
    }

    /// The primary layout is resolved by the caller for admission. Validate
    /// all additional denoisers here without retaining a second layout.
    pub(crate) fn bind(
        &self,
        header: &Header,
        components: &[String],
        have_primary: bool,
    ) -> Result<Option<ResolvedCheckpoint>> {
        let resolved = self.resolve(header, components)?;
        if have_primary {
            let arch = resolved.as_dit().ok_or_else(|| Error::Weights(
                format!("{} requires a transformer", self.spec.id)
            ))?;
            strassen::weights::CheckpointResolver::resolve(header, arch)?;
            Ok(None)
        } else {
            Ok(Some(resolved))
        }
    }

    pub(crate) fn resolve(&self, header: &Header, components: &[String]) -> Result<ResolvedCheckpoint> {
        if !components.is_empty() && !components.iter().any(|c| c == self.component) {
            return Err(Error::Weights(format!(
                "{} requires component {} but the binding selected {:?}", self.spec.id, self.component, components
            )));
        }
        let component = header.component(self.component).ok_or_else(|| {
            Error::Weights(format!("{} requires component {}", self.spec.id, self.component))
        })?;
        let model = (self.load)(component)?;
        if model.family() != self.spec.family || model.component_name() != component.name {
            return Err(Error::Config(format!(
                "package {} requires {} {}, resolved {} {}",
                self.spec.id, self.spec.family, self.component, model.family(), model.component_name()
            )));
        }
        // CheckpointResolver validates the complete weight contract before any GPU work.
        Ok(ResolvedCheckpoint::from_dit(model))
    }
}

fn try_resolve_dit_component(
    comp: &Component,
    header: &Header,
) -> Result<Option<Box<dyn DitArchitecture>>> {
    if let Some(load) = transformer_loader(TransformerSource::Inspect(comp)) {
        return load(comp).map(Some);
    }
    if minimax_h3::looks_like_minimax_h3_component(comp) {
        let has_ph3_connector = header
            .components()
            .iter()
            .any(minimax_h3::looks_like_ph3_text_connector_component);
        let has_audio_vae = header.component("audio_vae").is_some();
        if has_ph3_connector && !has_audio_vae {
            let model = minimax_h3::PH3ImageModel::from_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            return Ok(Some(Box::new(model)));
        }
        let model = minimax_h3::MinimaxH3Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if minimax_h3::looks_like_minimax_h3_image_component(comp) {
        let model = minimax_h3::MinimaxH3ImageModel::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if ltx_2_5::looks_like_ltx25_component(comp) {
        let model =
            ltx_2_5::Ltx25Model::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if kandinsky_6::looks_like_kandinsky6_sr_component(comp) {
        let model = kandinsky_6::Kandinsky6SRModel::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if kandinsky_6::looks_like_kandinsky6_component(comp) {
        let model = kandinsky_6::Kandinsky6Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if qwen_image_2::looks_like_qwen_image_2_component(comp) {
        let model = qwen_image_2::QwenImage2Model::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if sdxl::looks_like_sdxl_unet(comp) {
        let model =
            sdxl::SdxlModel::from_component(comp).map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    if relayvsr::looks_like_wan_vsr_component(comp) {
        let wan = relayvsr::WanVsrConfig::from_component(comp)
            .map_err(|e| Error::Config(e.to_string()))?;
        let flash_comp = header
            .component(relayvsr::FLASH_COMPONENT_NAME)
            .filter(|c| relayvsr::looks_like_flash_vsr_component(c))
            .or_else(|| {
                header
                    .components()
                    .iter()
                    .find(|c| relayvsr::looks_like_flash_vsr_component(c))
            });
        let flash = match flash_comp {
            Some(fc) => relayvsr::FlashVsrConfig::from_component(fc)
                .map_err(|e| Error::Config(e.to_string()))?,
            None => relayvsr::FlashVsrConfig::canonical(),
        };
        let model = relayvsr::RelayVsrModel::new(relayvsr::RelayVsrConfig { wan, flash })
            .map_err(|e| Error::Config(e.to_string()))?;
        return Ok(Some(Box::new(model)));
    }
    Ok(None)
}

fn try_resolve_non_dit_component(comp: &Component) -> Result<Option<ResolvedCheckpoint>> {
    if upscale_dat2::looks_like_upscale_dat2_component(comp) {
        let (config, _) = upscale_dat2::infer_dat2_config_from_component(comp)?;
        return Ok(Some(ResolvedCheckpoint::non_dit(
            "upscale-dat2",
            format!("upscale-dat2-{}x", config.scale),
            &comp.name,
        )));
    }
    if birefnet::looks_like_birefnet_component(comp) {
        let (config, _) = birefnet::infer_birefnet_config_from_component(comp)?;
        let variant = if config.embed_dim == 192 {
            "birefnet-swin-l".to_owned()
        } else {
            format!("birefnet-d{}", config.embed_dim)
        };
        return Ok(Some(ResolvedCheckpoint::non_dit(
            "bi-ref-net",
            variant,
            &comp.name,
        )));
    }
    if face_detailer::looks_like_yunet_component(comp) {
        let (config, _) = face_detailer::infer_yunet_config_from_component(comp)?;
        let variant = match config.variant {
            face_detailer::YuNetVariant::Nano => "face-identity-yunet-n",
            face_detailer::YuNetVariant::Small => "face-identity-yunet-s",
        };
        return Ok(Some(ResolvedCheckpoint::non_dit(
            "face-identity",
            variant,
            &comp.name,
        )));
    }
    if face_swap::looks_like_arcface_component(comp) {
        let (config, _) = face_swap::infer_arcface_config_from_component(comp)?;
        return Ok(Some(ResolvedCheckpoint::non_dit(
            "face-identity",
            format!("face-identity-{}", config.model_name),
            &comp.name,
        )));
    }
    if face_swap::looks_like_adain_swapper_component(comp) {
        let (config, _) = face_swap::infer_adain_swapper_config_from_component(comp)?;
        return Ok(Some(ResolvedCheckpoint::non_dit(
            "face-identity",
            format!("face-identity-{}", config.model_name),
            &comp.name,
        )));
    }
    Ok(None)
}

/// Identify the DiT/UNet [`DitArchitecture`] described by a `cozytensors/1` [`Header`].
pub fn resolve_architecture(header: &Header) -> Result<Box<dyn DitArchitecture>> {
    for name in ["transformer", "unet", relayvsr::WAN_COMPONENT_NAME] {
        if let Some(comp) = header.component(name)
            && let Some(arch) = try_resolve_dit_component(comp, header)?
        {
            return Ok(arch);
        }
    }
    for comp in header.components() {
        if let Some(arch) = try_resolve_dit_component(comp, header)? {
            return Ok(arch);
        }
    }
    let names: Vec<String> = header
        .components()
        .iter()
        .map(|c| format!("{}:{}", c.name, c.class.name))
        .collect();
    Err(Error::UnsupportedArchitecture(format!(
        "No supported diffusion model architecture found in this checkpoint (components: {})",
        names.join(", ")
    )))
}

/// Identify any supported Strassen model (DiT/UNet or standalone vision model) from a
/// `cozytensors/1` [`Header`].
pub fn resolve_checkpoint(header: &Header) -> Result<ResolvedCheckpoint> {
    for name in ["transformer", "unet", relayvsr::WAN_COMPONENT_NAME] {
        if let Some(comp) = header.component(name)
            && let Some(arch) = try_resolve_dit_component(comp, header)?
        {
            return Ok(ResolvedCheckpoint::from_dit(arch));
        }
    }
    if let Some(comp) = header.component("model") {
        if let Some(arch) = try_resolve_dit_component(comp, header)? {
            return Ok(ResolvedCheckpoint::from_dit(arch));
        }
        if let Some(model) = try_resolve_non_dit_component(comp)? {
            return Ok(model);
        }
    }
    for comp in header.components() {
        if let Some(arch) = try_resolve_dit_component(comp, header)? {
            return Ok(ResolvedCheckpoint::from_dit(arch));
        }
        if let Some(model) = try_resolve_non_dit_component(comp)? {
            return Ok(model);
        }
    }
    if qwen_lm::looks_like_qwen_lm_component(header) {
        let comp = header.component("model")
            .or_else(|| header.components().iter().find(|c| !c.tensors.is_empty() && !c.name.eq_ignore_ascii_case("vision")))
            .or_else(|| header.components().first());
        let variant = comp.and_then(|c| c.config.get("general.architecture").or_else(|| c.config.get("model_type")).and_then(Value::as_str)).unwrap_or("llm");
        return Ok(ResolvedCheckpoint::non_dit("llm", variant, comp.map_or("model", |c| c.name.as_str())));
    }
    let names: Vec<String> = header
        .components()
        .iter()
        .map(|c| format!("{}:{}", c.name, c.class.name))
        .collect();
    Err(Error::UnsupportedArchitecture(format!(
        "No supported model architecture found in this checkpoint (components: {})",
        names.join(", ")
    )))
}

/// Load a `.cozytensors` header file or folder on disk and build a verified offline VMM streaming
/// + per-block `CUgraphExec` plan across any supported DiT/UNet model.
pub fn inspect_checkpoint(
    path: &Path,
    vram_budget_bytes: u64,
    geom: DenoiseGeometry,
    steps: usize,
    turbo: bool,
    target_arch: SmArch,
) -> Result<InspectPlanReport> {
    let checkpoint = Arc::new(tensorfs::store::Checkpoint::folder(path, None)?);
    let header = checkpoint.header();
    let arch = resolve_architecture(header)?;
    let registry = PluginRegistry::default_builtin();
    let plugin = registry.resolve(arch.family()).ok_or_else(|| {
        Error::UnsupportedArchitecture(format!(
            "no built-in ModelPlugin registered for family `{}`",
            arch.family()
        ))
    })?;
    let mut slots = strassen_model::WeightSlots::new();
    let comp_name = arch.component_name().to_owned();
    slots.insert_checkpoint("primary", Arc::clone(&checkpoint), Some(comp_name.clone()));
    slots.insert_checkpoint("model", Arc::clone(&checkpoint), Some(comp_name.clone()));
    slots.insert_checkpoint(comp_name.clone(), Arc::clone(&checkpoint), Some(comp_name));
    let tape = plugin
        .build_dry_run_tape(target_arch, 1, 0, &geom, &slots)
        .map_err(|e| Error::Config(format!("dry-run tape failed for `{}`: {e}", arch.family())))?;
    let activation_bytes = strassen::plan::DevicePrepPlan::prepare(
        &tape,
        &strassen::plan::OfflineUnknownResolver,
        1,
    )
    .working_activation_bytes();
    inspect_header_with_architecture(
        header,
        arch.as_ref(),
        vram_budget_bytes,
        geom,
        activation_bytes,
        steps,
        turbo,
        target_arch,
    )
}

// ============================================================================
// Generic Warm Runner, TextEncoder, Progress, & Staged Media Adapters
// ============================================================================

/// Warm plugin runner wrapping any [`ModelSession`] inside `ConstructionWarmCache`.
///
/// Tracks `active_adapters` so runtime LoRA hot-swaps happen in-place on the warm session with
/// zero base-weight reload. Field declaration order is safety-critical: `step_ctx` and
/// `native_te_cache` drop BEFORE `session` (which owns `Engine`) so scratch slabs and resident
/// in-process native TE weights release while the CUDA context is live.
pub struct WarmPluginRunner {
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    step_ctx: Option<strassen::ctx::StepCtx>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    native_te_cache: SharedNativeTeCache,
    session: Box<dyn ModelSession>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    active_adapters: Vec<WarmAdapterKey>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    active_loras: Arc<LoraSet>,
}

impl WarmPluginRunner {
    pub fn new(session: Box<dyn ModelSession>) -> Self {
        Self {
            step_ctx: None,
            native_te_cache: SharedNativeTeCache::new(),
            session,
            active_adapters: Vec::new(),
            active_loras: LoraSet::empty_arc(),
        }
    }

    pub fn session_mut(&mut self) -> &mut dyn ModelSession {
        &mut *self.session
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        self.session.engines()
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn supports_host_ram_demotion(&self) -> bool {
        self.session.supports_host_ram_demotion()
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn release_scratch(&mut self) {
        self.step_ctx = None;
        self.session.release_scratch();
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn demote(&mut self) {
        self.step_ctx = None;
        self.native_te_cache.clear();
        self.session.demote();
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn build_plugin_engine(
    device: i32,
    sidecar_path: &Path,
    vram_cap_bytes: Option<u64>,
) -> Result<Arc<Engine>> {
    #[cfg(feature = "cuda")]
    {
        Engine::cuda(
            strassen::engine::EngineConfig::new()
                .with_device(device)
                .with_sidecar_path(sidecar_path)
                .with_optional_vram_budget_bytes(vram_cap_bytes),
        )
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        let _ = (device, sidecar_path);
        Engine::metal(
            strassen::engine::EngineConfig::new()
                .with_optional_vram_budget_bytes(vram_cap_bytes),
        )
    }
}

fn parse_qwen3vl_mode(raw: &str) -> Option<Qwen3VlMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "t2va" => Some(Qwen3VlMode::T2va),
        "fl2va" => Some(Qwen3VlMode::Fl2va),
        "ref2va" => Some(Qwen3VlMode::Ref2va),
        "minimax_h3_image" => Some(Qwen3VlMode::MinimaxH3Image),
        "qwen_image_2" => Some(Qwen3VlMode::QwenImage2),
        _ => None,
    }
}

fn convert_text_encode_ref_media(media: &TextEncodeRefMedia) -> LlmRefMedia {
    match media {
        TextEncodeRefMedia::Audio => LlmRefMedia::Audio,
        TextEncodeRefMedia::Image(img) => LlmRefMedia::Image(LlmRgbImage {
            width: img.width,
            height: img.height,
            rgb: img.rgb.clone(),
            id: img.id.clone(),
        }),
        TextEncodeRefMedia::Video(vid) => LlmRefMedia::Video(LlmVideoClip {
            frames: vid
                .frames
                .iter()
                .map(|f| LlmRgbImage {
                    width: f.width,
                    height: f.height,
                    rgb: f.rgb.clone(),
                    id: f.id.clone(),
                })
                .collect(),
            has_audio: vid.has_audio,
            source_fps: vid.source_fps,
            sample_fps: vid.sample_fps,
            temporal_patch: vid.temporal_patch,
            timestamps_sec: vid.timestamps_sec.clone(),
        }),
    }
}

/// Returns `true` iff `cozy-llama`'s configured `devices` list is non-empty and every target is
/// known to be disjoint from `engine_device` (CPU/Metal or a different CUDA ordinal).
pub(crate) fn llm_devices_disjoint_from_cuda_ordinal(devices: &str, engine_device: i32) -> bool {
    let trimmed = devices.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut saw_entry = false;
    for raw in trimmed.split(',') {
        let tok = raw.trim();
        if tok.is_empty() {
            continue;
        }
        saw_entry = true;
        let lower = tok.to_ascii_lowercase();
        if lower == "cpu" || lower == "metal" || lower.starts_with("metal:") {
            continue;
        }
        let parsed_ordinal = if let Some(rest) = lower.strip_prefix("cuda:") {
            rest.trim().parse::<i32>().ok().filter(|&d| d >= 0)
        } else if lower == "cuda" {
            Some(0)
        } else {
            lower.parse::<i32>().ok().filter(|&d| d >= 0)
        };
        match parsed_ordinal {
            Some(ord) if ord == engine_device => return false,
            Some(_) => {}
            None => return false,
        }
    }
    saw_entry
}

/// Convert a generic [`TextEncodeRequest`] from any `ModelPlugin` into `cozy-runtime`'s
/// [`LlmHiddenStateQuery`] for live `cozy-llama` hidden-state extraction and pre-encode overlap.
pub fn text_encode_request_to_llm_query(req: &TextEncodeRequest) -> LlmHiddenStateQuery {
    let images: Vec<LlmRgbImage> = req
        .images
        .iter()
        .map(|img| LlmRgbImage {
            width: img.width,
            height: img.height,
            rgb: img.rgb.clone(),
            id: img.id.clone(),
        })
        .collect();
    let references: Vec<LlmRefMedia> = req
        .references
        .iter()
        .map(convert_text_encode_ref_media)
        .collect();
    LlmHiddenStateQuery {
        prompt: req.prompt.clone(),
        layers: req
            .layer_indices
            .iter()
            .filter_map(|&idx| usize::try_from(idx).ok())
            .collect(),
        gemma4_all_layers: req.all_layers_count,
        packing: req.packing.clone(),
        hf_hidden_state_index: req.hf_hidden_state_index,
        include_final_norm: req.include_final_norm,
        pre_final_norm: req.pre_final_norm,
        concat_layers: req.concat_layers,
        add_special_tokens: req.add_special_tokens,
        parse_special: req.parse_special,
        qwen3vl_mode: req.qwen3vl_mode.as_deref().and_then(parse_qwen3vl_mode),
        references,
        pad_multiple: req.pad_multiple,
        max_length: (req.max_tokens > 0).then_some(req.max_tokens),
        drop_idx: req.drop_idx,
        return_image_pad_mask: req.return_image_pad_mask,
        dtype: req.dtype.clone(),
        max_layer: req.max_layer,
        images,
        expected_hidden_dim: req.expected_hidden_dim,
    }
}

fn try_text_encode_request_to_llm_query(
    req: &TextEncodeRequest,
) -> strassen_model::Result<LlmHiddenStateQuery> {
    let mut images = Vec::with_capacity(req.images.len());
    for img in &req.images {
        let mut llm_img = LlmRgbImage::new(img.width, img.height, img.rgb.clone())
            .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
        llm_img.id = img.id.clone();
        images.push(llm_img);
    }
    let mut references = Vec::with_capacity(req.references.len());
    for r in &req.references {
        match r {
            TextEncodeRefMedia::Audio => references.push(LlmRefMedia::Audio),
            TextEncodeRefMedia::Image(img) => {
                let mut llm_img = LlmRgbImage::new(img.width, img.height, img.rgb.clone())
                    .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                llm_img.id = img.id.clone();
                references.push(LlmRefMedia::Image(llm_img));
            }
            TextEncodeRefMedia::Video(vid) => {
                let mut frames = Vec::with_capacity(vid.frames.len());
                for f in &vid.frames {
                    let mut llm_f = LlmRgbImage::new(f.width, f.height, f.rgb.clone())
                        .map_err(|e| ModelError::InvalidInput(e.to_string()))?;
                    llm_f.id = f.id.clone();
                    frames.push(llm_f);
                }
                references.push(LlmRefMedia::Video(LlmVideoClip {
                    frames,
                    has_audio: vid.has_audio,
                    source_fps: vid.source_fps,
                    sample_fps: vid.sample_fps,
                    temporal_patch: vid.temporal_patch,
                    timestamps_sec: vid.timestamps_sec.clone(),
                }));
            }
        }
    }
    let mut q = text_encode_request_to_llm_query(req);
    q.images = images;
    q.references = references;
    Ok(q)
}

/// Live [`TextEncoderService`] adapter backed by `cozy-runtime`'s persistent
/// [`SharedLlmClientCache`] / `cozy-llama` hidden-state endpoint.
pub struct LlmClientTextEncoder<'a> {
    cfg: LlmClientConfig,
    cache: Option<&'a SharedLlmClientCache>,
    precomputed_override: Option<&'a Path>,
    label: String,
}

impl<'a> LlmClientTextEncoder<'a> {
    pub fn new(
        cfg: LlmClientConfig,
        cache: Option<&'a SharedLlmClientCache>,
        precomputed_override: Option<&'a Path>,
        label: impl Into<String>,
    ) -> Self {
        Self {
            cfg,
            cache,
            precomputed_override,
            label: label.into(),
        }
    }
}

impl TextEncoderService for LlmClientTextEncoder<'_> {
    fn encode(&self, req: &TextEncodeRequest) -> strassen_model::Result<TextEncodeOutput> {
        if req.empty_prompt_zeros
            && req.prompt.is_empty()
            && self.precomputed_override.is_none()
            && self.cfg.precomputed_safetensors.is_none()
        {
            let dim = req.expected_hidden_dim.unwrap_or(1024);
            return Ok(TextEncodeOutput::from_bf16(vec![0u8; dim * 2], 1, dim));
        }
        let query = try_text_encode_request_to_llm_query(req)?;
        if req.dtype.as_deref() == Some("f32") {
            let raw = resolve_hidden_states_f32_cached(
                &self.cfg,
                self.cache,
                self.precomputed_override,
                &query,
                &self.label,
            )
            .map_err(|e| match e {
                Error::Cancelled => ModelError::Cancelled,
                other => ModelError::TextEncoder(other.to_string()),
            })?;
            return Ok(TextEncodeOutput::from_f32(
                raw.data_f32,
                raw.seq_len,
                raw.hidden_dim,
            ));
        }
        let hs = resolve_hidden_states_cached(
            &self.cfg,
            self.cache,
            self.precomputed_override,
            &query,
            &self.label,
        )
        .map_err(|e| match e {
            Error::Cancelled => ModelError::Cancelled,
            other => ModelError::TextEncoder(other.to_string()),
        })?;
        let mut out = TextEncodeOutput::from_bf16_with_mask(
            hs.hidden_states_bf16,
            hs.seq_len,
            hs.hidden_dim,
            hs.attention_mask,
        );
        out.image_pad_mask = hs.image_pad_mask;
        Ok(out)
    }

    fn encode_with_tags(
        &self,
        req: &TextEncodeRequest,
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        let query = try_text_encode_request_to_llm_query(req)?;
        let hs = resolve_hidden_states_cached(
            &self.cfg,
            self.cache,
            self.precomputed_override,
            &query,
            &self.label,
        )
        .map_err(|e| match e {
            Error::Cancelled => ModelError::Cancelled,
            other => ModelError::TextEncoder(other.to_string()),
        })?;
        let mut out = TextEncodeOutput::from_bf16_with_mask(
            hs.hidden_states_bf16,
            hs.seq_len,
            hs.hidden_dim,
            hs.attention_mask,
        );
        out.image_pad_mask = hs.image_pad_mask;
        Ok((out, hs.token_tags))
    }

    fn encode_with_tags_and_stage(
        &self,
        req: &TextEncodeRequest,
        on_stage: &mut (dyn FnMut(&str) + Send),
    ) -> strassen_model::Result<(TextEncodeOutput, Vec<u8>)> {
        let query = try_text_encode_request_to_llm_query(req)?;
        let hs = resolve_hidden_states_cached_with_stage(
            &self.cfg,
            self.cache,
            self.precomputed_override,
            &query,
            &self.label,
            on_stage,
        )
        .map_err(|e| match e {
            Error::Cancelled => ModelError::Cancelled,
            other => ModelError::TextEncoder(other.to_string()),
        })?;
        let mut out = TextEncodeOutput::from_bf16_with_mask(
            hs.hidden_states_bf16,
            hs.seq_len,
            hs.hidden_dim,
            hs.attention_mask,
        );
        out.image_pad_mask = hs.image_pad_mask;
        Ok((out, hs.token_tags))
    }

    fn is_disjoint_from_device(&self, engine_device: i32) -> bool {
        let eff = self.cfg.with_env_defaults();
        if self.precomputed_override.is_some()
            || eff.precomputed_safetensors.is_some()
            || eff.allow_synthetic_fallback
        {
            return true;
        }
        llm_devices_disjoint_from_cuda_ordinal(&eff.devices, engine_device)
    }

    fn encode_batch(
        &self,
        reqs: &[TextEncodeRequest],
    ) -> strassen_model::Result<Vec<TextEncodeOutput>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        if reqs.len() == 1 {
            return Ok(vec![self.encode(&reqs[0])?]);
        }

        let queries: Vec<LlmHiddenStateQuery> = reqs
            .iter()
            .map(try_text_encode_request_to_llm_query)
            .collect::<strassen_model::Result<Vec<_>>>()?;

        let eff = self.cfg.with_env_defaults();
        if self.precomputed_override.is_some() || eff.precomputed_safetensors.is_some() {
            let mut out = Vec::with_capacity(queries.len());
            for q in &queries {
                let hs = resolve_hidden_states_cached(
                    &self.cfg,
                    self.cache,
                    self.precomputed_override,
                    q,
                    &self.label,
                )
                .map_err(|e| match e {
                    Error::Cancelled => ModelError::Cancelled,
                    other => ModelError::TextEncoder(other.to_string()),
                })?;
                out.push(TextEncodeOutput::from_bf16_with_mask(
                    hs.hidden_states_bf16,
                    hs.seq_len,
                    hs.hidden_dim,
                    hs.attention_mask,
                ));
            }
            return Ok(out);
        }

        let needs_live_llm = eff.endpoint.is_some() || eff.auto_spawn;

        // Check stage memoization BEFORE checking out `cozy-llama` so 100% memo hits return in
        // 0 ms without waking TE or triggering VRAM relief.
        let mut results: Vec<Option<ExtractedHiddenStates>> = vec![None; queries.len()];
        let mut pendings: Vec<Option<crate::stage_memo::StageMemoPendingStore>> =
            (0..queries.len()).map(|_| None).collect();
        if needs_live_llm
            && let Some(memo) = eff.stage_memo.0.as_ref()
        {
            for (i, q) in queries.iter().enumerate() {
                if let Some(prev_idx) = reqs[..i].iter().position(|prev| prev == &reqs[i]) {
                    if let Some(ref hs) = results[prev_idx] {
                        results[i] = Some(hs.clone());
                    }
                    continue;
                }
                let (hit, pending) = memo.lookup_or_claim_bf16(&eff, q);
                if let Some(ref hs) = hit {
                    crate::stage_memo::check_memo_hidden_dim(hs, q.expected_hidden_dim)
                        .map_err(|e| ModelError::TextEncoder(e.to_string()))?;
                }
                results[i] = hit;
                pendings[i] = Some(pending);
            }
        }

        if !results.iter().all(Option::is_some) {
            let mut computed_flags = vec![false; queries.len()];
            let mut encode_missing = |client: &mut Option<CozyLlamaClient>,
                                      active_cfg: &LlmClientConfig|
             -> Result<()> {
                for i in 0..queries.len() {
                    if results[i].is_some() {
                        continue;
                    }
                    if let Some(prev_idx) = reqs[..i].iter().position(|prev| prev == &reqs[i])
                        && let Some(ref hs) = results[prev_idx]
                    {
                        results[i] = Some(hs.clone());
                        continue;
                    }
                    let hs = resolve_hidden_states_with_client(
                        active_cfg,
                        client,
                        self.precomputed_override,
                        &queries[i],
                        &self.label,
                    )?;
                    results[i] = Some(hs);
                    computed_flags[i] = true;
                }
                Ok(())
            };

            let has_visual = queries
                .iter()
                .any(crate::llm_client::query_has_visual_inputs);
            let batch_res = match (self.cache, needs_live_llm) {
                (Some(cache), true) => {
                    cache.with_checked_out_routed_visual(&eff, has_visual, encode_missing)
                }
                (Some(cache), false) => cache.with_checked_out(|c| encode_missing(c, &self.cfg)),
                (None, _) => {
                    let mut local_client = None;
                    encode_missing(&mut local_client, &self.cfg)
                }
            };
            batch_res.map_err(|e| match e {
                Error::Cancelled => ModelError::Cancelled,
                other => ModelError::TextEncoder(other.to_string()),
            })?;

            for i in 0..queries.len() {
                if computed_flags[i]
                    && let Some(ref hs) = results[i]
                    && let Some(pending) = pendings[i].take()
                {
                    pending.commit_bf16(hs);
                }
            }
        }

        let mut out = Vec::with_capacity(queries.len());
        for slot in results {
            let hs = slot.ok_or_else(|| {
                ModelError::TextEncoder("text encoder batch produced missing hidden states".into())
            })?;
            out.push(TextEncodeOutput::from_bf16_with_mask(
                hs.hidden_states_bf16,
                hs.seq_len,
                hs.hidden_dim,
                hs.attention_mask,
            ));
        }
        Ok(out)
    }
}

/// Live IPC [`RunProgressSink`] translating `ModelPlugin` step/stage events into 1-based
/// `cozy-runtime` progress frames while keeping `wants_previews() == false` unless explicitly
/// enabled (preserving `hello.previews == 0`).
pub struct IpcRunProgressSink<'a> {
    request_id: String,
    writer: &'a mut (dyn Write + Send),
    cancel: Arc<AtomicBool>,
    stage: String,
    global_step: u64,
    last_at: Instant,
    io_error: Option<std::io::Error>,
    previews_enabled: bool,
}

impl<'a> IpcRunProgressSink<'a> {
    pub fn new(
        request_id: impl Into<String>,
        writer: &'a mut (dyn Write + Send),
        cancel: Arc<AtomicBool>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            writer,
            cancel,
            stage: "denoising".to_owned(),
            global_step: 0,
            last_at: Instant::now(),
            io_error: None,
            previews_enabled: false,
        }
    }

    pub fn take_io_error(&mut self) -> Option<std::io::Error> {
        self.io_error.take()
    }
}

impl RunProgressSink for IpcRunProgressSink<'_> {
    fn on_stage(&mut self, stage: &str) {
        self.stage = stage.to_owned();
        self.last_at = Instant::now();
        if self.cancel.load(Ordering::Acquire) || self.io_error.is_some() {
            return;
        }
        if let Err(err) = send_stage_frame(&mut self.writer, &self.request_id, stage) {
            self.cancel.store(true, Ordering::Release);
            self.io_error = Some(err);
        }
    }

    fn on_stage_with_phase(&mut self, stage: &str, phase: Option<&str>) {
        self.stage = stage.to_owned();
        self.last_at = Instant::now();
        if self.cancel.load(Ordering::Acquire) || self.io_error.is_some() {
            return;
        }
        let res = match phase {
            Some("peak_decode") => send_stage_frame_with_phase(
                &mut self.writer,
                &self.request_id,
                stage,
                executor_api::StagePhase::PeakDecode,
            ),
            _ => send_stage_frame(&mut self.writer, &self.request_id, stage),
        };
        if let Err(err) = res {
            self.cancel.store(true, Ordering::Release);
            self.io_error = Some(err);
        }
    }

    fn on_progress(&mut self, step: usize, total: usize, _sigma: Option<f64>) {
        if self.cancel.load(Ordering::Acquire) || self.io_error.is_some() {
            return;
        }
        let elapsed_ms = self.last_at.elapsed().as_secs_f64() * 1000.0;
        self.last_at = Instant::now();
        self.global_step = self.global_step.saturating_add(1);
        let one_based_done = (step as u64).max(1);
        let one_based_total = (total as u64).max(one_based_done);
        if let Err(err) = send_progress_frame(
            &mut self.writer,
            &self.request_id,
            &self.stage,
            one_based_done,
            one_based_total,
            elapsed_ms,
            self.global_step,
        ) {
            self.cancel.store(true, Ordering::Release);
            self.io_error = Some(err);
        }
    }

    fn on_text_delta(&mut self, output: &str, index: u32, delta: &str) {
        if delta.is_empty() || self.cancel.load(Ordering::Acquire) || self.io_error.is_some() {
            return;
        }
        if let Err(err) = send_text_delta(&mut self.writer, &self.request_id, output, index, delta)
        {
            self.cancel.store(true, Ordering::Release);
            self.io_error = Some(err);
        }
    }

    fn wants_previews(&self) -> bool {
        self.previews_enabled
    }
}

/// Host [`VramReliever`] adapter forwarding model-plugin pre-decode / OOM VRAM relief through
/// `cozy-runtime::media_io` (and `vram_authority`), releasing resident in-process native TE
/// weights first whenever tight VRAM headroom requires reclamation before VAE decode.
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
struct HostVramReliever<'a> {
    llm_cache: Option<&'a SharedLlmClientCache>,
    native_te_cache: Option<&'a SharedNativeTeCache>,
}

impl VramReliever for HostVramReliever<'_> {
    fn release_ephemera(&self, engine: &Engine) {
        crate::media_io::release_engine_ephemera_only(engine);
    }

    fn relieve_for_decode(&self, engine: &Engine, min_free_bytes: u64, force_aggressive: bool) {
        if let Some(te_cache) = self.native_te_cache {
            let vram_tight = force_aggressive
                || (min_free_bytes > 0
                    && engine
                        .mem_info()
                        .is_some_and(|(used, total)| total.saturating_sub(used) < min_free_bytes));
            if vram_tight && te_cache.clear() {
                tracing::info!(
                    min_free_bytes,
                    force_aggressive,
                    "HostVramReliever evicted cached native TE weights ahead of VAE decode"
                );
            }
        }
        crate::media_io::reclaim_vram_for_vae_decode(
            engine,
            min_free_bytes,
            self.llm_cache,
            force_aggressive,
        );
    }
}

/// Host [`strassen_model::LoraLoader`] adapter allowing plugins with stage-conditional adapter
/// slots to load any bound TensorFS LoRA checkpoint on demand.
#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
struct HostLoraLoader;

impl strassen_model::LoraLoader for HostLoraLoader {
    fn load_checkpoint_lora(
        &self,
        label: &str,
        slot_name: &str,
        checkpoint: &Arc<tensorfs::store::Checkpoint>,
        strength: f32,
    ) -> strassen_model::Result<Arc<LoraSet>> {
        crate::lora_slots::load_model_lora_set(
            label,
            &[(slot_name.to_owned(), Arc::clone(checkpoint), strength)],
        )
        .map_err(ModelError::Strassen)
    }
}

fn infer_media_kind(media_type: &str, path: &Path) -> MediaKind {
    let mt = media_type.trim().to_ascii_lowercase();
    if mt.starts_with("video/") {
        return MediaKind::Video;
    }
    if mt.starts_with("audio/") {
        return MediaKind::Audio;
    }
    if mt.starts_with("image/") {
        return MediaKind::Image;
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("mp4" | "mov" | "webm" | "mkv" | "avi") => MediaKind::Video,
        Some("wav" | "mp3" | "flac" | "ogg" | "aac" | "m4a") => MediaKind::Audio,
        _ => MediaKind::Image,
    }
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Convert Engine's `Invoke.inputs` staged allowlist into a [`cozy_plugin_spec::StagedInputs`]
/// allowlist for `ModelPlugin` staged-media resolution.
///
/// Mirrors [`executor_api::StagedInputs::from_invoke`]: indexes by exact field key, full
/// `sha256:<64-hex>` digest, and bare 64-char hex digest, never exposing raw host paths as keys.
pub fn staged_inputs_from_invoke(
    inputs: &BTreeMap<String, executor_api::InputFile>,
) -> PluginStagedInputs {
    let mut staged = PluginStagedInputs::new();
    for (field, file) in inputs {
        let kind = infer_media_kind(&file.media_type, &file.local);
        let digest = file.digest.trim();
        let bare_hex = parse_sha256_digest(digest)
            .map(str::to_owned)
            .or_else(|| is_sha256_hex(digest).then(|| digest.to_owned()));
        let make_entry = |id: &str| {
            let mut resolved = ResolvedStagedMedia::from_path(id, kind, file.local.clone());
            resolved.media_type = if file.media_type.trim().is_empty() {
                "application/octet-stream".to_owned()
            } else {
                file.media_type.clone()
            };
            resolved.byte_len = file.length;
            resolved.sha256 = bare_hex.clone();
            resolved
        };

        let field_trimmed = field.trim();
        if !field_trimmed.is_empty() && !field_trimmed.contains('\0') {
            staged.insert(make_entry(field_trimmed));
        }
        if !digest.is_empty() && !digest.contains('\0') {
            staged.insert(make_entry(digest));
            if let Some(ref hex) = bare_hex {
                staged.insert(make_entry(hex));
                staged.insert(make_entry(&format!("sha256:{hex}")));
            }
        }
    }
    staged
}

/// Prepared invocation state stored between `PrepareRequest` and `Invoke` for a migrated
/// [`ModelPlugin`].
pub struct PreparedPluginCall {
    pub plugin_id: &'static str,
    pub entrypoint: String,
    pub invocation: PreparedInvocation,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    pub pre_encode_query: Option<LlmHiddenStateQuery>,
    pub adjustments: Vec<Value>,
    pub features: BTreeMap<String, Value>,
    pub geometry: Option<DenoiseGeometry>,
}

fn model_error_to_strassen(err: ModelError) -> Error {
    match err {
        ModelError::Cancelled => Error::Cancelled,
        ModelError::Strassen(inner) => inner,
        ModelError::Weights(msg) => Error::Weights(msg),
        ModelError::TextEncoder(msg) => Error::TextEncoder(msg),
        ModelError::Media(err) => Error::Media(err.to_string()),
        ModelError::Schema(err) => Error::Config(err.to_string()),
        ModelError::OracleMismatch(msg)
        | ModelError::InvalidInput(msg)
        | ModelError::Execution(msg) => Error::Config(msg),
    }
}

fn map_plugin_image_format(fmt: PluginImageFormat) -> RuntimeImageFormat {
    match fmt {
        PluginImageFormat::Png => RuntimeImageFormat::Png,
        PluginImageFormat::Webp | PluginImageFormat::Jpeg => RuntimeImageFormat::Webp,
    }
}

/// Thin runtime plugin host serving 100% of Strassen v1 [`ModelPlugin`]s (`cr-402` S6,
/// `cr-406`, `cr-410` Wave 5, `cr-419`).
#[derive(Debug, Default)]
pub struct PluginHost {
    registry: PluginRegistry,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    unsupported_follower_plugins: Mutex<BTreeSet<&'static str>>,
}

impl PluginHost {
    pub fn new(registry: PluginRegistry) -> Self {
        Self {
            registry,
            unsupported_follower_plugins: Mutex::new(BTreeSet::new()),
        }
    }

    pub fn default_builtin() -> Self {
        Self::new(PluginRegistry::default_builtin())
    }

    #[inline]
    pub fn registry(&self) -> &PluginRegistry {
        &self.registry
    }

    #[inline]
    pub fn registry_mut(&mut self) -> &mut PluginRegistry {
        &mut self.registry
    }

    /// Resolve a registered [`ModelPlugin`] by canonical ID, family slug, short name, or alias.
    pub fn resolve(&self, id_or_family: &str) -> Option<Arc<dyn ErasedModelPlugin>> {
        self.registry.resolve(id_or_family).cloned()
    }

    /// Parse, validate, and prepare a wire request during `PrepareRequest` for a migrated
    /// [`ModelPlugin`].
    ///
    /// Consumes host-level execution controls (`profile`, `attention_backend`, `attention_kernel`)
    /// cleanly, emits `"ignored"` adjustments for unconsumed `HOST_ENVELOPE_FIELDS` (`lora_mode`,
    /// `edit_frame`, `face_identity`), and forwards the sanitized model payload into
    /// [`ErasedModelPlugin::prepare_wire`] so unknown and retired fields are refused loudly.
    pub fn prepare_request(
        &self,
        id_or_family: &str,
        entrypoint: &str,
        payload: &Value,
        meta: &HostPrepareMeta<'_>,
    ) -> std::result::Result<PreparedPluginCall, String> {
        let plugin = self
            .registry
            .resolve(id_or_family)
            .ok_or_else(|| format!("no ModelPlugin registered for `{id_or_family}`"))?;
        let spec = plugin.plugin_spec();

        let normalized = if payload.is_null() {
            serde_json::json!({})
        } else {
            payload.clone()
        };
        let obj = normalized
            .as_object()
            .ok_or_else(|| format!("request payload for `{}` must be a JSON object", spec.id))?;

        let effective_entrypoint = plugin
            .resolve_entrypoint_alias(meta.application, entrypoint, &normalized)
            .unwrap_or(entrypoint);

        // Strip unconsumed host envelope fields with explicit adjustment warnings while retaining
        // `profile`/`attention_backend`/`attention_kernel` as host-consumed, plus any host-envelope
        // field explicitly declared by this plugin entrypoint or companion spec (e.g. `edit_frame`
        // for `flux-2`, `ideogram-4-6`, `fibo-2`, `qwen-image-2`), then drop the three host-only
        // execution controls before handing the strict model payload to the plugin's
        // `#[derive(ModelInputs)]` parser.
        let mut consumed_host_fields: Vec<&str> =
            vec!["profile", "attention_backend", "attention_kernel"];
        let ep_lookup = if effective_entrypoint.is_empty() {
            spec.entrypoints
                .first()
                .map(|e| e.name)
                .unwrap_or(effective_entrypoint)
        } else {
            effective_entrypoint
        };
        if let Some(ep_fields) = plugin
            .wire_fields_for_entrypoint(ep_lookup)
            .or_else(|| spec.entrypoint(ep_lookup).map(|ep| ep.fields))
            .or_else(|| {
                plugin
                    .plugin_companion_specs()
                    .iter()
                    .find_map(|cs| cs.entrypoint(ep_lookup).map(|ep| ep.fields))
            })
        {
            for &env_field in &["edit_frame", "lora_mode", "face_identity"] {
                if ep_fields
                    .iter()
                    .any(|f| f.name == env_field || f.aliases.contains(&env_field))
                {
                    consumed_host_fields.push(env_field);
                }
            }
        }
        let (mut sanitized, mut adjustments) = strip_unconsumed_host_fields_with_adjustments(
            &normalized,
            &consumed_host_fields,
            id_or_family,
            effective_entrypoint,
        );
        if let Some(map) = sanitized.as_object_mut() {
            map.remove("profile");
            map.remove("attention_backend");
            map.remove("attention_kernel");
        }

        let plugin_meta = PluginPrepareMeta {
            application: meta.application.to_owned(),
            variant_name: meta.variant_name.to_owned(),
            block_count: meta.block_count,
            residency_mode: meta.residency_mode.clone(),
            single_image_output: matches!(meta.output_schema, Some(OutputSchema::Single(_))),
            encode_only: meta.encode_only,
        };
        let mut invocation = plugin
            .prepare_wire(effective_entrypoint, sanitized, &plugin_meta)
            .map_err(|e| e.to_string())?;
        let default_profile = plugin.default_profile_for_prepared(&invocation);
        let (profile, attention_backend) =
            crate::parse_inference_profile_and_attention_with_default(obj, default_profile)?;
        let pre_encode_query = invocation
            .text_pre_encode
            .as_ref()
            .map(text_encode_request_to_llm_query);
        let mut features = invocation.features.clone();
        features.insert("profile".into(), Value::from(profile.as_str()));
        if let Some(backend) = attention_backend {
            features.insert("attention_backend".into(), Value::from(backend.as_str()));
        }
        let geometry = invocation.geometry;
        adjustments.append(&mut invocation.adjustments);

        Ok(PreparedPluginCall {
            plugin_id: spec.id,
            entrypoint: effective_entrypoint.to_owned(),
            invocation,
            profile,
            attention_backend,
            pre_encode_query,
            adjustments,
            features,
            geometry,
        })
    }

    /// Resolve staged file references for a previously prepared plugin call against Engine's
    /// `Invoke.inputs`.
    pub fn resolve_prepared_inputs(
        &self,
        id_or_family: &str,
        call: &mut PreparedPluginCall,
        invoke_inputs: &BTreeMap<String, executor_api::InputFile>,
    ) -> std::result::Result<(), ResolvePreparedError> {
        let Some(plugin) = self.registry.resolve(id_or_family) else {
            return Err(ResolvePreparedError::TypeMismatch(format!(
                "no ModelPlugin registered for `{id_or_family}`"
            )));
        };
        let staged = staged_inputs_from_invoke(invoke_inputs);
        if let Err(err) = plugin.resolve_staged_prepared(&mut call.invocation, &staged) {
            return match err {
                ModelError::Schema(SchemaError::UnresolvedStagedMedia { field, id, .. }) => {
                    Err(ResolvePreparedError::NotStaged(StagedInputError::new(
                        field, id,
                    )))
                }
                other => Err(ResolvePreparedError::TypeMismatch(other.to_string())),
            };
        }
        call.geometry = call.invocation.geometry;
        Ok(())
    }

    /// Execute a prepared migrated [`ModelPlugin`] end-to-end on the live runtime host:
    /// warm session cache, shared `Flux2Vae` pooling, hot-swapped LoRAs, `cozy-llama`
    /// `TextEncoderService`, 1-based IPC progress, cooperative cancel, `StepYieldGate`
    /// preemption, and spool output conversion.
    pub(crate) fn execute_prepared(
        &self,
        id_or_family: &str,
        bind: &AppBinding<'_>,
        warm_cache: &ConstructionWarmCache,
        call: PreparedPluginCall,
        load_ctx: &LoadCtx<'_>,
        run_ctx: &mut HostRunCtx<'_>,
    ) -> Result<AppOutputs> {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            let plugin = self
                .registry
                .resolve(id_or_family)
                .ok_or_else(|| Error::Config(format!("no ModelPlugin registered for `{id_or_family}`")))?;
            let spec = plugin.plugin_spec();

            let mut call = call;
            match plugin
                .delegate_prepared(call.invocation)
                .map_err(model_error_to_strassen)?
            {
                strassen_model::PreparedDelegation::Local(inv) => {
                    call.invocation = inv;
                }
                strassen_model::PreparedDelegation::Delegate {
                    target_plugin,
                    target_plugin_id,
                    entrypoint,
                    invocation,
                } => {
                    if target_plugin_id == spec.id {
                        return Err(Error::Config(format!(
                            "plugin `{}` attempted to delegate execution to itself",
                            spec.id
                        )));
                    }
                    call.plugin_id = target_plugin_id;
                    call.entrypoint = entrypoint;
                    call.invocation = invocation;
                    return self.execute_prepared(
                        target_plugin,
                        bind,
                        warm_cache,
                        call,
                        load_ctx,
                        run_ctx,
                    );
                }
            }

            let turbo = call.invocation.turbo
                || call
                    .features
                    .get("turbo")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            let (active_dit, active_vae) = bind.select_dit_and_vae(turbo);
            let vae_source = active_vae.or_else(|| {
                (active_dit.header().component("vae").is_some()
                    || active_dit.header().component("video_vae").is_some()
                    || active_dit.header().component("vae_decoder").is_some())
                .then(|| Arc::clone(&active_dit))
            });

            let clip_ckpt = bind
                .active_slots()
                .find(|(_, ck)| {
                    ck.header().component("text_encoder_2").is_some()
                        || ck.header().component("clip").is_some()
                })
                .map(|(_, ck)| Arc::clone(ck));
            let tok2_ckpt = bind
                .active_slots()
                .find(|(_, ck)| ck.header().component("tokenizer_2").is_some())
                .map(|(_, ck)| Arc::clone(ck));

            let lookup_standard_companion = |name: &str| -> Option<Arc<tensorfs::store::Checkpoint>> {
                match name {
                    "connectors" => bind.connectors_checkpoint.clone(),
                    "latent_upsampler" => bind.latent_upsampler_checkpoint.clone(),
                    "audio_vae" => bind.audio_vae_checkpoint.clone(),
                    "vocoder" => bind.vocoder_checkpoint.clone(),
                    "text_connector" => bind.text_connector_checkpoint.clone(),
                    "flash_vsr" => bind.flash_vsr_checkpoint.clone(),
                    "text_encoder_2" => clip_ckpt.clone(),
                    "tokenizer_2" => tok2_ckpt.clone(),
                    _ => None,
                }
            };
            let plugin_companions: Vec<(&str, &str, Arc<tensorfs::store::Checkpoint>, bool)> =
                plugin
                    .companion_slots()
                    .iter()
                    .filter_map(|comp_spec| {
                        if comp_spec
                            .unbound_leaves
                            .iter()
                            .any(|leaf| bind.is_slot_leaf_unbound(leaf))
                        {
                            return None;
                        }
                        let ck = comp_spec
                            .fallback_slots
                            .iter()
                            .find_map(|s| lookup_standard_companion(s))
                            .or_else(|| {
                                bind.active_slots()
                                    .find(|(_, ck)| {
                                        ck.header().component(comp_spec.component_name).is_some()
                                    })
                                    .map(|(_, ck)| Arc::clone(ck))
                            })?;
                        Some((
                            comp_spec.slot_name,
                            comp_spec.component_name,
                            ck,
                            comp_spec.include_in_warm_key,
                        ))
                    })
                    .collect();

            let populate_companions = |weights: &mut strassen_model::WeightSlots| {
                if let Some(ref ck) = bind.connectors_checkpoint {
                    weights.insert_checkpoint("connectors", Arc::clone(ck), Some("connectors".to_owned()));
                }
                if let Some(ref ck) = bind.latent_upsampler_checkpoint {
                    weights.insert_checkpoint(
                        "latent_upsampler",
                        Arc::clone(ck),
                        Some("latent_upsampler".to_owned()),
                    );
                }
                for (slot_name, comp_name, ck, _) in &plugin_companions {
                    weights.insert_checkpoint(
                        *slot_name,
                        Arc::clone(ck),
                        Some((*comp_name).to_owned()),
                    );
                }
                if let Some(ref ck) = bind.audio_vae_checkpoint {
                    weights.insert_checkpoint("audio_vae", Arc::clone(ck), Some("audio_vae".to_owned()));
                }
                if let Some(ref ck) = bind.vocoder_checkpoint {
                    weights.insert_checkpoint("vocoder", Arc::clone(ck), Some("vocoder".to_owned()));
                }
                if let Some(ref ck) = bind.text_connector_checkpoint {
                    weights.insert_checkpoint(
                        "text_connector",
                        Arc::clone(ck),
                        Some("text_connector".to_owned()),
                    );
                }
                if let Some(ref ck) = bind.flash_vsr_checkpoint {
                    weights.insert_checkpoint("flash_vsr", Arc::clone(ck), Some("flash_vsr".to_owned()));
                }
                if let Some(ref ck) = clip_ckpt {
                    weights.insert_checkpoint(
                        "text_encoder_2",
                        Arc::clone(ck),
                        Some("text_encoder_2".to_owned()),
                    );
                }
                if let Some(ref ck) = tok2_ckpt {
                    weights.insert_checkpoint(
                        "tokenizer_2",
                        Arc::clone(ck),
                        Some("tokenizer_2".to_owned()),
                    );
                }
            };

            // Open per-invoke `Invoke.sources` upfront so `validate_before_load`, `warm_session_key`,
            // `load_session_for`, and `run_prepared` all see the complete bound checkpoint set.
            let invoke_sources = bind.open_invoke_source_checkpoints()?;
            let session_key_tags = call.invocation.session_key_tags.clone();

            let populate_weight_slots = |weights: &mut strassen_model::WeightSlots| {
                weights.insert_checkpoint(
                    "transformer",
                    Arc::clone(&active_dit),
                    Some("transformer".to_owned()),
                );
                weights.insert_checkpoint("model", Arc::clone(&active_dit), None);
                weights.insert_checkpoint(
                    "primary",
                    Arc::clone(&bind.primary_checkpoint),
                    None,
                );
                if let Some(ref vae_ckpt) = vae_source {
                    let vae_comp = if vae_ckpt.header().component("vae").is_some() {
                        "vae"
                    } else if vae_ckpt.header().component("video_vae").is_some() {
                        "video_vae"
                    } else {
                        "vae_decoder"
                    };
                    weights.insert_checkpoint(
                        "vae",
                        Arc::clone(vae_ckpt),
                        Some(vae_comp.to_owned()),
                    );
                }
                if let Some(ref flash_ck) = bind.flash_vsr_checkpoint {
                    weights.insert_checkpoint(
                        "flash",
                        Arc::clone(flash_ck),
                        Some("flash".to_owned()),
                    );
                }
                if let Some(ref ck) = bind.pdd8_checkpoint {
                    weights.insert_checkpoint("pdd8", Arc::clone(ck), None);
                    weights.insert_checkpoint("turbo_lora", Arc::clone(ck), None);
                }
                if let Some(ref ck) = bind.regenerate_lora_checkpoint {
                    weights.insert_checkpoint("regenerate_lora", Arc::clone(ck), None);
                }
                populate_companions(weights);
                for (slot_name, ck) in bind.active_slots() {
                    if !matches!(slot_name, "transformer" | "model" | "primary" | "vae" | "flash")
                        && weights.checkpoint(slot_name).is_none()
                    {
                        weights.insert_checkpoint(slot_name, Arc::clone(ck), None);
                    }
                    // Also index non-primary, non-LoRA companion checkpoints by their unique
                    // component names (e.g. `"text_conditioner"`, `"decoder"`) when unoccupied.
                    if !Arc::ptr_eq(ck, &active_dit)
                        && !crate::lora_slots::checkpoint_is_lora_only(ck)
                    {
                        for comp in ck.header().components() {
                            if !matches!(
                                comp.name.as_str(),
                                "transformer" | "model" | "primary" | "vae" | "flash"
                            ) && weights.checkpoint(&comp.name).is_none()
                            {
                                weights.insert_checkpoint(
                                    comp.name.clone(),
                                    Arc::clone(ck),
                                    Some(comp.name.clone()),
                                );
                            }
                        }
                    }
                }
                for (slot_name, ck) in &invoke_sources {
                    weights.insert_checkpoint(
                        format!("invoke_source.{slot_name}"),
                        Arc::clone(ck),
                        None,
                    );
                    if !matches!(slot_name.as_str(), "transformer" | "model" | "primary" | "vae" | "flash")
                        && weights.checkpoint(slot_name).is_none()
                    {
                        weights.insert_checkpoint(slot_name.clone(), Arc::clone(ck), None);
                    }
                }
                if let Some(ref tok) = bind.tokenizer {
                    weights.insert_resource("tokenizer", Arc::clone(tok));
                }
                if let Some(ref tok2) = bind.tokenizer_2 {
                    weights.insert_resource("tokenizer_2", Arc::clone(tok2));
                }
                weights.insert_resource(
                    strassen_model::QUANT_POLICY_RESOURCE_KEY,
                    Arc::new(load_ctx.quant_policy.clone()),
                );
                weights.insert_resource(
                    strassen_model::VRAM_BUDGET_BYTES_RESOURCE_KEY,
                    Arc::new(load_ctx.vram_budget_bytes),
                );
                weights.insert_resource(
                    strassen_model::VARIANT_NAME_RESOURCE_KEY,
                    Arc::new(bind.variant_name.to_owned()),
                );
                weights.insert_resource(
                    strassen_model::INVOKE_UNBOUND_RESOURCE_KEY,
                    Arc::new(bind.invoke_unbound.clone()),
                );
                if let Some(cap) = load_ctx.vram_cap_bytes {
                    weights.insert_resource(
                        strassen_model::VRAM_CAP_BYTES_RESOURCE_KEY,
                        Arc::new(cap),
                    );
                }
                for (tag_k, tag_v) in &session_key_tags {
                    weights.insert_resource(
                        format!("session_tag:{tag_k}"),
                        Arc::new(tag_v.clone()),
                    );
                }
            };

            let mut load_weights = strassen_model::WeightSlots::new();
            populate_weight_slots(&mut load_weights);

            // Run fast pre-load validation BEFORE warm-cache lookup or GPU weight allocation!
            plugin
                .validate_before_load(&call.invocation, &load_weights)
                .map_err(model_error_to_strassen)?;

            let warm_spec = plugin.warm_session_key(&call.invocation, &load_weights, call.profile);
            let warm_key = if let Some(ref spec_key) = warm_spec {
                let primary_sha = spec_key
                    .primary_sha
                    .as_deref()
                    .unwrap_or(&active_dit.id().sha256);
                let vae_tag = spec_key.vae_tag.as_deref().unwrap_or("");
                let mut key = WarmRunnerKey::new(
                    bind.family,
                    load_ctx.device,
                    primary_sha,
                    vae_tag,
                    load_ctx.quant_policy.clone(),
                );
                for (fk, fv) in &spec_key.extra_flags {
                    key = key.with_flag(fk.as_str(), fv.as_str());
                }
                for (tag_k, tag_v) in &session_key_tags {
                    key = key.with_flag(tag_k, tag_v);
                }
                key
            } else {
                let vae_warm_tag = match vae_source.as_ref() {
                    Some(src) => {
                        let is_flux2_vae = src
                            .component("vae")
                            .ok()
                            .and_then(|comp| {
                                strassen_components::vae::VaeConfig::from_component(comp).ok()
                            })
                            .is_some_and(|cfg| {
                                cfg.variant == strassen_components::vae::VaeVariant::Flux2
                            });
                        if is_flux2_vae {
                            SharedVaeKey::from_flux2_vae_checkpoint(load_ctx.device, src)
                                .warm_key_tag()
                        } else {
                            src.id().sha256.clone()
                        }
                    }
                    None => String::new(),
                };
                let mut key = WarmRunnerKey::new(
                    bind.family,
                    load_ctx.device,
                    &active_dit.id().sha256,
                    &vae_warm_tag,
                    load_ctx.quant_policy.clone(),
                )
                .with_flag("variant", bind.variant_name);
                let mut explicit_companion_shas: std::collections::BTreeSet<String> =
                    std::collections::BTreeSet::new();
                if let Some(ref ck) = bind.connectors_checkpoint {
                    key = key.with_companion("connectors", &ck.id().sha256);
                    explicit_companion_shas.insert(ck.id().sha256.clone());
                }
                if let Some(ref ck) = bind.latent_upsampler_checkpoint {
                    key = key.with_companion("latent_upsampler", &ck.id().sha256);
                    explicit_companion_shas.insert(ck.id().sha256.clone());
                }
                for (slot_name, _, ck, include_in_warm_key) in &plugin_companions {
                    if *include_in_warm_key {
                        key = key.with_companion(*slot_name, &ck.id().sha256);
                        explicit_companion_shas.insert(ck.id().sha256.clone());
                    }
                }
                if let Some(ref ck) = bind.audio_vae_checkpoint {
                    key = key.with_companion("audio_vae", &ck.id().sha256);
                    explicit_companion_shas.insert(ck.id().sha256.clone());
                }
                if let Some(ref ck) = bind.vocoder_checkpoint {
                    key = key.with_companion("vocoder", &ck.id().sha256);
                    explicit_companion_shas.insert(ck.id().sha256.clone());
                }
                if let Some(ref ck) = bind.flash_vsr_checkpoint {
                    key = key.with_companion("flash", &ck.id().sha256);
                    explicit_companion_shas.insert(ck.id().sha256.clone());
                }
                if let Some(ref ck) = clip_ckpt {
                    key = key.with_companion("clip", &ck.id().sha256);
                    explicit_companion_shas.insert(ck.id().sha256.clone());
                }
                if let Some(ref ck) = tok2_ckpt {
                    key = key.with_companion("tokenizer_2", &ck.id().sha256);
                    explicit_companion_shas.insert(ck.id().sha256.clone());
                }
                // Key any additional non-LoRA companion weight checkpoints (e.g. `text_conditioner`,
                // `decoder`, `text_encoder`, `face_detector`/`face_embedder`/`face_swapper`)
                // deterministically so swapping a companion invalidates the warm cache while LoRA
                // swaps continue hitting the resident base runner (0 base weight reload).
                let mut companion_keys: Vec<(String, String)> = Vec::new();
                for (slot_name, ck) in bind.active_slots() {
                    let leaf = slot_name.rsplit('.').next().unwrap_or(slot_name);
                    let force_base_companion = matches!(
                        leaf,
                        "text_encoder"
                            | "text_encoder_2"
                            | "flash"
                            | "face_detector"
                            | "detector"
                            | "detection"
                            | "face_embedder"
                            | "embedder"
                            | "recognition"
                            | "face_swapper"
                            | "swapper"
                    ) || ck.header().component("text_encoder").is_some()
                        || ck.header().component("text_encoder_2").is_some();
                    if Arc::ptr_eq(ck, &active_dit)
                        || ck.id().sha256 == active_dit.id().sha256
                        || vae_source
                            .as_ref()
                            .is_some_and(|v| ck.id().sha256 == v.id().sha256)
                        || explicit_companion_shas.contains(&ck.id().sha256)
                        || matches!(leaf, "full" | "model")
                        || (!force_base_companion
                            && crate::server::is_optional_companion_slot(slot_name))
                        || crate::lora_slots::checkpoint_is_lora_only(ck)
                    {
                        continue;
                    }
                    companion_keys.push((slot_name.to_owned(), ck.id().sha256.clone()));
                }
                companion_keys.sort();
                companion_keys.dedup();
                for (comp_slot, comp_sha) in companion_keys {
                    key = key.with_companion(comp_slot, comp_sha);
                }
                for (tag_k, tag_v) in &session_key_tags {
                    key = key.with_flag(tag_k, tag_v);
                }
                key
            };

            let active_pg = run_ctx.process_group().cloned();
            let is_follower = active_pg
                .as_ref()
                .is_some_and(|pg| pg.is_distributed() && pg.rank() > 0);
            let try_follower_session = is_follower
                && !self
                    .unsupported_follower_plugins
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains(spec.id);

            let load_standard_lease = |key: WarmRunnerKey| {
                warm_cache.acquire_typed_lease(
                    key,
                    |r| Ok(*r.0),
                    |runner| WarmRunner(Box::new(runner)),
                    |ev_dev| {
                        let _ = crate::gpu_residency::reclaim_after_eviction(ev_dev);
                    },
                    || -> Result<WarmPluginRunner> {
                        let engine = build_plugin_engine(
                            load_ctx.device,
                            load_ctx.sidecar_path,
                            load_ctx.vram_cap_bytes,
                        )?;
                        let session = plugin
                            .load_session_for(engine, &load_weights, warm_spec.as_ref())
                            .map_err(model_error_to_strassen)?;
                        Ok(WarmPluginRunner::new(session))
                    },
                )
            };

            let mut lease = if try_follower_session {
                let follower_key = warm_key.clone().with_flag("role", "follower");
                match warm_cache.acquire_typed_lease(
                    follower_key,
                    |r| Ok(*r.0),
                    |runner| WarmRunner(Box::new(runner)),
                    |ev_dev| {
                        let _ = crate::gpu_residency::reclaim_after_eviction(ev_dev);
                    },
                    || -> Result<WarmPluginRunner> {
                        let engine = build_plugin_engine(
                            load_ctx.device,
                            load_ctx.sidecar_path,
                            load_ctx.vram_cap_bytes,
                        )?;
                        let session = plugin
                            .load_follower_session(engine, &load_weights)
                            .map_err(model_error_to_strassen)?;
                        Ok(WarmPluginRunner::new(session))
                    },
                ) {
                    Ok(lease) => lease,
                    Err(Error::Unsupported(_)) => {
                        self.unsupported_follower_plugins
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(spec.id);
                        load_standard_lease(warm_key)?
                    }
                    Err(err) => return Err(err),
                }
            } else {
                load_standard_lease(warm_key)?
            };

            // Build per-invoke WeightSlots, attaching companion checkpoints and pooled Flux2Vae
            // when the VAE component is AutoencoderKLFlux2 (0s cross-model VAE reuse).
            let mut run_weights = load_weights;
            if let Some(ref vae_ckpt) = vae_source {
                let is_flux2_vae = vae_ckpt
                    .component("vae")
                    .ok()
                    .and_then(|comp| strassen_components::vae::VaeConfig::from_component(comp).ok())
                    .is_some_and(|cfg| cfg.variant == strassen_components::vae::VaeVariant::Flux2);
                if is_flux2_vae
                    && let Some(shared_flux2_vae) = run_ctx.shared_flux2_vae()
                {
                    let policies = run_ctx.policies();
                    let vae_key = SharedVaeKey::from_flux2_vae_checkpoint(policies.device, vae_ckpt);
                    let (shared_entry, hit) = shared_flux2_vae.get_or_try_insert_with(
                        vae_key.clone(),
                        || -> Result<SharedFlux2VaeEntry> {
                            let vae_engine =
                                build_plugin_engine(policies.device, &policies.sidecar_path, None)?;
                            let vae = strassen_components::vae::autoencoder_kl::Flux2Vae::from_checkpoint(
                                Arc::clone(&vae_engine),
                                Arc::clone(vae_ckpt),
                            )?;
                            Ok(SharedFlux2VaeEntry {
                                vae: Arc::new(vae),
                                engine: vae_engine,
                            })
                        },
                    )?;
                    if hit {
                        tracing::info!(
                            plugin = spec.id,
                            vae_weights_fp = %vae_key.weights_fingerprint,
                            vae_config_fp = %vae_key.config_fingerprint,
                            "ModelPlugin reused shared Flux2Vae by weight+config fingerprint (0s reload)"
                        );
                    }
                    run_weights.insert_resource(
                        strassen_components::vae::SHARED_FLUX2_VAE_RESOURCE_KEY,
                        Arc::new(strassen_components::vae::SharedFlux2VaeHandle {
                            vae: shared_entry.vae,
                            engine: shared_entry.engine,
                        }),
                    );
                }
            }

            // Hot-swap model LoRAs across any component (`transformer`, `unet`, `model`,
            // `text_conditioner`, `text_encoder`, `text_encoder_2`) on the warm session without
            // reloading base weights. Combines `Load.models` + per-invoke `Invoke.sources` gated
            // by `call.invocation.lora_activations`.
            let bound_adapter_slots: Vec<strassen_model::AdapterCheckpointSlot> = bind
                .active_slots()
                .chain(invoke_sources.iter().map(|(k, ck)| (k.as_str(), ck)))
                .map(|(slot_name, ck)| strassen_model::AdapterCheckpointSlot {
                    slot_name: slot_name.to_owned(),
                    checkpoint: Arc::clone(ck),
                })
                .collect();
            run_weights.insert_resource(
                strassen_model::ADAPTER_SLOTS_RESOURCE_KEY,
                Arc::new(bound_adapter_slots),
            );
            let lora_slots = crate::lora_slots::extract_plugin_lora_slots(
                &active_dit,
                bind.active_slots()
                    .chain(invoke_sources.iter().map(|(k, ck)| (k.as_str(), ck)))
                    .filter(|(k, _)| !plugin.is_excluded_adapter_slot(k)),
                &call.invocation.lora_activations,
            );
            let active_lora_slot_names: Vec<String> = lora_slots
                .iter()
                .map(|(name, _, _)| name.clone())
                .collect();
            run_weights.insert_resource(
                strassen_model::ACTIVE_LORA_SLOTS_RESOURCE_KEY,
                Arc::new(active_lora_slot_names),
            );
            // Hot-swap generic model LoRAs on warm sessions that delegate adapter loading to
            // the host (`!manages_own_adapters() && !handles_own_adapters()`).
            if !plugin.manages_own_adapters() && !lease.session.handles_own_adapters() {
                let requested_adapters = crate::lora_slots::transformer_adapter_keys(&lora_slots);
                if lease.active_adapters != requested_adapters {
                    let t_swap = Instant::now();
                    let lora_set = if lease.session.wants_per_slot_adapters() {
                        let mut loaded_slots = Vec::with_capacity(lora_slots.len());
                        for slot in &lora_slots {
                            let slot_set = crate::lora_slots::load_model_lora_set(
                                spec.title,
                                std::slice::from_ref(slot),
                            )?;
                            loaded_slots.push(strassen_model::LoadedAdapterSlot {
                                slot_name: slot.0.clone(),
                                checkpoint: Arc::clone(&slot.1),
                                strength: slot.2,
                                loras: slot_set,
                            });
                        }
                        lease
                            .session
                            .set_adapter_slots(&loaded_slots)
                            .map_err(model_error_to_strassen)?
                    } else {
                        let combined =
                            crate::lora_slots::load_model_lora_set(spec.title, &lora_slots)?;
                        lease
                            .session
                            .set_loras(Arc::clone(&combined))
                            .map_err(model_error_to_strassen)?;
                        combined
                    };
                    lease.active_adapters = requested_adapters;
                    lease.active_loras = lora_set;
                    tracing::info!(
                        plugin = spec.id,
                        lora_slots = lora_slots.len(),
                        swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                        "ModelPlugin hot-swapped runtime LoraSet on warm session (0 base weight reload)"
                    );
                }
            }

            let primary_engine = lease
                .session
                .engines()
                .into_iter()
                .next()
                .ok_or_else(|| {
                    Error::Config(format!("ModelSession for `{}` returned no Engine", spec.id))
                })?;

            let llm_cfg = run_ctx.llm_cfg().cloned();
            let llm_cache = run_ctx.llm_cache();
            let precomputed_override = run_ctx.precomputed_override();
            let _incoming_engine_guard = llm_cache
                .map(|cache| cache.register_incoming_engine_scoped(Arc::clone(&primary_engine)));

            let native_te_cache = lease.native_te_cache.clone();
            let bound_te_checkpoints: Vec<(&str, &Arc<tensorfs::store::Checkpoint>)> = bind
                .active_slots()
                .chain(invoke_sources.iter().map(|(k, ck)| (k.as_str(), ck)))
                .collect();
            let text_encoder = llm_cfg.map(|cfg| {
                HybridTextEncoder::new(
                    Arc::clone(&primary_engine),
                    cfg,
                    llm_cache,
                    Some(&native_te_cache),
                    precomputed_override,
                    &bound_te_checkpoints,
                    spec.title,
                )
            });
            let vram_reliever = HostVramReliever {
                llm_cache,
                native_te_cache: Some(&native_te_cache),
            };
            let lora_loader = HostLoraLoader;
            let invoke_meta = strassen_model::InvokeMeta {
                variant_name: bind.variant_name.to_owned(),
                vram_cap_bytes: load_ctx.vram_cap_bytes,
                invoke_unbound: bind.invoke_unbound.clone(),
            };
            let work_dir = run_ctx.create_work_dir()?;

            let request_id = run_ctx.request_id().to_owned();
            let cancel_token = run_ctx.cancel_token();
            let yield_gate = crate::server::active_yield_gate(&request_id);
            let step_verify_mode = run_ctx.policies().step_verification_mode;
            let planned_sdpa = run_ctx.policies().planned_sdpa.clone();
            let mut mode_engines = lease.session.engines();
            if !mode_engines.iter().any(|e| Arc::ptr_eq(e, &primary_engine)) {
                mode_engines.push(Arc::clone(&primary_engine));
            }
            for eng in &mode_engines {
                eng.set_step_verification_mode(step_verify_mode);
                eng.set_planned_sdpa_bindings(planned_sdpa.clone());
            }
            struct StepVerificationModeGuard(Vec<Arc<Engine>>);
            impl Drop for StepVerificationModeGuard {
                fn drop(&mut self) {
                    for eng in &self.0 {
                        eng.set_step_verification_mode(
                            strassen::plan::StepVerificationMode::ObserveOnly,
                        );
                        eng.set_planned_sdpa_bindings(None);
                    }
                }
            }
            let _step_verify_mode_guard = StepVerificationModeGuard(mode_engines);

            let run_warnings: Vec<Value>;
            let exec_outcome: Result<AppOutputs> = {
                let mut progress_sink = IpcRunProgressSink::new(
                    &request_id,
                    run_ctx.writer_mut(),
                    Arc::clone(&cancel_token),
                );
                let step_ctx = match lease.step_ctx.take() {
                    Some(mut existing)
                        if Arc::ptr_eq(existing.engine(), &primary_engine)
                            && !existing.is_capturing()
                            && !existing.scratch().is_frozen() =>
                    {
                        existing.set_cancel(Arc::clone(&cancel_token));
                        existing.set_loras(Arc::clone(&lease.active_loras));
                        existing.set_step_verification_mode(step_verify_mode);
                        existing.set_planned_sdpa_bindings(planned_sdpa.clone());
                        existing.begin_step();
                        existing
                    }
                    _ => strassen::ctx::StepCtx::with_engine(
                        Arc::clone(&primary_engine),
                        16 * 1024 * 1024,
                    )?
                    .with_cancel(Arc::clone(&cancel_token))
                    .with_loras(Arc::clone(&lease.active_loras))
                    .with_step_verification_mode(step_verify_mode)
                    .with_planned_sdpa_bindings(planned_sdpa),
                };
                let fallback_te = strassen_model::NullTextEncoder;
                let te_ref: &dyn TextEncoderService = match text_encoder.as_ref() {
                    Some(enc) => enc,
                    None => &fallback_te,
                };
                let empty_staged = PluginStagedInputs::new();
                let tap_recorder = strassen_model::TapRecorder::disabled();
                let active_loras = Arc::clone(&lease.active_loras);
                let mut plugin_ctx = PluginRunCtx::new(
                    Arc::clone(&primary_engine),
                    step_ctx,
                    &run_weights,
                    te_ref,
                    &empty_staged,
                    &mut progress_sink,
                    tap_recorder,
                    yield_gate,
                    Arc::clone(&cancel_token),
                )
                .with_session(&mut *lease.session)
                .with_work_dir(work_dir.path().to_path_buf())
                .with_loras(active_loras)
                .with_policies(call.profile, call.attention_backend, load_ctx.quant_policy.clone())
                .with_vram_reliever(&vram_reliever)
                .with_lora_loader(&lora_loader)
                .with_invoke_meta(invoke_meta);
                if let Some(pg) = active_pg {
                    plugin_ctx = plugin_ctx.with_ulysses(UlyssesContext::new(pg));
                }

                let run_res = plugin.run_prepared(&mut plugin_ctx, call.invocation);
                let mut meta = plugin_ctx.run_meta().clone();
                let emitted_images = plugin_ctx.take_emitted_images();
                let emitted_videos = plugin_ctx.take_emitted_videos();
                let emitted_sidecars = plugin_ctx.take_emitted_sidecars();
                run_warnings = std::mem::take(&mut meta.warnings);
                let mut returned_step_ctx = plugin_ctx.into_step_ctx();

                let io_err = progress_sink.take_io_error();
                let cancelled = cancel_token.load(Ordering::Acquire)
                    || matches!(run_res, Err(ModelError::Cancelled));
                // Return the clean `StepCtx` to `WarmPluginRunner` only on non-errored,
                // non-cancelled completion after fencing the compute stream and releasing idle
                // scratch leases + auto-pins so `varena` Rung 2/3 & `WarmCache` hooks can reclaim
                // idle memory when another model runs on the same GPU while preserving fixed VAs
                // for CUDA `StepGraph` replay on the next `begin_step`. On error/cancel/fault,
                // still release idle leases before dropping `returned_step_ctx`.
                if run_res.is_ok()
                    && io_err.is_none()
                    && !cancelled
                    && Arc::ptr_eq(returned_step_ctx.engine(), &primary_engine)
                    && !returned_step_ctx.is_capturing()
                    && !returned_step_ctx.scratch().is_frozen()
                {
                    returned_step_ctx.set_step_verification_mode(
                        strassen::plan::StepVerificationMode::ObserveOnly,
                    );
                    returned_step_ctx.set_planned_sdpa_bindings(None);
                    match returned_step_ctx.release_idle_run_leases() {
                        Ok(()) => {
                            lease.step_ctx = Some(returned_step_ctx);
                        }
                        Err(err) => {
                            tracing::warn!(
                                plugin = spec.id,
                                error = %err,
                                "WarmPluginRunner failed to fence/release idle StepCtx leases; dropping warm StepCtx"
                            );
                            drop(returned_step_ctx);
                        }
                    }
                } else {
                    if !returned_step_ctx.is_capturing() {
                        let _ = returned_step_ctx.release_idle_run_leases();
                    }
                    drop(returned_step_ctx);
                }

                // Release all idle scratch leases + auto-pinned weight regions across every
                // `Engine` owned by the warm session (covering model-owned `StepCtx`s such as H3
                // `audio_ctx`/`cached_ctx`, Ideogram/Fibo2 pipeline `step_ctx`/`vae_ctx`, and
                // DAT2/RelayVSR/BiRefNet session `step_ctx`) while preserving fixed VAs and
                // evictable warm weights so a second model on the same GPU never hits `Exhausted`.
                let mut seen_engines: Vec<usize> = Vec::new();
                for eng in lease
                    .session
                    .engines()
                    .into_iter()
                    .chain(std::iter::once(Arc::clone(&primary_engine)))
                {
                    let ptr = Arc::as_ptr(&eng) as usize;
                    if seen_engines.contains(&ptr) {
                        continue;
                    }
                    seen_engines.push(ptr);
                    if let Err(err) = eng.release_all_idle_run_leases() {
                        tracing::warn!(
                            plugin = spec.id,
                            error = %err,
                            "WarmPluginRunner failed to release session idle run leases"
                        );
                    }
                }

                let mut peak_vram_bytes = meta.peak_vram_bytes;
                if let Some((used, _)) = primary_engine.mem_info() {
                    peak_vram_bytes = peak_vram_bytes.max(used);
                }

                if let Some(io_err) = io_err {
                    Err(Error::Io(io_err))
                } else if cancelled {
                    Ok(AppOutputs::Cancelled { peak_vram_bytes })
                } else {
                    match run_res {
                        Ok(model_out) => convert_plugin_output(
                            model_out,
                            emitted_images,
                            emitted_videos,
                            emitted_sidecars,
                            meta,
                            peak_vram_bytes,
                            is_follower,
                        ),
                        Err(err) => Err(model_error_to_strassen(err)),
                    }
                }
            };
            for w in run_warnings {
                run_ctx.warn(w);
            }

            lease.finish_result(&exec_outcome);
            exec_outcome
        }

        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = (id_or_family, bind, warm_cache, call, load_ctx, run_ctx);
            Err(Error::Unsupported(
                "ModelPlugin GPU execution requires a CUDA or Metal build (`cozy-runtime --features cuda`)"
                    .into(),
            ))
        }
    }

    /// Execute a registered [`ModelPlugin`] directly against an already-built [`PluginRunCtx`]
    /// (used by standalone tests and offline harnesses).
    pub fn invoke(
        &self,
        id_or_alias: &str,
        entrypoint: &str,
        payload: Value,
        ctx: &mut PluginRunCtx<'_>,
    ) -> std::result::Result<ModelOutput, PluginHostError> {
        let plugin = self
            .registry
            .resolve(id_or_alias)
            .ok_or_else(|| PluginHostError::UnknownPlugin {
                query: id_or_alias.to_owned(),
            })?;
        let spec = plugin.plugin_spec();
        let has_ep = entrypoint.is_empty()
            || spec.entrypoint(entrypoint).is_some()
            || plugin
                .plugin_companion_specs()
                .iter()
                .any(|cs| cs.entrypoint(entrypoint).is_some());
        if !has_ep {
            return Err(PluginHostError::UnsupportedEntrypoint {
                id: spec.id.to_owned(),
                entrypoint: entrypoint.to_owned(),
            });
        }
        Ok(plugin.run_wire(ctx, entrypoint, payload)?)
    }
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
fn convert_plugin_output(
    model_out: ModelOutput,
    emitted_images: Vec<strassen_model::EmittedImage>,
    emitted_videos: Vec<EmittedVideo>,
    emitted_sidecars: Vec<EmittedSidecar>,
    meta: strassen_model::RunArtifactMeta,
    peak_vram_bytes: u64,
    is_follower: bool,
) -> Result<AppOutputs> {
    if is_follower && matches!(model_out, ModelOutput::Multi { ref artifacts } if artifacts.is_empty()) {
        return Ok(AppOutputs::FollowerCompleted { peak_vram_bytes });
    }
    match model_out {
        ModelOutput::Image(artifact) => {
            let img = emitted_images.into_iter().next().ok_or_else(|| {
                Error::Config(format!(
                    "ModelPlugin returned ImageArtifact `{}` without emitting encoded bytes via RunCtx::emit_image",
                    artifact.id
                ))
            })?;
            let format = map_plugin_image_format(artifact.format);
            let width = img.artifact.width;
            let height = img.artifact.height;
            if meta.single_image_result {
                let media_type = match artifact.format {
                    PluginImageFormat::Png => "image/png",
                    PluginImageFormat::Webp | PluginImageFormat::Jpeg => "image/webp",
                };
                return Ok(AppOutputs::SingleImage {
                    bytes: img.bytes,
                    media_type,
                    width,
                    height,
                    has_alpha: meta.has_alpha,
                    extra_doc_fields: meta.extra_doc_fields,
                    peak_vram_bytes,
                });
            }
            let references = convert_bound_references(meta.references);
            let seed = img.artifact.seed.or(artifact.seed).unwrap_or(meta.seed);
            let prompt = if !meta.prompt.is_empty() {
                meta.prompt
            } else {
                artifact.prompt.unwrap_or_default()
            };
            Ok(AppOutputs::GeneratedImages {
                images: vec![GeneratedImage {
                    png_bytes: img.bytes,
                    width,
                    height,
                    seed,
                }],
                format,
                prompt,
                width,
                height,
                seed: meta.seed,
                references,
                extra_doc_fields: meta.extra_doc_fields,
                peak_vram_bytes,
            })
        }
        ModelOutput::Video(artifact) => {
            let vid = emitted_videos.into_iter().next().ok_or_else(|| {
                Error::Config(format!(
                    "ModelPlugin returned VideoArtifact `{}` without emitting encoded bytes via RunCtx::emit_video",
                    artifact.id
                ))
            })?;
            let width = vid.artifact.width;
            let height = vid.artifact.height;
            let mut video_fields = meta.video_fields;
            video_fields
                .entry("num_frames".into())
                .or_insert_with(|| Value::from(vid.artifact.frame_count));
            video_fields
                .entry("fps".into())
                .or_insert_with(|| Value::from(vid.artifact.fps));
            video_fields
                .entry("has_audio".into())
                .or_insert_with(|| Value::from(vid.artifact.has_audio));
            if meta.audio_sample_rate > 0 {
                video_fields
                    .entry("audio_sample_rate".into())
                    .or_insert_with(|| Value::from(meta.audio_sample_rate));
            }
            if let Some(seed) = vid.artifact.seed.or(artifact.seed) {
                video_fields
                    .entry("seed".into())
                    .or_insert_with(|| Value::from(seed));
            }
            let mut extra_doc_fields = meta.extra_doc_fields;
            extra_doc_fields
                .entry("width".into())
                .or_insert_with(|| Value::from(width));
            extra_doc_fields
                .entry("height".into())
                .or_insert_with(|| Value::from(height));
            extra_doc_fields
                .entry("fps".into())
                .or_insert_with(|| Value::from(vid.artifact.fps));
            let sidecars = emitted_sidecars
                .into_iter()
                .map(|s| AppSidecarArtifact {
                    output_id: s.output_id,
                    ref_name: s.ref_name,
                    spool_filename: s.spool_filename,
                    kind: s.kind,
                    media_type: s.media_type,
                    bytes: s.bytes,
                    extra_fields: s.extra_fields,
                })
                .collect();
            Ok(AppOutputs::Video {
                bytes: vid.bytes,
                media_type: "video/mp4",
                width,
                height,
                model_override: meta.model_override,
                video_fields,
                sidecars,
                extra_doc_fields,
                peak_vram_bytes,
            })
        }
        ModelOutput::Multi { artifacts } => {
            if !artifacts.is_empty() && artifacts.iter().all(|a| matches!(a, cozy_plugin_spec::OutputArtifact::Text(_))) {
                let texts: Vec<String> = artifacts.into_iter().filter_map(|a| match a {
                    cozy_plugin_spec::OutputArtifact::Text(t) => Some(t.text),
                    _ => None,
                }).collect();
                return Ok(if meta.extra_doc_fields.get("response_kind").and_then(Value::as_str) == Some("ask_texts") {
                    AppOutputs::TextBatch { texts, extra_doc_fields: meta.extra_doc_fields, peak_vram_bytes }
                } else {
                    AppOutputs::Text { text: texts.into_iter().next().unwrap_or_default(), extra_doc_fields: meta.extra_doc_fields, peak_vram_bytes }
                });
            }
            if meta.image_collection_result {
                let media_type = emitted_images
                    .first()
                    .map(|i| match i.artifact.format {
                        PluginImageFormat::Png => "image/png",
                        PluginImageFormat::Webp | PluginImageFormat::Jpeg => "image/webp",
                    })
                    .unwrap_or("image/png");
                let mut per_meta = meta.per_image_meta.into_iter();
                let images = emitted_images
                    .into_iter()
                    .map(|img| AppImageItem {
                        bytes: img.bytes,
                        width: img.artifact.width,
                        height: img.artifact.height,
                        extra_fields: per_meta.next().unwrap_or_default(),
                    })
                    .collect();
                return Ok(AppOutputs::ImageCollection {
                    images,
                    media_type,
                    extra_doc_fields: meta.extra_doc_fields,
                    peak_vram_bytes,
                });
            }
            if emitted_images.is_empty() {
                return Err(Error::Config(format!(
                    "ModelPlugin returned Multi ({} artifacts) without emitting image bytes",
                    artifacts.len()
                )));
            }
            let format = emitted_images
                .first()
                .map(|i| map_plugin_image_format(i.artifact.format))
                .unwrap_or(RuntimeImageFormat::Webp);
            let out_w = emitted_images.first().map_or(0, |i| i.artifact.width);
            let out_h = emitted_images.first().map_or(0, |i| i.artifact.height);
            let images: Vec<GeneratedImage> = emitted_images
                .into_iter()
                .enumerate()
                .map(|(idx, img)| GeneratedImage {
                    png_bytes: img.bytes,
                    width: img.artifact.width,
                    height: img.artifact.height,
                    seed: img
                        .artifact
                        .seed
                        .unwrap_or_else(|| meta.seed.wrapping_add(idx as u64)),
                })
                .collect();
            let references = convert_bound_references(meta.references);
            Ok(AppOutputs::GeneratedImages {
                images,
                format,
                prompt: meta.prompt,
                width: out_w,
                height: out_h,
                seed: meta.seed,
                references,
                extra_doc_fields: meta.extra_doc_fields,
                peak_vram_bytes,
            })
        }
        ModelOutput::Text(text) => Ok(AppOutputs::Text {
            text: text.text,
            extra_doc_fields: meta.extra_doc_fields,
            peak_vram_bytes,
        }),
        other => Err(Error::Unsupported(format!(
            "PluginHost output conversion not yet implemented for {other:?}"
        ))),
    }
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
fn convert_bound_references(
    records: Vec<strassen_model::BoundReferenceRecord>,
) -> Vec<BoundReference> {
    records
        .into_iter()
        .map(|r| BoundReference {
            digest: r.digest,
            role: if r.role == "edit" {
                ReferenceRole::Edit
            } else {
                ReferenceRole::Reference
            },
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use cozy_plugin_spec::{
        ImageArtifact, ImageFormat, ModelInputs, OutputKind, PromptingSpec, RuntimeKind,
        entrypoint_spec,
    };
    use serde_json::json;
    use strassen_model::LocalRunHarness;

    use super::*;

    #[derive(ModelInputs)]
    #[cozy(
        entrypoint = "generate",
        summary = "Test migrated plugin",
        retired("legacy_knob" => "Removed in v1")
    )]
    struct MigratedTestInputs {
        prompt: String,
        #[cozy(default = 4, range(1..=16))]
        steps: u32,
    }

    const TEST_ENTRYPOINTS: &[cozy_plugin_spec::EntrypointSpec] =
        &[entrypoint_spec::<MigratedTestInputs>(OutputKind::Image)];

    const TEST_SPEC: ModelSpec = ModelSpec {
        id: "_/synthetic-migrated",
        aliases: &["synthetic-migrated-alias"],
        release: "0.29.0",
        revision: 1,
        updated_at: "2026-12-18",
        title: "Test Migrated Plugin",
        summary: "Verifies PluginRegistry resolution and strict wire contract",
        runtime: RuntimeKind::Strassen,
        family: "synthetic-migrated",
        application: "synthetic_migrated:app",
        entrypoints: TEST_ENTRYPOINTS,
        slots: &[],
        parallel_degrees: &[1],
        canvas: None,
        prompting: PromptingSpec {
            dialect: "plain",
            edit_first: false,
            native_rewriter: None,
            supports_negative: false,
        },
        prompting_profiles: &[],
        recipes: &[],
        retired_fields: &[],
    };

    struct TestMigratedPlugin;

    impl ModelPlugin for TestMigratedPlugin {
        type Inputs = MigratedTestInputs;

        fn spec(&self) -> &'static ModelSpec {
            &TEST_SPEC
        }

        fn run(
            &self,
            _ctx: &mut PluginRunCtx<'_>,
            inputs: Self::Inputs,
        ) -> strassen_model::Result<ModelOutput> {
            let MigratedTestInputsFields { prompt, steps } = inputs.into_fields();
            Ok(ModelOutput::Image(ImageArtifact {
                id: format!("img-steps-{steps}"),
                format: ImageFormat::Png,
                width: 64,
                height: 64,
                seed: None,
                prompt: Some(prompt),
                byte_len: 128,
                sha256: None,
            }))
        }
    }

    #[test]
    fn plugin_host_resolves_registered_plugins_and_refuses_unknown() {
        let mut reg = PluginRegistry::new();
        reg.register(TestMigratedPlugin).unwrap();
        // Duplicate registration fails loudly.
        assert!(matches!(
            reg.register(TestMigratedPlugin),
            Err(PluginHostError::DuplicatePlugin { .. })
        ));

        let host = PluginHost::new(reg);

        // Registered slug & alias resolve cleanly; unregistered slugs return None.
        assert!(matches!(
            host.resolve("synthetic-migrated"),
            Some(p) if p.plugin_spec().id == "_/synthetic-migrated"
        ));
        assert!(matches!(
            host.resolve("synthetic-migrated-alias"),
            Some(p) if p.plugin_spec().id == "_/synthetic-migrated"
        ));
        assert!(host.resolve("sdxl").is_none());
        assert!(host.resolve("nonexistent-model").is_none());

        // Wire invoke succeeds on valid input and rejects retired / unknown keys loudly.
        let mut harness = LocalRunHarness::new();
        {
            let mut ctx = harness.ctx().unwrap();
            let out = host
                .invoke(
                    "synthetic-migrated-alias",
                    "generate",
                    json!({ "prompt": "sunrise over ocean", "steps": 6 }),
                    &mut ctx,
                )
                .unwrap();
            assert!(matches!(out, ModelOutput::Image(img) if img.id == "img-steps-6"));

            let retired_err = host
                .invoke(
                    "synthetic-migrated",
                    "generate",
                    json!({ "prompt": "test", "legacy_knob": 1 }),
                    &mut ctx,
                )
                .unwrap_err();
            assert!(retired_err.to_string().contains("Removed in v1"));
        }

        // Manifest load-time validation accepts valid schema and refuses unknown/retired fields.
        for fields in [
            json!({"name":"generate","fields":[{"name":"bogus_field","type":"str"}]}),
            json!({"name":"generate","request":{"fields":[{"name":"bogus_field","type":"str"}]}}),
            json!({"name":"generate","fields":[{"name":"legacy_knob","type":"str"}]}),
            json!({"name":"generate","fields":[{"name":"prompt","type":"str"}],"request":{"fields":[]}}),
        ] {
            let invalid = json!({"functions":[fields]});
            assert!(host.registry().validate_package_interface("synthetic-migrated", &invalid).is_err(), "{invalid}");
        }
        assert!(
            host.registry()
                .validate_package_interface(
                    "synthetic-migrated",
                    &json!({
                        "functions": [
                            { "name": "generate", "inputs": { "prompt": {}, "steps": {} } },
                            { "name": "quantize", "inputs": { "recipe": {} } }
                        ]
                    })
                )
                .is_ok()
        );
        assert!(
            host.registry()
                .validate_package_interface(
                    "synthetic-migrated",
                    &json!({
                        "functions": [
                            { "name": "generate", "inputs": { "prompt": {}, "bogus_field": {} } }
                        ]
                    })
                )
                .is_err()
        );
    }

    #[test]
    fn default_builtin_routes_flux3_klein_to_plugin_and_validates_live_manifest() {
        let host = PluginHost::default_builtin();

        // All canonical IDs, family slug, and aliases resolve to `Flux3KleinPlugin` FIRST.
        for key in [
            "flux3-klein",
            "flux-3-klein",
            "flux.3-klein",
            "_/flux.3-klein",
            "_/flux3-klein",
            "_/flux-3-klein",
        ] {
            assert!(
                matches!(
                    host.resolve(key),
                    Some(p) if p.plugin_spec().id == "_/flux.3-klein"
                ),
                "expected `{key}` to route to Flux3KleinPlugin"
            );
        }

        // Wave 3B video models route to their Strassen v1 ModelPlugins.
        for (key, expected_id) in [
            ("ltx25", "_/ltx-2.5"),
            ("ltx-2.5", "_/ltx-2.5"),
            ("_/ltx-2.5", "_/ltx-2.5"),
            ("kandinsky-6", "_/kandinsky-6"),
            ("_/kandinsky-6", "_/kandinsky-6"),
            ("kandinsky6", "_/kandinsky-6"),
        ] {
            assert!(
                matches!(
                    host.resolve(key),
                    Some(p) if p.plugin_spec().id == expected_id
                ),
                "expected `{key}` to route to plugin `{expected_id}`"
            );
        }

        // Wave 3C H3 family plugins route through `PluginRegistry`.
        for (query, expected_id) in [
            ("minimax-h3", "_/minimax-h3"),
            ("minimax-h3-image", "_/minimax-h3-image"),
            ("p-h3-image", "_/p-h3-image"),
        ] {
            assert!(
                matches!(
                    host.resolve(query),
                    Some(p) if p.plugin_spec().id == expected_id
                ),
                "expected `{query}` to route to plugin `{expected_id}`"
            );
        }

        // Wave 2A migrated image DiTs (+ companion `rmbg-3`) route through `PluginRegistry`.
        for (query, expected_id) in [
            ("qwen-image-2", "_/qwen-image-2"),
            ("ideogram-4-6", "_/ideogram-4-6"),
            ("fibo-2", "_/fibo-2"),
            ("rmbg-3", "_/fibo-2"),
            ("krea2", "_/krea-2"),
            ("krea-2", "_/krea-2"),
        ] {
            assert!(
                matches!(
                    host.resolve(query),
                    Some(p) if p.plugin_spec().id == expected_id
                ),
                "expected `{query}` to route to plugin `{expected_id}`"
            );
        }

        // Validate real built-in `cozy.package/1` manifests for migrated plugins.
        for (shown, lookup) in [
            ("flux.3-klein", "flux3-klein"),
            ("ltx-2.5", "ltx25"),
            ("kandinsky-6", "kandinsky-6"),
            ("qwen-image-2", "qwen-image-2"),
            ("ideogram-4-6", "ideogram-4-6"),
            ("fibo-2", "fibo-2"),
            ("rmbg-3", "fibo-2"),
            ("krea-2", "krea2"),
        ] {
            let builtin = api::builtins::all()
                .into_iter()
                .find(|b| b.shown() == shown)
                .unwrap_or_else(|| panic!("built-in `{shown}` package exists"));
            let doc = builtin.interface_value();
            host.registry()
                .validate_package_interface(lookup, &doc)
                .unwrap_or_else(|e| {
                    panic!("real built-in `{shown}` cozy.package/1 manifest must validate: {e}")
                });
        }

        let assert_query_eq = |actual: Option<&LlmHiddenStateQuery>,
                               expected: &LlmHiddenStateQuery| {
            let actual = actual.expect("expected pre_encode_query to be Some");
            assert_eq!(actual.prompt, expected.prompt);
            assert_eq!(actual.layers, expected.layers);
            assert_eq!(actual.gemma4_all_layers, expected.gemma4_all_layers);
            assert_eq!(actual.packing, expected.packing);
            assert_eq!(actual.hf_hidden_state_index, expected.hf_hidden_state_index);
            assert_eq!(actual.include_final_norm, expected.include_final_norm);
            assert_eq!(actual.pre_final_norm, expected.pre_final_norm);
            assert_eq!(actual.concat_layers, expected.concat_layers);
            assert_eq!(actual.add_special_tokens, expected.add_special_tokens);
            assert_eq!(actual.parse_special, expected.parse_special);
            assert_eq!(actual.qwen3vl_mode, expected.qwen3vl_mode);
            assert_eq!(actual.references.len(), expected.references.len());
            assert_eq!(actual.pad_multiple, expected.pad_multiple);
            assert_eq!(actual.max_length, expected.max_length);
            assert_eq!(actual.drop_idx, expected.drop_idx);
            assert_eq!(actual.return_image_pad_mask, expected.return_image_pad_mask);
            assert_eq!(actual.dtype, expected.dtype);
            assert_eq!(actual.max_layer, expected.max_layer);
            assert_eq!(actual.images.len(), expected.images.len());
            assert_eq!(actual.expected_hidden_dim, expected.expected_hidden_dim);
        };

        // Verify LTX-2.5 & Kandinsky 6 pre-encode queries match exact `LlmHiddenStateQuery` presets.
        let ltx_meta = HostPrepareMeta {
            application: "ltx_2_5:app",
            variant_name: "ltx-2.5",
            block_count: 48,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };
        let ltx_prep = host
            .prepare_request("ltx25", "generate", &json!({"prompt": "ocean waves at dawn"}), &ltx_meta)
            .expect("ltx25 prepare_request");
        assert_query_eq(
            ltx_prep.pre_encode_query.as_ref(),
            &LlmHiddenStateQuery::ltx25_gemma("ocean waves at dawn", 48, 1024, None),
        );

        let k6_meta = HostPrepareMeta {
            application: "kandinsky_6:app",
            variant_name: "kandinsky-6",
            block_count: 32,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };
        let k6_prep = host
            .prepare_request("kandinsky-6", "generate", &json!({"prompt": "a violin solo"}), &k6_meta)
            .expect("kandinsky-6 prepare_request");
        assert_query_eq(
            k6_prep.pre_encode_query.as_ref(),
            &LlmHiddenStateQuery::kandinsky6_qwen25vl("a violin solo", None),
        );

        // Validate host envelope + prepare_request + pre_encode_query parity + strict refusal.
        let meta = HostPrepareMeta {
            application: "flux_3_klein:app",
            variant_name: "flux-3-klein-4b",
            block_count: 43,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };
        let mut payload = json!({
            "prompt": "a ceramic teapot on a wooden desk",
            "width": 1024,
            "height": 1024,
            "lora_mode": "bake",
            "face_identity": "off",
        });
        crate::server::ExecutorSession::apply_attention_kernel_pin(&mut payload, "profile=fast");
        let prep = host
            .prepare_request("flux3-klein", "generate", &payload, &meta)
            .expect("flux3-klein prepare_request must accept valid payload + host envelope");
        assert_eq!(prep.profile, InferenceProfile::Fast);
        assert_eq!(
            prep.geometry,
            Some(
                DenoiseGeometry::image(1024, 1024)
                    .with_text_tokens(strassen_components::budgets::DEFAULT_TEXT_TOKEN_BUDGET)
            )
        );
        // `lora_mode` and `face_identity` produce explicit `"ignored"` adjustments; `profile` does not.
        assert!(
            prep.adjustments
                .iter()
                .any(|a| a["field"] == "lora_mode" && a["kind"] == "ignored")
        );
        assert!(
            !prep
                .adjustments
                .iter()
                .any(|a| a["field"] == "profile")
        );

        // Pre-encode query matches `LlmHiddenStateQuery::flux3_klein_qwen3_vl` 100%.
        let expected_q =
            LlmHiddenStateQuery::flux3_klein_qwen3_vl("a ceramic teapot on a wooden desk", None);
        let actual_q = prep
            .pre_encode_query
            .as_ref()
            .expect("pre_encode_query must be populated");
        assert_eq!(actual_q.prompt, expected_q.prompt);
        assert_eq!(actual_q.layers, expected_q.layers);
        assert_eq!(actual_q.hf_hidden_state_index, expected_q.hf_hidden_state_index);
        assert_eq!(actual_q.concat_layers, expected_q.concat_layers);
        assert_eq!(actual_q.pad_multiple, expected_q.pad_multiple);
        assert_eq!(actual_q.max_length, expected_q.max_length);
        assert_eq!(actual_q.max_layer, expected_q.max_layer);
        assert_eq!(actual_q.add_special_tokens, expected_q.add_special_tokens);
        assert_eq!(actual_q.parse_special, expected_q.parse_special);

        // Retired `attention_backend`, retired `keep_unchanged`, and unknown fields fail loudly.
        assert!(
            host.prepare_request(
                "flux3-klein",
                "generate",
                &json!({"prompt": "hi", "attention_backend": "flash-attn3-fp8"}),
                &meta,
            )
            .is_err()
        );
        let retired = host
            .prepare_request(
                "flux3-klein",
                "generate",
                &json!({"prompt": "hi", "keep_unchanged": true}),
                &meta,
            )
            .err()
            .expect("keep_unchanged must be refused");
        assert!(retired.contains("keep_unchanged") || retired.contains("retired"));
        let rogue = host
            .prepare_request(
                "flux3-klein",
                "generate",
                &json!({"prompt": "hi", "rogue_field": 123}),
                &meta,
            )
            .err()
            .expect("unknown field must be refused");
        assert!(rogue.contains("rogue_field") || rogue.contains("unknown"));

        // Staged input resolution maps missing refs cleanly to `input_not_staged`.
        let mut up_call = host
            .prepare_request(
                "flux3-klein",
                "upscale",
                &json!({"image": {"file": "missing-ref"}}),
                &meta,
            )
            .expect("upscale prepare succeeds before staging");
        let err = host
            .resolve_prepared_inputs("flux3-klein", &mut up_call, &BTreeMap::new())
            .expect_err("unstaged ref must return NotStaged");
        assert!(matches!(err, ResolvePreparedError::NotStaged(ref e) if e.reference == "missing-ref"));

        let hex = "a".repeat(64);
        let mut staged_map = BTreeMap::new();
        staged_map.insert(
            "image".to_owned(),
            executor_api::InputFile {
                local: PathBuf::from("/spool/inputs/000-image.png"),
                media_type: "image/png".to_owned(),
                digest: format!("sha256:{hex}"),
                length: 256,
                order: 0,
            },
        );
        let mut up_call_ok = host
            .prepare_request(
                "flux3-klein",
                "upscale",
                &json!({"image": {"file": format!("sha256:{hex}")}}),
                &meta,
            )
            .unwrap();
        host.resolve_prepared_inputs("flux3-klein", &mut up_call_ok, &staged_map)
            .expect("staged sha256 ref must resolve cleanly");
    }

    #[test]
    fn default_builtin_routes_flux2_to_plugin_validates_manifest_and_preserves_edit_frame() {
        let host = PluginHost::default_builtin();

        for key in [
            "flux2",
            "flux-2",
            "_/flux-2",
            "_/flux2",
            "flux-2-klein",
            "_/flux-2-klein",
            "_/flux.2-klein",
        ] {
            assert!(
                matches!(
                    host.resolve(key),
                    Some(p) if p.plugin_spec().id == "_/flux-2"
                ),
                "expected `{key}` to route to Flux2Plugin"
            );
        }

        let builtin = api::builtins::find("flux-2").expect("built-in flux-2 package exists");
        host.registry()
            .validate_package_interface("flux2", &builtin.interface_value())
            .expect("real built-in flux-2 cozy.package/1 manifest must validate cleanly");

        // 1. FLUX.2 Dev (`turbo: true` default): pre_encode_query matches Dev Mistral-Small-3.2,
        //    activates `turbo_lora`, preserves `edit_frame` without emitting `"ignored"`, and
        //    emits `"ignored"` for `lora_mode`.
        let dev_meta = HostPrepareMeta {
            application: "flux_2:app",
            variant_name: "flux-2-dev",
            block_count: 56,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };
        let mut dev_payload = json!({
            "prompt": "a lantern on a wooden pier",
            "width": 1024,
            "height": 1024,
            "lora_mode": "bake",
            "edit_frame": { "x": 0.1, "y": 0.2, "w": 0.7, "h": 0.6 }
        });
        crate::server::ExecutorSession::apply_attention_kernel_pin(
            &mut dev_payload,
            "profile=fast",
        );
        let dev_prep = host
            .prepare_request("flux2", "generate", &dev_payload, &dev_meta)
            .expect("flux2 dev prepare_request must succeed");
        assert_eq!(dev_prep.profile, InferenceProfile::Fast);
        assert_eq!(
            dev_prep.invocation.lora_activations.get("turbo_lora").copied(),
            Some(1.0)
        );
        assert!(
            dev_prep
                .adjustments
                .iter()
                .any(|a| a["field"] == "lora_mode" && a["kind"] == "ignored")
        );
        assert!(
            !dev_prep
                .adjustments
                .iter()
                .any(|a| a["field"] == "edit_frame"),
            "flux-2 must consume edit_frame, never strip it as ignored"
        );
        let expected_dev_q = LlmHiddenStateQuery::flux2(
            "a lantern on a wooden pier",
            crate::llm_client::Flux2EncoderProfile::Dev,
        );
        let actual_dev_q = dev_prep
            .pre_encode_query
            .as_ref()
            .expect("flux-2 dev pre_encode_query must be populated");
        assert_eq!(actual_dev_q.prompt, expected_dev_q.prompt);
        assert_eq!(actual_dev_q.layers, expected_dev_q.layers);
        assert_eq!(actual_dev_q.max_layer, expected_dev_q.max_layer);
        assert_eq!(
            actual_dev_q.expected_hidden_dim,
            expected_dev_q.expected_hidden_dim
        );
        assert_eq!(actual_dev_q.max_length, expected_dev_q.max_length);

        // 2. FLUX.2 Dev (`turbo: false`) & Klein 9B do NOT activate `turbo_lora`.
        let dev_base = host
            .prepare_request(
                "flux2",
                "generate",
                &json!({"prompt": "a lantern", "turbo": false}),
                &dev_meta,
            )
            .unwrap();
        assert!(!dev_base.invocation.lora_activations.contains_key("turbo_lora"));

        let klein_meta = HostPrepareMeta {
            application: "flux_2:app",
            variant_name: "flux-2-klein-9b",
            block_count: 32,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };
        let klein_prep = host
            .prepare_request("flux2", "generate", &json!({"prompt": "a cabin"}), &klein_meta)
            .unwrap();
        assert!(!klein_prep.invocation.lora_activations.contains_key("turbo_lora"));
        let expected_klein_q = LlmHiddenStateQuery::flux2(
            "a cabin",
            crate::llm_client::Flux2EncoderProfile::Klein9B,
        );
        let actual_klein_q = klein_prep.pre_encode_query.as_ref().unwrap();
        assert_eq!(actual_klein_q.prompt, expected_klein_q.prompt);
        assert_eq!(actual_klein_q.layers, expected_klein_q.layers);
        assert_eq!(actual_klein_q.max_layer, expected_klein_q.max_layer);
        assert_eq!(
            actual_klein_q.expected_hidden_dim,
            expected_klein_q.expected_hidden_dim
        );

        // 3. Retired `keep_unchanged` and unknown fields fail loudly.
        let retired = host
            .prepare_request(
                "flux2",
                "generate",
                &json!({"prompt": "hi", "keep_unchanged": true}),
                &dev_meta,
            )
            .err()
            .expect("keep_unchanged must be refused");
        assert!(retired.contains("keep_unchanged") || retired.contains("retired"));
        let rogue = host
            .prepare_request(
                "flux2",
                "generate",
                &json!({"prompt": "hi", "mystery_param": 1}),
                &dev_meta,
            )
            .err()
            .expect("unknown field must be refused");
        assert!(rogue.contains("mystery_param") || rogue.contains("unknown"));

        // 4. Staged input resolution maps missing refs to NotStaged and resolves staged sha256 refs.
        let mut up_call = host
            .prepare_request(
                "flux2",
                "upscale",
                &json!({"image": {"file": "missing-flux2-ref"}}),
                &dev_meta,
            )
            .unwrap();
        let err = host
            .resolve_prepared_inputs("flux2", &mut up_call, &BTreeMap::new())
            .expect_err("unstaged ref must return NotStaged");
        assert!(matches!(err, ResolvePreparedError::NotStaged(ref e) if e.reference == "missing-flux2-ref"));

        let hex = "b".repeat(64);
        let mut staged_map = BTreeMap::new();
        staged_map.insert(
            "image".to_owned(),
            executor_api::InputFile {
                local: PathBuf::from("/spool/inputs/000-image.png"),
                media_type: "image/png".to_owned(),
                digest: format!("sha256:{hex}"),
                length: 256,
                order: 0,
            },
        );
        let mut up_call_ok = host
            .prepare_request(
                "flux2",
                "upscale",
                &json!({"image": {"file": format!("sha256:{hex}")}}),
                &dev_meta,
            )
            .unwrap();
        host.resolve_prepared_inputs("flux2", &mut up_call_ok, &staged_map)
            .expect("staged sha256 ref must resolve cleanly");
    }

    #[test]
    fn default_builtin_routes_moss_image_to_plugin_validates_manifest_and_companion_loras() {
        let host = PluginHost::default_builtin();

        for key in ["moss-image", "_/moss-image"] {
            assert!(
                matches!(
                    host.resolve(key),
                    Some(p) if p.plugin_spec().id == "_/moss-image"
                ),
                "expected `{key}` to route to MossImagePlugin"
            );
        }

        let builtin = api::builtins::find("moss-image").expect("built-in moss-image package exists");
        host.registry()
            .validate_package_interface("moss-image", &builtin.interface_value())
            .expect("real built-in moss-image cozy.package/1 manifest must validate cleanly");

        let meta = HostPrepareMeta {
            application: "moss_image:app",
            variant_name: "moss-image",
            block_count: 34,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };

        // 1. Plain T2I: zero companion LoRA activations, strips `edit_frame` with `"ignored"`,
        //    and populates `pre_encode_query` matching `LlmHiddenStateQuery::moss_image_qwen35`.
        let t2i = host
            .prepare_request(
                "moss-image",
                "generate",
                &json!({
                    "prompt": "a quiet mountain temple at dawn",
                    "width": 1024,
                    "height": 1024,
                    "edit_frame": { "x": 0.1, "y": 0.2, "w": 0.7, "h": 0.6 }
                }),
                &meta,
            )
            .expect("moss-image T2I prepare_request must succeed");
        assert!(t2i.invocation.lora_activations.is_empty());
        assert!(
            t2i.adjustments
                .iter()
                .any(|a| a["field"] == "edit_frame" && a["kind"] == "ignored")
        );
        let expected_q = LlmHiddenStateQuery::moss_image_qwen35(
            "a quiet mountain temple at dawn",
            Some(4096),
        );
        let actual_q = t2i
            .pre_encode_query
            .as_ref()
            .expect("moss-image T2I pre_encode_query must be populated");
        assert_eq!(actual_q.prompt, expected_q.prompt);
        assert_eq!(actual_q.layers, expected_q.layers);
        assert_eq!(actual_q.add_special_tokens, expected_q.add_special_tokens);
        assert_eq!(actual_q.parse_special, expected_q.parse_special);
        assert_eq!(actual_q.max_length, expected_q.max_length);
        assert_eq!(actual_q.expected_hidden_dim, expected_q.expected_hidden_dim);

        // 2. Edit entrypoint activates `edit_lora` at strength 1.0 when reference images are given.
        let hex = "c".repeat(64);
        let mut edit_call = host
            .prepare_request(
                "moss-image",
                "edit",
                &json!({
                    "prompt": "make the sky golden sunset",
                    "references": [{"file": format!("sha256:{hex}"), "role": "edit"}]
                }),
                &meta,
            )
            .expect("moss-image edit prepare_request must succeed");
        assert_eq!(
            edit_call.invocation.lora_activations.get("edit_lora").copied(),
            Some(1.0)
        );
        let mut staged_map = BTreeMap::new();
        staged_map.insert(
            "image".to_owned(),
            executor_api::InputFile {
                local: PathBuf::from("/spool/inputs/000-edit.png"),
                media_type: "image/png".to_owned(),
                digest: format!("sha256:{hex}"),
                length: 256,
                order: 0,
            },
        );
        host.resolve_prepared_inputs("moss-image", &mut edit_call, &staged_map)
            .expect("staged edit ref must resolve");

        // 3. Control entrypoint activates `depth` at requested strength (and NOT `edit_lora`).
        let ctrl_call = host
            .prepare_request(
                "moss-image",
                "control",
                &json!({
                    "prompt": "a glass greenhouse",
                    "control": [{
                        "kind": "depth",
                        "image": {"file": format!("sha256:{hex}")},
                        "strength": 0.75
                    }]
                }),
                &meta,
            )
            .expect("moss-image control prepare_request must succeed");
        assert_eq!(
            ctrl_call.invocation.lora_activations.get("depth").copied(),
            Some(0.75)
        );
        assert!(!ctrl_call.invocation.lora_activations.contains_key("edit_lora"));

        // 4. Retired `keep_unchanged` and unknown fields fail loudly; missing staged ref -> NotStaged.
        let retired = host
            .prepare_request(
                "moss-image",
                "generate",
                &json!({"prompt": "hi", "keep_unchanged": true}),
                &meta,
            )
            .err()
            .expect("keep_unchanged must be refused");
        assert!(retired.contains("keep_unchanged") || retired.contains("retired"));
        let rogue = host
            .prepare_request(
                "moss-image",
                "generate",
                &json!({"prompt": "hi", "rogue_moss_param": 7}),
                &meta,
            )
            .err()
            .expect("unknown field must be refused");
        assert!(rogue.contains("rogue_moss_param") || rogue.contains("unknown"));

        let mut missing_up = host
            .prepare_request(
                "moss-image",
                "upscale",
                &json!({"image": {"file": "missing-moss-ref"}}),
                &meta,
            )
            .unwrap();
        let err = host
            .resolve_prepared_inputs("moss-image", &mut missing_up, &BTreeMap::new())
            .expect_err("unstaged ref must return NotStaged");
        assert!(matches!(err, ResolvePreparedError::NotStaged(ref e) if e.reference == "missing-moss-ref"));
    }

    #[test]
    fn default_builtin_routes_wave2b_image_dits_and_validates_live_manifests() {
        let host = PluginHost::default_builtin();

        for (query, expected_id) in [
            ("hunyuan-image-3", "_/hunyuan-image-3"),
            ("_/hunyuan-image-3", "_/hunyuan-image-3"),
            ("hy-nomas", "_/hy-nomas"),
            ("_/hynomas", "_/hy-nomas"),
            ("hidream-o1", "_/hidream-o1"),
            ("_/hidream_o1", "_/hidream-o1"),
            ("anima", "_/anima"),
            ("_/anima", "_/anima"),
        ] {
            assert!(
                matches!(
                    host.resolve(query),
                    Some(p) if p.plugin_spec().id == expected_id
                ),
                "expected `{query}` to route to plugin `{expected_id}`"
            );
        }

        // Validate real built-in `cozy.package/1` manifests for all 4 Wave 2B plugins.
        for pkg_name in ["hunyuan-image-3", "hy-nomas", "hidream-o1", "anima"] {
            let builtin = api::builtins::all()
                .into_iter()
                .find(|b| b.shown() == pkg_name)
                .unwrap_or_else(|| panic!("built-in package `{pkg_name}` exists"));
            let doc = builtin.interface_value();
            host.registry()
                .validate_package_interface(pkg_name, &doc)
                .unwrap_or_else(|e| {
                    panic!("real built-in `{pkg_name}` manifest failed validation: {e}")
                });
        }

        // Verify Hy-Nomas & Anima `TextEncodeRequest` -> `LlmHiddenStateQuery` parity.
        let hn_req = hy_nomas::hy_nomas_text_encode_request("A mountain lake", 0, Some(3584));
        let hn_q = text_encode_request_to_llm_query(&hn_req);
        let hn_expected = LlmHiddenStateQuery::hy_nomas("A mountain lake", 0, Some(3584));
        assert_eq!(hn_q.prompt, hn_expected.prompt);
        assert_eq!(hn_q.layers, hn_expected.layers);
        assert_eq!(hn_q.max_layer, hn_expected.max_layer);
        assert_eq!(hn_q.drop_idx, hn_expected.drop_idx);
        assert_eq!(hn_q.max_length, hn_expected.max_length);
        assert_eq!(hn_q.include_final_norm, hn_expected.include_final_norm);
        assert_eq!(hn_q.hf_hidden_state_index, hn_expected.hf_hidden_state_index);

        let an_req = anima::anima_text_encode_request("1girl, sakura", Some(1024));
        let an_q = text_encode_request_to_llm_query(&an_req);
        let an_expected = LlmHiddenStateQuery::anima_qwen3("1girl, sakura", Some(1024));
        assert_eq!(an_q.prompt, an_expected.prompt);
        assert_eq!(an_q.include_final_norm, an_expected.include_final_norm);
        assert_eq!(an_q.add_special_tokens, an_expected.add_special_tokens);
        assert_eq!(an_q.parse_special, an_expected.parse_special);
        assert_eq!(an_q.max_length, an_expected.max_length);

        // Verify `empty_prompt_zeros` returns `[1, D]` BF16 zeros without hitting cozy-llama.
        let te = LlmClientTextEncoder::new(LlmClientConfig::default(), None, None, "Anima");
        let empty_out = te
            .encode(&anima::anima_text_encode_request("", Some(32)))
            .unwrap();
        assert_eq!(empty_out.shape, vec![1, 32]);
        assert!(empty_out.to_bf16_bytes().iter().all(|&b| b == 0));

        // Verify retired fields are refused across Hunyuan-Image-3 and Anima.
        let meta = HostPrepareMeta {
            application: "test:app",
            variant_name: "default",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        assert!(
            host.prepare_request(
                "hunyuan-image-3",
                "generate",
                &json!({"prompt": "hi", "keep_unchanged": true}),
                &meta,
            )
            .is_err()
        );
        assert!(
            host.prepare_request(
                "anima",
                "generate",
                &json!({"prompt": "hi", "reference_strength": 0.5}),
                &meta,
            )
            .is_err()
        );
    }

    #[test]
    fn default_builtin_routes_h3_family_plugins_and_validates_live_manifests() {
        let host = PluginHost::default_builtin();

        // 1. All three H3 plugins route through `PluginRegistry` FIRST.
        for (key, expected_id) in [
            ("minimax-h3", "_/minimax-h3"),
            ("_/minimax-h3", "_/minimax-h3"),
            ("_/minimaxh3", "_/minimax-h3"),
            ("minimax-h3-image", "_/minimax-h3-image"),
            ("_/minimax-h3-image", "_/minimax-h3-image"),
            ("p-h3-image", "_/p-h3-image"),
            ("_/p-h3-image", "_/p-h3-image"),
        ] {
            assert!(
                matches!(
                    host.resolve(key),
                    Some(p) if p.plugin_spec().id == expected_id
                ),
                "expected `{key}` to route to `{expected_id}`"
            );
        }

        // Validate REAL built-in `cozy.package/1` manifests for all 4 packages (incl. `orbit`!).
        for (pkg_name, family_key) in [
            ("minimax-h3", "minimax-h3"),
            ("orbit", "minimax-h3"),
            ("minimax-h3-image", "minimax-h3-image"),
            ("p-h3-image", "p-h3-image"),
        ] {
            let builtin = api::builtins::find(pkg_name)
                .unwrap_or_else(|| panic!("built-in `{pkg_name}` package must exist"));
            host.registry()
                .validate_package_interface(family_key, &builtin.interface_value())
                .unwrap_or_else(|e| {
                    panic!("real built-in `{pkg_name}` manifest failed validation: {e}")
                });
        }

        // 2. MiniMax-H3 default profile is `Fast` (Owner decision 2026-12-11), `quality: "full"` -> `Quality`,
        //    `quality: "draft"` -> `Aggressive`, explicit `profile` overrides, Orbit routes cleanly!
        let h3_meta = HostPrepareMeta {
            application: "h3:app",
            variant_name: "minimax-h3-fl2va",
            block_count: 50,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };
        let h3_t2va = host
            .prepare_request(
                "minimax-h3",
                "generate",
                &json!({"prompt": "lantern drifting over harbor", "duration_s": 5}),
                &h3_meta,
            )
            .expect("minimax-h3 T2VA prepare_request must succeed");
        assert_eq!(h3_t2va.profile, InferenceProfile::Fast);
        assert!(h3_t2va.pre_encode_query.is_some());
        assert_eq!(
            h3_t2va.invocation.variant_override.as_deref(),
            Some("minimax-h3-fl2va")
        );

        let h3_full = host
            .prepare_request(
                "minimax-h3",
                "generate",
                &json!({"prompt": "lantern drifting over harbor", "quality": "full"}),
                &h3_meta,
            )
            .unwrap();
        assert_eq!(h3_full.profile, InferenceProfile::Quality);

        let h3_override = host
            .prepare_request(
                "minimax-h3",
                "generate",
                &json!({"prompt": "lantern", "quality": "full", "profile": "aggressive"}),
                &h3_meta,
            )
            .unwrap();
        assert_eq!(h3_override.profile, InferenceProfile::Aggressive);

        let orbit_meta = HostPrepareMeta {
            application: "orbit:app",
            variant_name: "minimax-h3-fl2va",
            block_count: 50,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };
        let orbit_prep = host
            .prepare_request(
                "minimax-h3",
                "generate",
                &json!({"image": {"asset": "img-0"}, "prompt": "smooth 360 orbit"}),
                &orbit_meta,
            )
            .expect("orbit prepare_request via minimax-h3 plugin must succeed");
        assert_eq!(orbit_prep.entrypoint, "orbit");
        assert!(orbit_prep.pre_encode_query.is_none());
        assert_eq!(
            orbit_prep.invocation.variant_override.as_deref(),
            Some("minimax-h3-ref2va")
        );

        // 3. MiniMax-H3-Image & P-H3-Image consume `edit_frame`, default to `Quality`, refuse `keep_unchanged`.
        let mh3_meta = HostPrepareMeta {
            application: "minimax_h3_image:app",
            variant_name: "minimax-h3-image",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        let mh3_prep = host
            .prepare_request(
                "minimax-h3-image",
                "generate",
                &json!({
                    "prompt": "editorial fashion studio shot",
                    "edit_frame": {"x": 0.1, "y": 0.1, "w": 0.6, "h": 0.6}
                }),
                &mh3_meta,
            )
            .expect("minimax-h3-image prepare_request with edit_frame must succeed");
        assert_eq!(mh3_prep.profile, InferenceProfile::Quality);
        assert!(!mh3_prep.adjustments.iter().any(|a| a["field"] == "edit_frame"));
        assert!(
            host.prepare_request(
                "minimax-h3-image",
                "generate",
                &json!({"prompt": "hi", "keep_unchanged": true}),
                &mh3_meta,
            )
            .is_err()
        );

        let ph3_meta = HostPrepareMeta {
            application: "p_h3_image:app",
            variant_name: "p-h3-image",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        let ph3_prep = host
            .prepare_request(
                "p-h3-image",
                "generate",
                &json!({
                    "prompt": "sunlit botanical garden",
                    "edit_frame": {"x": 0.0, "y": 0.0, "w": 0.8, "h": 0.8}
                }),
                &ph3_meta,
            )
            .expect("p-h3-image prepare_request with edit_frame must succeed");
        assert_eq!(ph3_prep.profile, InferenceProfile::Quality);
        assert!(!ph3_prep.adjustments.iter().any(|a| a["field"] == "edit_frame"));
        let ph3_q = ph3_prep
            .pre_encode_query
            .as_ref()
            .expect("p-h3-image T2I pre_encode_query must be populated");
        assert!(ph3_q.include_final_norm, "p-h3-image must preserve include_final_norm=true");
        assert_eq!(ph3_q.layers, vec![12, 18, 24, 30]);
        assert!(
            host.prepare_request(
                "p-h3-image",
                "generate",
                &json!({"prompt": "hi", "keep_unchanged": true}),
                &ph3_meta,
            )
            .is_err()
        );
    }

    #[test]
    fn default_builtin_routes_wave4_unet_vision_upscalers_and_orbit_and_validates_manifests() {
        let host = PluginHost::default_builtin();

        // 1. All 6 Wave 4 models route to their Strassen v1 ModelPlugin FIRST.
        let expected_routes = [
            ("sdxl", "_/sdxl"),
            ("_/sdxl", "_/sdxl"),
            ("birefnet", "_/birefnet"),
            ("bi-ref-net", "_/birefnet"),
            ("face-identity", "_/face-identity"),
            ("face-swap", "_/face-identity"),
            ("upscale-dat2", "_/upscale-models"),
            ("upscale-models", "_/upscale-models"),
            ("relayvsr", "_/relayvsr"),
            ("relay-vsr", "_/relayvsr"),
            ("orbit", "_/minimax-h3"),
            ("_/orbit", "_/minimax-h3"),
        ];
        for (query, canonical_id) in expected_routes {
            assert!(
                matches!(
                    host.resolve(query),
                    Some(p) if p.plugin_spec().id == canonical_id
                ),
                "expected `{query}` to route to plugin `{canonical_id}`"
            );
        }

        // Cross-package workflow `orbit` MUST NOT hijack `minimax-h3`!
        assert!(matches!(
            host.resolve("minimax-h3"),
            Some(p) if p.plugin_spec().id == "_/minimax-h3"
        ));

        // 2. Validate every real built-in `cozy.package/1` manifest from `api::builtins`.
        for (pkg_name, lookup_key) in [
            ("sdxl", "sdxl"),
            ("birefnet", "bi-ref-net"),
            ("face-identity", "face-identity"),
            ("upscale-models", "upscale-dat2"),
            ("relayvsr", "relay-vsr"),
            ("orbit", "orbit"),
        ] {
            let builtin = api::builtins::find(pkg_name)
                .unwrap_or_else(|| panic!("built-in `{pkg_name}` package must exist"));
            host.registry()
                .validate_package_interface(lookup_key, &builtin.interface_value())
                .unwrap_or_else(|e| panic!("manifest validation failed for `{pkg_name}`: {e}"));
        }

        // 3. Prepare + resolve_prepared_inputs + strict unknown/retired rejection across all 6.
        let meta = HostPrepareMeta {
            application: "sdxl:app",
            variant_name: "sdxl",
            block_count: 13,
            residency_mode: Some(json!("vmm")),
            output_schema: None,
            encode_only: false,
        };
        let sdxl_prep = host
            .prepare_request(
                "sdxl",
                "generate",
                &json!({"prompt": "alpine lake", "steps": 25, "edit_frame": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}}),
                &meta,
            )
            .expect("sdxl prepare_request");
        assert_eq!(sdxl_prep.features["steps"], json!(25));
        assert!(
            !sdxl_prep
                .adjustments
                .iter()
                .any(|a| a["field"] == "edit_frame")
        );
        let sdxl_faceid_err = host
            .prepare_request("sdxl", "generate", &json!({"prompt": "hi", "faceid": false}), &meta)
            .err()
            .expect("sdxl must refuse retired faceid key");
        assert!(sdxl_faceid_err.contains("FaceID"));
        assert!(
            host.prepare_request("sdxl", "generate", &json!({"prompt": "hi", "rogue_sdxl": 1}), &meta)
                .is_err()
        );

        // BiRefNet prepare + missing staged ref -> NotStaged.
        let mut br_call = host
            .prepare_request(
                "bi-ref-net",
                "remove_background",
                &json!({"image": {"file": "missing-birefnet"}, "output_mode": "rgba", "output_format": "png"}),
                &meta,
            )
            .expect("birefnet prepare_request");
        assert!(matches!(
            host.resolve_prepared_inputs("bi-ref-net", &mut br_call, &BTreeMap::new()),
            Err(ResolvePreparedError::NotStaged(_))
        ));

        // Upscale DAT2 prepare + unknown field refusal.
        assert!(
            host.prepare_request(
                "upscale-dat2",
                "upscale_image",
                &json!({"image": {"file": "img0"}, "resolution": "2160p"}),
                &meta,
            )
            .is_ok()
        );
        assert!(
            host.prepare_request(
                "upscale-dat2",
                "upscale_image",
                &json!({"image": {"file": "img0"}, "bogus": 1}),
                &meta,
            )
            .is_err()
        );

        // Face Identity prepare across all 3 entrypoints.
        assert!(
            host.prepare_request(
                "face-identity",
                "extract_faces",
                &json!({"image": {"file": "img0"}}),
                &meta,
            )
            .is_ok()
        );
        assert!(
            host.prepare_request(
                "face-identity",
                "refine_faces",
                &json!({"image": {"file": "img0"}, "references": [{"file": "ref0"}]}),
                &meta,
            )
            .is_ok()
        );
        assert!(
            host.prepare_request(
                "face-identity",
                "swap_face",
                &json!({"image": {"file": "img0"}, "references": [{"file": "ref0"}]}),
                &meta,
            )
            .is_ok()
        );

        // RelayVSR prepare + missing video -> NotStaged.
        let mut rvsr_call = host
            .prepare_request(
                "relay-vsr",
                "upscale",
                &json!({"video": {"file": "missing-vid"}, "resolution": "1080p", "window_size": 16}),
                &meta,
            )
            .expect("relayvsr prepare_request");
        assert!(matches!(
            host.resolve_prepared_inputs("relay-vsr", &mut rvsr_call, &BTreeMap::new()),
            Err(ResolvePreparedError::NotStaged(_))
        ));

        // Orbit prepare + missing subject -> NotStaged.
        let mut orbit_call = host
            .prepare_request(
                "orbit",
                "orbit",
                &json!({
                    "prompt": {
                        "text": "turn around <hero>",
                        "references": [{"key": "hero", "type": "image", "file": "missing-orbit"}]
                    },
                    "seed": 42
                }),
                &meta,
            )
            .expect("orbit prepare_request");
        assert_eq!(orbit_call.plugin_id, "_/minimax-h3");
        assert!(matches!(
            host.resolve_prepared_inputs("orbit", &mut orbit_call, &BTreeMap::new()),
            Err(ResolvePreparedError::NotStaged(_))
        ));
    }

    #[test]
    fn h3_llm_devices_disjoint_overlap_gate() {
        assert!(!llm_devices_disjoint_from_cuda_ordinal("", 0));
        assert!(!llm_devices_disjoint_from_cuda_ordinal("   ", 0));
        assert!(!llm_devices_disjoint_from_cuda_ordinal("cuda:0", 0));
        assert!(!llm_devices_disjoint_from_cuda_ordinal("cuda", 0));
        assert!(!llm_devices_disjoint_from_cuda_ordinal("0", 0));
        assert!(!llm_devices_disjoint_from_cuda_ordinal("cuda:1,cuda:0", 0));
        assert!(!llm_devices_disjoint_from_cuda_ordinal("unknown", 0));

        assert!(llm_devices_disjoint_from_cuda_ordinal("cpu", 0));
        assert!(llm_devices_disjoint_from_cuda_ordinal("metal", 0));
        assert!(llm_devices_disjoint_from_cuda_ordinal("metal:0", 0));
        assert!(llm_devices_disjoint_from_cuda_ordinal("cuda:1", 0));
        assert!(llm_devices_disjoint_from_cuda_ordinal("cuda", 1));
        assert!(llm_devices_disjoint_from_cuda_ordinal("cuda:1,cuda:2", 0));
        assert!(llm_devices_disjoint_from_cuda_ordinal("1", 0));
    }

    #[test]
    fn ph3_32gb_te_coresidency_and_reclaim_policy() {
        let mib = 1024u64 * 1024;
        let gib = 1024 * mib;

        // Co-residency on 32 GB RTX 5090 (`32_607 MiB`): P-H3-Image (19 GiB DiT + 1.1 GiB VAE +
        // 0.2 GiB activations = 20.3 GiB) + Qwen3-VL-4B (4.6 GiB weights / 6.5 GiB live NVML)
        // MUST stay co-resident on 32 GB even with 1.3 GiB live free, and MUST reclaim on 24 GB!
        let total_5090 = 32_607 * mib;
        let total_4090 = 24 * gib;
        let ph3_verified_peak = 20_787 * mib; // ~20.3 GiB (19 GiB DiT + 1.1 GiB VAE + 0.2 GiB act)
        let ph3_weights = 20_582 * mib; // ~20.1 GiB
        let post_te_5090 =
            crate::server::post_te_required_headroom_bytes(ph3_verified_peak, ph3_weights, total_5090);
        assert!(
            post_te_5090 <= ph3_verified_peak + gib,
            "post-TE headroom must use lean <= 1 GiB margin, got {} MiB",
            post_te_5090 / mib
        );
        let te_4b_weights = 4_710 * mib; // 4.6 GiB
        let te_4b_nvml = 6_656 * mib; // 6.5 GiB including KV/compute/ctx
        assert!(
            !crate::llm_client::should_reclaim_te_after_encode(
                post_te_5090,
                te_4b_weights,
                total_5090,
                Some(3_500 * mib),
                ph3_weights,
            ),
            "P-H3-Image (19 GB) + Qwen3-VL-4B (4.6 GB) MUST stay co-resident on 32 GB RTX 5090"
        );
        assert!(
            !crate::llm_client::should_reclaim_te_after_encode(
                post_te_5090,
                te_4b_nvml,
                total_5090,
                Some(1_331 * mib),
                ph3_verified_peak,
            ),
            "P-H3-Image + Qwen3-VL-4B (6.5 GiB NVML) MUST stay co-resident on 32 GB even at 1.3 GiB live free"
        );
        let post_te_4090 =
            crate::server::post_te_required_headroom_bytes(ph3_verified_peak, ph3_weights, total_4090);
        assert!(
            crate::llm_client::should_reclaim_te_after_encode(
                post_te_4090,
                te_4b_weights,
                total_4090,
                Some(1_500 * mib),
                ph3_weights,
            ),
            "P-H3-Image (20.3 GiB) + Qwen3-VL-4B (4.6 GiB) MUST reclaim TE on tight 24 GB RTX 4090"
        );

        // `should_preserve_matching_te`: cold invoke MUST NOT preserve TE when `te_vram == 0`
        // (unknown footprint), MUST preserve on 32 GB when authoritative TE + model fits, and
        // MUST reclaim on 24 GB cold when TE + model does not fit!
        assert!(
            !crate::server::should_preserve_matching_te(true, false, post_te_5090, 0, total_5090),
            "cold invoke with te_vram == 0 must not blindly preserve TE"
        );
        assert!(
            crate::server::should_preserve_matching_te(
                true,
                false,
                post_te_5090,
                te_4b_nvml,
                total_5090
            ),
            "cold invoke on 32 GB must preserve matching Qwen3-VL-4B when model + TE fits"
        );
        assert!(
            !crate::server::should_preserve_matching_te(
                true,
                false,
                post_te_4090,
                te_4b_weights,
                total_4090
            ),
            "cold invoke on 24 GB must not preserve matching TE when model + TE exceeds usable VRAM"
        );
        assert!(
            !crate::server::should_preserve_matching_te(
                false,
                true,
                post_te_5090,
                te_4b_weights,
                total_5090
            ),
            "non-matching TE must never be preserved"
        );
        assert!(
            crate::server::should_preserve_matching_te(true, true, post_te_5090, 0, total_5090),
            "warm GPU-resident incoming model may preserve matching TE until post-TE reclaim check"
        );
    }

    #[test]
    fn ph3_image_transformer_lora_slots_extract_key_and_load_cleanly() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype as TfDtype, Header, Location, Metadata,
            Tensor as TfTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();

        let d = 8usize;
        let r = 2usize;
        let mut chunk = Vec::new();
        let mut push_f32 = |vals: &[f32]| -> (u64, u64) {
            let rem = chunk.len() % 4096;
            if rem != 0 {
                chunk.resize(chunk.len() + (4096 - rem), 0);
            }
            let off = chunk.len() as u64;
            for &v in vals {
                chunk.extend_from_slice(&v.to_le_bytes());
            }
            (off, (vals.len() * 4) as u64)
        };
        let (base_off, base_len) = push_f32(&vec![0.1f32; d * d]);
        let (a_off, a_len) = push_f32(&vec![0.25f32; r * d]);
        let (b_off, b_len) = push_f32(&vec![0.5f32; d * r]);
        let obj = store.put_bytes(&chunk).unwrap();
        let loc = |offset, length| Body::Data(Location { chunk: 0, offset, length });

        let make_ck = |comp: Component| {
            let hdr = Header::new(vec![obj.clone()], None, vec![comp], Metadata::new()).unwrap();
            let r_ref = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&r_ref.sha256).unwrap())
        };

        let base_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("h3", "1", "MinimaxH3Transformer"),
            config: Config::default(),
            tensors: vec![TfTensor {
                key: "transformer_blocks.0.attn.to_q.weight".into(),
                dtype: TfDtype::F32,
                shape: vec![d as u64, d as u64],
                body: loc(base_off, base_len),
            }],
            assets: BTreeMap::new(),
            ..Default::default()
        });
        let lora_ck = make_ck(Component {
            name: "transformer".into(),
            class: ClassRef::new("h3.lora", "1", "PH3StyleLora"),
            config: Config::default(),
            tensors: vec![
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_A.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![r as u64, d as u64],
                    body: loc(a_off, a_len),
                },
                TfTensor {
                    key: "transformer_blocks.0.attn.to_q.lora_B.weight".into(),
                    dtype: TfDtype::F32,
                    shape: vec![d as u64, r as u64],
                    body: loc(b_off, b_len),
                },
            ],
            assets: BTreeMap::new(),
            ..Default::default()
        });

        let slots = crate::lora_slots::extract_transformer_lora_slots(
            &base_ck,
            [("generate.models.style_lora", &lora_ck)],
        );
        assert_eq!(slots.len(), 1);
        let keys = crate::lora_slots::transformer_adapter_keys(&slots);
        assert_eq!(keys.len(), 1);
        assert_ne!(keys, crate::lora_slots::transformer_adapter_keys(&[]));

        let lora_set = crate::lora_slots::load_transformer_lora_set("p-h3-image", &slots).unwrap();
        assert_eq!(lora_set.len(), 1);
        assert!(!lora_set.is_empty());
    }

    #[test]
    fn default_builtin_plugin_registry_validates_every_non_llm_builtin_manifest() {
        let host = PluginHost::default_builtin();
        let mut validated = Vec::new();
        for builtin in api::builtins::all() {
            let pkg_name = builtin.shown();
            let doc = builtin.interface_value();
            let family = doc
                .get("family")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("builtin manifest {pkg_name} missing `family`"));
            if family == "llm" {
                continue;
            }
            let lookup = if host.registry().contains(&pkg_name) {
                pkg_name.as_str()
            } else {
                family
            };
            assert!(
                host.registry().contains(lookup),
                "builtin `{pkg_name}` (family `{family}`) must be registered in PluginRegistry"
            );
            host.registry()
                .validate_package_interface(lookup, &doc)
                .unwrap_or_else(|e| {
                    panic!("builtin manifest `{pkg_name}` (plugin `{lookup}`) failed validation: {e}")
                });
            validated.push(pkg_name);
        }
        assert!(validated.len() >= 23, "expected >=23 non-LLM manifests, saw {}", validated.len());
    }

    #[test]
    fn resolves_all_dit_non_dit_and_composed_lora_checkpoints() {
        use strassen::internal::weights::{
            COMPOSED_ADAPTER_GRAPH_ASSET, CheckpointResolver, base_layer_alias_key,
        };
        use strassen::weights::{WeightLoader, WeightManifest};
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Location, Metadata, ObjectRef, Tensor,
        };

        let header_for_arch = |arch: &dyn DitArchitecture, class: &str| -> Header {
            let mut cursor = 0u64;
            let align = tensorfs::format::ALIGN;
            let mut tensors = Vec::new();
            for exp in arch.expected_tensors() {
                cursor = (cursor + align - 1) & !(align - 1);
                let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
                tensors.push(Tensor {
                    key: exp.key,
                    dtype: Dtype::BF16,
                    shape: exp.shape,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: cursor,
                        length: len,
                    }),
                });
                cursor += len;
            }
            cursor = (cursor + align - 1) & !(align - 1);
            let comp = Component {
                name: arch.component_name().into(),
                class: ClassRef::new("diffusers", "0.41.0", class),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            Header::new(
                vec![ObjectRef {
                    sha256: "b".repeat(64),
                    length: cursor,
                }],
                None,
                vec![comp],
                Metadata::new(),
            )
            .unwrap()
        };

        let header_from_manifest =
            |comp_name: &str, class_name: &str, manifest: &WeightManifest| -> Header {
                let mut cursor = 0u64;
                let align = tensorfs::format::ALIGN;
                let mut tensors = Vec::new();
                for spec in &manifest.weights {
                    cursor = (cursor + align - 1) & !(align - 1);
                    let shape = spec.shape.to_u64_vec();
                    let len = Dtype::BF16.byte_len(&shape).unwrap();
                    tensors.push(Tensor {
                        key: spec.key.clone(),
                        dtype: Dtype::BF16,
                        shape,
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: cursor,
                            length: len,
                        }),
                    });
                    cursor += len;
                }
                cursor = (cursor + align - 1) & !(align - 1);
                let comp = Component {
                    name: comp_name.into(),
                    class: ClassRef::new("cozy", "0.1.0", class_name),
                    config: Config::new(),
                    tensors,
                    assets: BTreeMap::new(),
                    config_file: None,
                };
                Header::new(
                    vec![ObjectRef {
                        sha256: "c".repeat(64),
                        length: cursor,
                    }],
                    None,
                    vec![comp],
                    Metadata::new(),
                )
                .unwrap()
            };

        let dit_cases: Vec<(&str, &str, Box<dyn DitArchitecture>)> = vec![
            ("flux2", "Flux2Transformer2DModel", Box::new(flux_2::Flux2Model::klein_4b())),
            ("flux3-klein", "Flux3Transformer2DModel", Box::new(flux_3_klein::Flux3KleinModel::distilled())),
            ("minimax-h3", "MiniMaxH3Transformer3DModel", Box::new(minimax_h3::MinimaxH3Model::fl2va())),
            ("minimax-h3-image", "MiniMaxH3ImageTransformer2DModel", Box::new(minimax_h3::MinimaxH3ImageModel::canonical())),
            ("ltx25", "LTX2VideoTransformer3DModel", Box::new(ltx_2_5::Ltx25Model::ltx25_22b())),
            ("qwen-image-2", "QwenImage21Transformer2DModel", Box::new(qwen_image_2::QwenImage2Model::base_21())),
            ("krea2", "Krea2Transformer2DModel", Box::new(krea_2::Krea2Model::turbo())),
            ("moss-image", "MOSSImageTransformer", Box::new(moss_image::MossImageModel::production())),
            ("fibo-2", "BriaFibo2Transformer2DModel", Box::new(fibo_2::Fibo2Model::dev())),
            ("ideogram-4-6", "Ideogram46Transformer2DModel", Box::new(ideogram_4_6::Ideogram46Model::dev())),
            ("ideogram-4-6", "Ideogram46Transformer2DModel", Box::new(ideogram_4_6::Ideogram46Model::dev_fused())),
            ("relay-vsr", "RelayVSR", Box::new(relayvsr::RelayVsrModel::canonical())),
            ("sdxl", "UNet2DConditionModel", Box::new(sdxl::SdxlModel::base_1_0())),
            ("anima", "CosmosTransformer3DModel", Box::new(anima::AnimaModel::canonical())),
            ("hidream-o1", "Qwen3VLForConditionalGeneration", Box::new(hidream_o1::HiDreamO1Model::full())),
            ("hunyuan-image-3", "HunyuanImage3ForCausalMM", Box::new(hunyuan_image_3::HunyuanImage3Model::distil())),
        ];
        for (expected_family, class, model) in dit_cases {
            let header = header_for_arch(model.as_ref(), class);
            let resolved = resolve_checkpoint(&header).unwrap();
            assert_eq!(resolved.family(), expected_family);
            assert_eq!(resolved.component_name(), model.component_name());
            assert!(resolved.as_dit().is_some());

            // Resolve actual built-in calls without consulting a foreign class or a tensor
            // fingerprint. A relabeled source should keep its requested implementation.
            if matches!(expected_family, "flux3-klein" | "flux2" | "krea2" | "moss-image" | "fibo-2" | "ideogram-4-6"
                | "anima" | "hunyuan-image-3" | "hidream-o1") {
                let spec = cozy_model_catalog::ALL_SPECS.iter()
                    .find(|spec| spec.family == expected_family).unwrap();
                let call = spec.entrypoints.iter().find(|ep| {
                    ep.slots.unwrap_or(spec.slots).iter().any(|s| s.name == "model"
                        && s.kind == cozy_plugin_spec::SlotKind::Checkpoint
                        && !s.weights)
                }).expect("primary model slot");
                let binding = executor_api::Binding {
                    application: spec.application.into(),
                    model_binding_path: format!("{}.models.model", call.name),
                    components: vec![model.component_name().into()],
                    ..Default::default()
                };
                let mut companion = binding.clone();
                companion.model_binding_path = format!("{}.models.turbo_lora", call.name);
                assert!(DeclaredTransformer::selections(&[&companion], "").is_err());
                let selections = DeclaredTransformer::selections(&[&companion, &binding], "").unwrap();
                assert_eq!(selections.len(), 1);
                let direct = &selections[&1];
                let mut components = header.components().to_vec();
                let first = &mut components[0];
                first.class = if expected_family == "moss-image" {
                    ClassRef::new("diffusers", "0.36.0", "Krea2Transformer2DModel")
                } else {
                    ClassRef::default()
                };
                let plain = Header::new(header.chunks.clone(), None, components, Metadata::new()).unwrap();
                assert!(direct.resolve(&plain, &["vae".into()]).is_err());
                let native = direct.resolve(&plain, &binding.components).unwrap();
                assert_eq!(native.family(), expected_family);
                assert_eq!(native.variant_name(), resolved.variant_name());
                CheckpointResolver::resolve(&plain, native.as_dit().unwrap()).unwrap();
            }
        }

        // `p-h3-image` vs `minimax-h3` disambiguation.
        let ph3_base = header_for_arch(&minimax_h3::PH3ImageModel::canonical(), "PH3ImageTransformer2DModel");
        assert_eq!(resolve_checkpoint(&ph3_base).unwrap().family(), "minimax-h3");
        let conn_manifest =
            minimax_h3::TextConnector::manifest(&minimax_h3::TextConnectorConfig::canonical())
                .unwrap();
        let conn_hdr = header_from_manifest("text_connector", "PH3ImageTextConnector", &conn_manifest);
        let mut ph3_comps = vec![ph3_base.components()[0].clone(), conn_hdr.components()[0].clone()];
        for t in &mut ph3_comps[1].tensors {
            if let Body::Data(ref mut loc) = t.body {
                loc.chunk = 1;
            }
        }
        let ph3_header = Header::new(
            vec![ph3_base.chunks[0].clone(), conn_hdr.chunks[0].clone()],
            None,
            ph3_comps,
            Metadata::new(),
        )
        .unwrap();
        assert_eq!(resolve_checkpoint(&ph3_header).unwrap().family(), "p-h3-image");

        // Non-DiT models: upscale-dat2, bi-ref-net, face-identity.
        let dat2_wl = WeightLoader::manifest();
        let _ = upscale_dat2::Dat2Model::from_loader(&dat2_wl, upscale_dat2::Dat2Config::tiny_test()).unwrap();
        let dat2_hdr = header_from_manifest("model", "DAT", &dat2_wl.finish_manifest());
        let dat2 = resolve_checkpoint(&dat2_hdr).unwrap();
        assert_eq!(dat2.family(), "upscale-dat2");
        assert!(dat2.as_dit().is_none());

        let biref_hdr = header_from_manifest(
            "model",
            "BiRefNet",
            &birefnet::BiRefNetConfig::tiny_test().canonical_manifest().unwrap(),
        );
        assert_eq!(resolve_checkpoint(&biref_hdr).unwrap().family(), "bi-ref-net");

        let yunet_hdr = header_from_manifest(
            face_detailer::YUNET_COMPONENT_NAME,
            "YuNet",
            &face_detailer::YuNetConfig::yunet_n().canonical_manifest().unwrap(),
        );
        assert_eq!(resolve_checkpoint(&yunet_hdr).unwrap().family(), "face-identity");

        let arc_hdr = header_from_manifest(
            face_swap::ARCFACE_COMPONENT_NAME,
            "ArcFaceResNet",
            &face_swap::ArcFaceConfig::iresnet100().canonical_manifest().unwrap(),
        );
        let arc_res = resolve_checkpoint(&arc_hdr).unwrap();
        assert_eq!(arc_res.family(), "face-identity");
        assert_eq!(arc_res.variant_name(), "face-identity-arcface-ir100");

        // Composed LoRA views (`.base_layer.weight`) resolve cleanly and keep canonical keys.
        for (expected_family, arch) in [
            ("qwen-image-2", Box::new(qwen_image_2::QwenImage2Model::base_21()) as Box<dyn DitArchitecture>),
            ("flux2", Box::new(flux_2::Flux2Model::klein_4b())),
            ("flux3-klein", Box::new(flux_3_klein::Flux3KleinModel::distilled())),
        ] {
            let mut cursor = 0u64;
            let align = tensorfs::format::ALIGN;
            let mut tensors = Vec::new();
            for exp in arch.expected_tensors() {
                cursor = (cursor + align - 1) & !(align - 1);
                let len = Dtype::BF16.byte_len(&exp.shape).unwrap();
                let key = if exp.shape.len() == 2 {
                    base_layer_alias_key(&exp.key).unwrap_or(exp.key)
                } else {
                    exp.key
                };
                tensors.push(Tensor {
                    key,
                    dtype: Dtype::BF16,
                    shape: exp.shape,
                    body: Body::Data(Location { chunk: 0, offset: cursor, length: len }),
                });
                cursor += len;
            }
            cursor = (cursor + align - 1) & !(align - 1);
            let mut assets = BTreeMap::new();
            assets.insert(
                COMPOSED_ADAPTER_GRAPH_ASSET.to_owned(),
                ObjectRef { sha256: "e".repeat(64), length: 2 },
            );
            let header = Header::new(
                vec![ObjectRef { sha256: "d".repeat(64), length: cursor }],
                None,
                vec![Component {
                    name: arch.component_name().into(),
                    class: ClassRef::new("diffusers", "0.41.0", arch.family()),
                    config: Config::new(),
                    tensors,
                    assets,
                    config_file: None,
                }],
                Metadata::new(),
            )
            .unwrap();
            let resolved = resolve_checkpoint(&header).unwrap();
            assert_eq!(resolved.family(), expected_family);
            let weights = CheckpointResolver::resolve(&header, resolved.as_dit().unwrap()).unwrap();
            assert_eq!(weights.total_tensors, arch.expected_tensors().len());
            assert!(
                weights.pinned.tensors.iter()
                    .chain(weights.blocks.iter().flat_map(|b| b.tensors.iter()))
                    .all(|t| !t.key.contains(".base_layer."))
            );
        }
    }

    #[test]
    fn generic_plugin_hooks_replace_host_model_branches() {
        let host = PluginHost::default_builtin();

        // 1. Companion slot discovery hook (`kandinsky-6` + `minimax-h3`, empty on others).
        let k6 = host.resolve("kandinsky-6").unwrap();
        assert_eq!(k6.companion_slots().len(), 1);
        assert_eq!(k6.companion_slots()[0].slot_name, "latent_upscaler");
        assert!(k6.companion_slots()[0].include_in_warm_key);
        let h3 = host.resolve("minimax-h3").unwrap();
        assert_eq!(h3.companion_slots().len(), 1);
        assert_eq!(h3.companion_slots()[0].slot_name, "latent_upscaler");
        assert!(!h3.companion_slots()[0].include_in_warm_key);
        let f3 = host.resolve("flux3-klein").unwrap();
        assert!(f3.companion_slots().is_empty());

        // 2. Excluded adapter slot hook (`ltx25` detailing IC-LoRA, false on others).
        let ltx = host.resolve("ltx25").unwrap();
        assert!(ltx.is_excluded_adapter_slot("detailing_lora"));
        assert!(ltx.is_excluded_adapter_slot("video.models.dfr_lora"));
        assert!(!ltx.is_excluded_adapter_slot("style_lora"));
        assert!(!f3.is_excluded_adapter_slot("detailing_lora"));

        // 3. Declarative entrypoint alias hook (`minimax-h3` + `orbit`, None on others).
        // Routes strictly by catalog ID (`_/orbit`), built-in app ID (`orbit:app`), or exact
        // entrypoint (`orbit`) — never by substring heuristics or payload flags.
        assert_eq!(
            h3.resolve_entrypoint_alias("_/orbit", "generate", &json!({})),
            Some("orbit")
        );
        assert_eq!(
            h3.resolve_entrypoint_alias("orbit:app", "generate", &json!({})),
            Some("orbit")
        );
        assert_eq!(
            h3.resolve_entrypoint_alias("h3:app", "orbit", &json!({})),
            Some("orbit")
        );
        assert_eq!(
            h3.resolve_entrypoint_alias("acme/orbital-cam", "generate", &json!({})),
            None
        );
        assert_eq!(
            h3.resolve_entrypoint_alias("h3:app", "generate", &json!({"orbit": true})),
            None
        );
        assert_eq!(
            h3.resolve_entrypoint_alias("h3:app", "generate", &json!({"mode": "orbit"})),
            None
        );
        assert_eq!(
            h3.resolve_entrypoint_alias("h3:app", "turntable", &json!({})),
            None
        );
        assert_eq!(
            h3.resolve_entrypoint_alias("h3:app", "generate", &json!({"prompt": "cat"})),
            None
        );
        assert_eq!(
            f3.resolve_entrypoint_alias("_/orbit", "orbit", &json!({})),
            None
        );

        // 4. Generic resource keys match H3 video_exec keys byte-for-byte without host importing H3.
        assert_eq!(
            strassen_model::VARIANT_NAME_RESOURCE_KEY,
            minimax_h3::plugin_video_exec::H3_VARIANT_NAME_RESOURCE_KEY
        );
        assert_eq!(
            strassen_model::INVOKE_UNBOUND_RESOURCE_KEY,
            minimax_h3::plugin_video_exec::H3_INVOKE_UNBOUND_RESOURCE_KEY
        );
        assert_eq!(
            strassen_model::VRAM_CAP_BYTES_RESOURCE_KEY,
            minimax_h3::plugin_video_exec::H3_VRAM_CAP_RESOURCE_KEY
        );

        // 5. Follower session loader hook: single-GPU plugins refuse cleanly, and LTX/K6 require
        //    primary `transformer` weights (or CUDA build) through the same unified loader path.
        let engine = Engine::cpu(SmArch::Sm90);
        let empty_weights = strassen_model::WeightSlots::new();
        assert!(f3.load_follower_session(Arc::clone(&engine), &empty_weights).is_err());
        assert!(ltx.load_follower_session(Arc::clone(&engine), &empty_weights).is_err());
        assert!(k6.load_follower_session(engine, &empty_weights).is_err());

        // 6. Option B follower empty Multi output converts cleanly to FollowerCompleted; non-follower fails closed.
        let follower_out = convert_plugin_output(
            ModelOutput::Multi { artifacts: Vec::new() },
            Vec::new(), Vec::new(), Vec::new(),
            strassen_model::RunArtifactMeta::default(), 42, true,
        ).unwrap();
        assert!(matches!(follower_out, AppOutputs::FollowerCompleted { peak_vram_bytes: 42 }));
        assert!(convert_plugin_output(
            ModelOutput::Multi { artifacts: Vec::new() },
            Vec::new(), Vec::new(), Vec::new(),
            strassen_model::RunArtifactMeta::default(), 42, false,
        ).is_err());
    }

    #[test]
    fn default_builtin_registers_native_llm_slugs_text_batch_and_delta_frames() {
        let host = PluginHost::default_builtin();
        for key in ["_/qwen4", "qwen4", "_/qwen-4", "qwen-4", "_/qwen3", "qwen3", "_/qwen3.5", "qwen3.5", "_/qwen3.6", "qwen3.6", "llm"] {
            let p = host.resolve(key).unwrap_or_else(|| panic!("expected `{key}` -> NativeLlmPlugin"));
            assert_eq!((p.plugin_spec().id, p.plugin_spec().family), ("_/qwen4", "llm"));
        }
        for slug in ["qwen3", "qwen3.5", "qwen3.6", "qwen4"] {
            let b = api::builtins::find(slug).unwrap();
            assert_eq!(b.runtime, api::builtins::BuiltinRuntime::Llm);
            host.registry().validate_package_interface(slug, &b.interface_value()).unwrap();
        }
        let txt = |s: &str| cozy_plugin_spec::OutputArtifact::Text(cozy_plugin_spec::TextArtifact {
            text: s.into(), finish_reason: Some("stop".into()), prompt_tokens: Some(4), completion_tokens: Some(2),
        });
        let mut ask_meta = strassen_model::RunArtifactMeta::default();
        ask_meta.extra_doc_fields.insert("response_kind".into(), json!("ask_texts"));
        let batch_out = convert_plugin_output(ModelOutput::Multi { artifacts: vec![txt("one"), txt("two")] }, Vec::new(), Vec::new(), Vec::new(), ask_meta, 128, false).unwrap();
        assert_eq!(batch_out.peak_vram_bytes(), 128);
        assert!(matches!(batch_out, AppOutputs::TextBatch { ref texts, .. } if texts == &vec!["one".to_owned(), "two".to_owned()]));
        let mut single_meta = strassen_model::RunArtifactMeta::default();
        single_meta.extra_doc_fields.insert("response_kind".into(), json!("single_text"));
        let single_out = convert_plugin_output(ModelOutput::Multi { artifacts: vec![txt("only")] }, Vec::new(), Vec::new(), Vec::new(), single_meta, 64, false).unwrap();
        assert!(matches!(single_out, AppOutputs::Text { ref text, .. } if text == "only"));

        let mut wire = Vec::new();
        let mut sink = IpcRunProgressSink::new("req-llm", &mut wire, Arc::new(AtomicBool::new(false)));
        sink.on_text_delta("texts", 1, "hello ");
        sink.on_text_delta("texts", 1, "");
        assert!(sink.take_io_error().is_none());
        drop(sink);
        let mut cur = std::io::Cursor::new(wire);
        let val: Value = serde_json::from_slice(&crate::server::read_frame(&mut cur).unwrap().unwrap()).unwrap();
        assert_eq!((&val["event"], &val["kind"], &val["request_id"]), (&json!("progress"), &json!("text"), &json!("req-llm")));
        assert_eq!(val["text"], json!({"output": "texts", "index": 1, "delta": "hello "}));
        assert!(crate::server::read_frame(&mut cur).unwrap().is_none());
    }
}
