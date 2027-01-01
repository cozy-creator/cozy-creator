//! Pure `#[entrypoint]` `gpu-worker` package host (`Owner decision 2026-12-22`, `cr-434`, `cr-444`).
//!
//! Every built-in model package
//! registers a [`TypedEntrypointPackage`] + `#[entrypoint]` [`OperationRegistration`]s and executes
//! exclusively through [`HostAuthorSession::run_entrypoint`] + [`OperationRegistry`].

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use cozy_plugin_spec::{
    ImageFormat, MediaKind, ModelSpec, ResolvedStagedMedia, SchemaError,
    StagedInputs as PluginStagedInputs,
};
use executor_api::{StagedInputError, parse_sha256_digest};
use serde_json::Value;
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet, ModelWorkload};
use strassen::author::CheckpointWeightStore;
use strassen::engine::Engine;
use strassen::internal::kernels::QuantLane;
use strassen::{
    DenoiseGeometry, Error, InspectPlanReport, Result, SmArch, inspect_v2_header,
};
use strassen_model::{
    EmittedImage, EmittedSidecar, EmittedVideo, EntrypointPrepareHints, ExecOutcome,
    HostAuthorSession, InvocationEnv, ModelError, PrepareMeta as PluginPrepareMeta,
    PreparedBoundaryState, RunProgressSink, SupportedPolicies, TextEncoderService,
    TypedEntrypointPackage, UlyssesContext, VramReliever, detect_component_quant_lane,
    validate_author_request_policy, validate_quant_policy,
};
use tensorfs::format::{
    COZY_ARCH_BIREFNET, COZY_ARCH_FLUX3_KLEIN_DIT, COZY_ARCH_IDEOGRAM_4_6_DIT,
    COZY_ARCH_LTX_2_5_DIT, COZY_ARCH_MINIMAX_H3_DIT, COZY_ARCH_MINIMAX_H3_IMAGE_DIT, COZY_ARCH_P_H3_IMAGE_DIT,
    COZY_ARCH_QWEN_IMAGE_2_DIT, COZY_ARCH_RELAYVSR_WAN, COZY_ARCH_SAM3, COZY_ARCH_SEEDVR2_DIT, Component, Header,
    V2_REQUIRED_ERROR,
};
use thiserror::Error;

use crate::host_binding::{
    AppBinding, AppImageItem, AppOutputs, AppSidecarArtifact, BoundReference, LoadCtx,
    PrepareMeta as HostPrepareMeta, ReferenceRole, ResolvePreparedError, RunCtx as HostRunCtx,
    strip_unconsumed_host_fields_with_adjustments,
};
use crate::server::{
    GeneratedImage, OutputSchema, send_committed_text_delta, send_progress_frame,
    send_sign_frame, send_stage_frame, send_stage_frame_with_phase, send_text_delta, send_text_end,
};
use crate::warm_cache::{ConstructionWarmCache, WarmAdapterKey};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::{
    SharedComponentKey, WarmRunner, WarmRunnerKey, is_sticky_device_fault_error,
};

#[path = "native_te_adapter.rs"]
pub mod native_te_adapter;

pub use native_te_adapter::{
    NativeTeAdapter, NativeTeCacheKey, NativeTeEligibility, NativeTeSourceKind,
    NativeTeUnavailableReason, ResolvedNativeTeSource, SharedNativeTeCache,
    StrassenNativeTeService, TeBinding, TeLayerParityMetrics, TeParityMetrics,
    TeParityQualification, TeParityQualifyConfig, check_te_binding_servable,
    evaluate_native_te_eligibility, evaluate_native_te_eligibility_with_predicate,
    evaluate_te_binding_load, is_native_te_arch_eligible, resolve_native_te_source, te_parity_diff,
    te_parity_qualify,
};

/// Typed errors returned by [`PluginRegistry`] and [`PluginHost`].
#[derive(Debug, Error)]
pub enum PluginHostError {
    #[error("package `{id}` is already registered in PluginRegistry")]
    DuplicatePlugin { id: String },
    #[error("package `{id}` alias `{alias}` collides with already-registered package `{existing}`")]
    AliasCollision {
        id: String,
        alias: String,
        existing: String,
    },
    #[error("model_unmigrated: no #[entrypoint] package registered for `{query}`")]
    UnknownPlugin { query: String },
    #[error("package `{id}` does not declare entrypoint `{entrypoint}`")]
    UnsupportedEntrypoint { id: String, entrypoint: String },
    #[error(transparent)]
    Model(#[from] ModelError),
}

fn normalize_lookup_key(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed.strip_prefix("_/").unwrap_or(trimmed).to_owned()
}

/// Registry mapping canonical [`ModelSpec::id`], `spec.family`, short family slugs, and aliases
/// to declarative [`TypedEntrypointPackage`]s alongside the single
/// [`strassen::author::OperationRegistry`] (`Owner decision 2026-12-22`, `cr-444` Spec #1).
#[derive(Default)]
pub struct PluginRegistry {
    by_canonical_id: BTreeMap<&'static str, Arc<TypedEntrypointPackage>>,
    lookup: BTreeMap<String, &'static str>,
    operations: Arc<strassen::author::OperationRegistry>,
}

impl std::fmt::Debug for PluginRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginRegistry")
            .field("ids", &self.by_canonical_id.keys().collect::<Vec<_>>())
            .field("operations", &self.operations)
            .finish()
    }
}

impl PluginRegistry {
    /// Construct an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct the default built-in registry of migrated `#[entrypoint]` packages.
    pub fn default_builtin() -> Self {
        crate::ensure_builtin_llm_architectures_registered();
        let mut reg = Self::new();
        reg.register_package(character_workflow::package())
            .expect("character workflow entrypoints must be unique");
        reg.register_package(birefnet::package())
            .expect("built-in birefnet EntrypointPackage registration must never collide");
        reg.register_package(flux_3_klein::package())
            .expect("built-in flux_3_klein EntrypointPackage registration must never collide");
        reg.register_package(ideogram_4_6::package())
            .expect("built-in ideogram_4_6 EntrypointPackage registration must never collide");
        reg.register_package(ltx_2_5::package())
            .expect("built-in ltx_2_5 EntrypointPackage registration must never collide");
        reg.register_package(qwen_image_2::package())
            .expect("built-in qwen_image_2 EntrypointPackage registration must never collide");
        reg.register_package(minimax_h3::video_package())
            .expect("built-in minimax_h3 EntrypointPackage registration must never collide");
        reg.register_package(minimax_h3::image_package())
            .expect("built-in minimax_h3_image EntrypointPackage registration must never collide");
        reg.register_package(minimax_h3::p_h3_image_package())
            .expect("built-in p_h3_image EntrypointPackage registration must never collide");
        reg.register_package(prompt_enhancer::package())
            .expect("built-in prompt_enhancer EntrypointPackage registration must never collide");
        reg.register_package(qwen_lm::qwen3_5_package())
            .expect("built-in qwen3.5 EntrypointPackage registration must never collide");
        reg.register_package(qwen_lm::qwen3_package())
            .expect("built-in qwen3 EntrypointPackage registration must never collide");
        reg.register_package(qwen_lm::qwen4_package())
            .expect("built-in qwen4 EntrypointPackage registration must never collide");
        reg.register_package(relayvsr::package())
            .expect("built-in relayvsr EntrypointPackage registration must never collide");
        reg.register_package(sam3::package())
            .expect("built-in sam3 EntrypointPackage registration must never collide");
        reg.register_package(seedvr2::package())
            .expect("built-in seedvr2 EntrypointPackage registration must never collide");
        reg
    }

    /// Register a declarative typed [`TypedEntrypointPackage`], automatically registering every
    /// one of its `#[entrypoint]` operations into [`Self::operations`].
    pub fn register_package(
        &mut self,
        package: TypedEntrypointPackage,
    ) -> std::result::Result<(), PluginHostError> {
        self.register_arc(Arc::new(package))
    }

    /// Register an [`Arc<TypedEntrypointPackage>`], refusing duplicate canonical IDs or alias
    /// collisions loudly.
    pub fn register_arc(
        &mut self,
        package: Arc<TypedEntrypointPackage>,
    ) -> std::result::Result<(), PluginHostError> {
        let spec = package.spec();
        if self.by_canonical_id.contains_key(spec.id) {
            return Err(PluginHostError::DuplicatePlugin {
                id: spec.id.to_owned(),
            });
        }

        let mut keys = Vec::with_capacity(6 + spec.aliases.len() * 2);
        let mut shared_family_keys = Vec::new();
        let mut push_spec_keys = |s: &'static ModelSpec| {
            let is_cross_package_workflow = s.entrypoints.iter().any(|ep| !ep.calls.is_empty());
            keys.push(s.id.to_owned());
            keys.push(normalize_lookup_key(s.id));
            if !s.application.trim().is_empty() {
                keys.push(s.application.trim().to_owned());
            }
            if !is_cross_package_workflow && !s.family.trim().is_empty() {
                let fam = s.family.trim();
                if s.runtime == cozy_plugin_spec::RuntimeKind::NativeLlm && fam == "llm" {
                    shared_family_keys.push(fam.to_owned());
                } else {
                    keys.push(fam.to_owned());
                    keys.push(normalize_lookup_key(fam));
                }
            }
            for &alias in s.aliases {
                keys.push(alias.to_owned());
                keys.push(normalize_lookup_key(alias));
            }
        };
        push_spec_keys(spec);
        for &comp in package.companion_specs() {
            push_spec_keys(comp);
        }
        keys.sort();
        keys.dedup();
        shared_family_keys.sort();
        shared_family_keys.dedup();

        for key in &keys {
            if let Some(&existing) = self.lookup.get(key) {
                return Err(PluginHostError::AliasCollision {
                    id: spec.id.to_owned(),
                    alias: key.clone(),
                    existing: existing.to_owned(),
                });
            }
        }

        // Pre-validate every #[entrypoint] registration before mutating lookup tables.
        for &entry in package.entrypoints() {
            if self.operations.get(entry.package, entry.name).is_some() {
                return Err(PluginHostError::DuplicatePlugin {
                    id: format!("{}.{}", entry.package, entry.name),
                });
            }
        }
        for &entry in package.entrypoints() {
            Arc::make_mut(&mut self.operations)
                .register(entry)
                .map_err(|e| PluginHostError::Model(ModelError::Execution(e.to_string())))?;
        }
        if let Err(err) = crate::describe::verify_spec_matches_operations(spec, &self.operations) {
            return Err(PluginHostError::Model(ModelError::Execution(err)));
        }
        for &comp in package.companion_specs() {
            if let Err(err) =
                crate::describe::verify_spec_matches_operations(comp, &self.operations)
            {
                return Err(PluginHostError::Model(ModelError::Execution(err)));
            }
        }
        for key in keys {
            self.lookup.insert(key, spec.id);
        }
        for key in shared_family_keys {
            self.lookup.entry(key).or_insert(spec.id);
        }
        self.by_canonical_id.insert(spec.id, package);
        Ok(())
    }

    /// Resolve a registered package by canonical `id`, `family` slug, short name (without `_/`),
    /// or alias.
    pub fn resolve(&self, id_or_alias: &str) -> Option<&Arc<TypedEntrypointPackage>> {
        let q = id_or_alias.trim();
        if q.is_empty() {
            return None;
        }
        if let Some(canonical) = self.lookup.get(q).or_else(|| self.lookup.get(&normalize_lookup_key(q))) {
            return self.by_canonical_id.get(canonical);
        }
        // Legacy LLM application names were case insensitive. Keep other packages exact.
        let canonical = self.lookup.get(&normalize_lookup_key(q).to_ascii_lowercase())?;
        self.by_canonical_id.get(canonical).filter(|pkg| {
            pkg.spec().runtime == cozy_plugin_spec::RuntimeKind::NativeLlm
        })
    }

    fn resolve_for_application(
        &self,
        id_or_family: &str,
        application: &str,
    ) -> Option<&Arc<TypedEntrypointPackage>> {
        // Old bindings carry only the shared family plus the application name.
        // An explicit package id always wins over a stale application hint.
        if id_or_family.trim().eq_ignore_ascii_case("llm")
            && let Some(pkg) = self.resolve(application)
            && pkg.spec().runtime == cozy_plugin_spec::RuntimeKind::NativeLlm
        {
            return Some(pkg);
        }
        self.resolve(id_or_family)
    }

    /// Returns `true` if `id_or_alias` resolves to a registered `#[entrypoint]` package.
    pub fn contains(&self, id_or_alias: &str) -> bool {
        self.resolve(id_or_alias).is_some()
    }

    /// Returns `true` if `query` matches a catalog model that has not yet migrated onto
    /// `#[entrypoint]` + `req.sample`.
    pub fn is_known_unmigrated(&self, query: &str) -> bool {
        if self.contains(query) {
            return false;
        }
        let norm = normalize_lookup_key(query);
        cozy_model_catalog::ALL_SPECS.iter().any(|s| {
            s.id == query
                || normalize_lookup_key(s.id) == norm
                || s.family == query
                || normalize_lookup_key(s.family) == norm
                || s.application == query
                || s.aliases
                    .iter()
                    .any(|&a| a == query || normalize_lookup_key(a) == norm)
        })
    }

    /// Number of registered packages.
    pub fn len(&self) -> usize {
        self.by_canonical_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_canonical_id.is_empty()
    }

    /// Every package the registered entries serve, companions included, sorted by id.
    pub fn packages(&self) -> Vec<&'static ModelSpec> {
        let mut out: Vec<&'static ModelSpec> = self
            .by_canonical_id
            .values()
            .flat_map(|p| {
                std::iter::once(p.spec()).chain(p.companion_specs().iter().copied())
            })
            .collect();
        out.sort_by_key(|spec| spec.id);
        out
    }

    /// Register a standalone `#[entrypoint]` operation (`cr-444` Spec #1) so one declaration
    /// feeds BOTH `describe()` discovery AND sealed runtime dispatch.
    pub fn register_operation(
        &mut self,
        reg: &'static strassen::author::OperationRegistration,
    ) -> std::result::Result<(), PluginHostError> {
        Arc::make_mut(&mut self.operations)
            .register(reg)
            .map_err(|e| PluginHostError::Model(ModelError::Execution(e.to_string())))
    }

    /// Borrow the unified [`strassen::author::OperationRegistry`].
    #[inline]
    pub fn operations(&self) -> &strassen::author::OperationRegistry {
        &self.operations
    }

    /// Borrow a cloneable [`Arc`] handle to the unified [`strassen::author::OperationRegistry`].
    #[inline]
    pub fn operations_arc(&self) -> &Arc<strassen::author::OperationRegistry> {
        &self.operations
    }

    /// Mutably borrow the unified [`strassen::author::OperationRegistry`].
    #[inline]
    pub fn operations_mut(&mut self) -> &mut strassen::author::OperationRegistry {
        Arc::make_mut(&mut self.operations)
    }

    /// Validate a `cozy.package/1` interface document against a registered package's [`ModelSpec`]
    /// at `Load` time before opening checkpoints.
    pub fn validate_package_interface(
        &self,
        id_or_alias: &str,
        interface_doc: &Value,
    ) -> std::result::Result<(), String> {
        let doc_pkg = interface_doc
            .get("package")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let Some(pkg) = doc_pkg
            .and_then(|p| self.resolve(p))
            .or_else(|| self.resolve(id_or_alias))
        else {
            return Ok(());
        };
        let primary_spec = pkg.spec();
        let companion_specs = pkg.companion_specs();
        let preferred_spec = doc_pkg
            .or(Some(id_or_alias))
            .and_then(|q| {
                let norm = normalize_lookup_key(q);
                companion_specs
                    .iter()
                    .copied()
                    .chain(std::iter::once(primary_spec))
                    .find(|s| {
                        s.id == q
                            || s.application == q
                            || normalize_lookup_key(s.id) == norm
                            || s.aliases
                                .iter()
                                .any(|&a| a == q || normalize_lookup_key(a) == norm)
                    })
            })
            .unwrap_or(primary_spec);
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
            let resolved_ep = preferred_spec
                .entrypoint(ep_name)
                .map(|ep| (preferred_spec, ep))
                .or_else(|| primary_spec.entrypoint(ep_name).map(|ep| (primary_spec, ep)))
                .or_else(|| {
                    companion_specs
                        .iter()
                        .find_map(|cs| cs.entrypoint(ep_name).map(|ep| (*cs, ep)))
                });
            let wire_fields = if preferred_spec.id == primary_spec.id {
                pkg.wire_fields_for_entrypoint(ep_name)
            } else {
                preferred_spec
                    .entrypoint(ep_name)
                    .map(|ep| ep.fields)
                    .or_else(|| pkg.wire_fields_for_entrypoint(ep_name))
            };
            if resolved_ep.is_none() && wire_fields.is_none() {
                return Err(format!(
                    "manifest for package `{}` declares unknown entrypoint `{ep_name}`",
                    preferred_spec.id
                ));
            }
            let (spec, ep_spec) = match resolved_ep {
                Some((s, e)) => (s, Some(e)),
                None => (preferred_spec, None),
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
                    // Older published Hub package manifests may still advertise a field that the
                    // runtime has since retired (`retired_fields`). Allow loading the package so
                    // existing releases stay runnable; Calcifer hides retired options in UI and
                    // request admission / `ModelInputs` refuses any caller passing the field with
                    // `option_retired` / `SchemaError::RetiredField`.
                    tracing::warn!(
                        package = spec.id,
                        entrypoint = ep_name,
                        field = field_name.as_str(),
                        reason = retired.reason,
                        "published package manifest declares retired field; callers passing it will be refused loudly"
                    );
                    continue;
                }
                let accepted = accepted_fields
                    .iter()
                    .any(|f| f.name == field_name || f.aliases.contains(&field_name.as_str()));
                if !accepted {
                    return Err(format!(
                        "manifest for package `{}` entrypoint `{ep_name}` declares field `{field_name}` not accepted by its ModelInputs schema",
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

/// Identified model metadata from a `cozytensors/2` [`Header`]: canonical [`ModelSpec::family`]
/// slug, variant name, and primary component name.
pub struct ResolvedCheckpoint {
    family: &'static str,
    variant: String,
    component: String,
}

impl ResolvedCheckpoint {
    pub fn new(
        family: &'static str,
        variant: impl Into<String>,
        component: impl Into<String>,
    ) -> Self {
        Self {
            family,
            variant: variant.into(),
            component: component.into(),
        }
    }

    pub fn non_dit(
        family: &'static str,
        variant: impl Into<String>,
        component: impl Into<String>,
    ) -> Self {
        Self::new(family, variant, component)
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
}

fn require_v2_header(header: &Header) -> Result<()> {
    if !header.is_v2() {
        return Err(Error::Weights(V2_REQUIRED_ERROR.into()));
    }
    Ok(())
}

fn expected_v2_dit_arch(spec: &ModelSpec) -> Option<&'static str> {
    use cozy_model_catalog::models;
    if spec.id == models::flux_3_klein::SPEC.id {
        Some(COZY_ARCH_FLUX3_KLEIN_DIT)
    } else if spec.id == models::ideogram_4_6::SPEC.id {
        Some(COZY_ARCH_IDEOGRAM_4_6_DIT)
    } else if spec.id == models::ltx_2_5::SPEC.id {
        Some(COZY_ARCH_LTX_2_5_DIT)
    } else if spec.id == models::qwen_image_2::SPEC.id {
        Some(COZY_ARCH_QWEN_IMAGE_2_DIT)
    } else if spec.id == models::minimax_h3::SPEC.id {
        Some(COZY_ARCH_MINIMAX_H3_DIT)
    } else if spec.id == models::minimax_h3_image::SPEC.id {
        Some(COZY_ARCH_MINIMAX_H3_IMAGE_DIT)
    } else if spec.id == models::p_h3_image::SPEC.id {
        Some(COZY_ARCH_P_H3_IMAGE_DIT)
    } else {
        None
    }
}

fn resolve_v2_component(header: &Header, comp: &Component) -> Result<Option<ResolvedCheckpoint>> {
    let Some(arch) = header.component_arch(&comp.name) else {
        return Ok(None);
    };
    let resolved = match arch {
        COZY_ARCH_FLUX3_KLEIN_DIT => {
            let cfg = flux_3_klein::Flux3KleinConfig::from_config(comp)?;
            ResolvedCheckpoint::new("flux3-klein", cfg.variant_name(), comp.name.clone())
        }
        COZY_ARCH_IDEOGRAM_4_6_DIT => {
            let cfg = ideogram_4_6::Ideogram46Config::from_config(comp)?;
            ResolvedCheckpoint::new("ideogram-4-6", cfg.variant_name(), comp.name.clone())
        }
        COZY_ARCH_LTX_2_5_DIT => {
            let config = serde_json::Value::Object(comp.config.clone());
            ltx_2_5::TransformerConfig::from_json(&config).map_err(Error::Config)?;
            ResolvedCheckpoint::new("ltx-2.5", "ltx-2.5", comp.name.clone())
        }
        COZY_ARCH_QWEN_IMAGE_2_DIT => {
            let cfg = qwen_image_2::QwenImage2Config::from_config(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            ResolvedCheckpoint::new("qwen-image-2", cfg.variant_name(), comp.name.clone())
        }
        COZY_ARCH_MINIMAX_H3_DIT => {
            let cfg = minimax_h3::MinimaxH3Config::from_config(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            ResolvedCheckpoint::new("minimax-h3", cfg.variant_name(), comp.name.clone())
        }
        COZY_ARCH_MINIMAX_H3_IMAGE_DIT => {
            let cfg = minimax_h3::MinimaxH3ImageConfig::from_config(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            ResolvedCheckpoint::new("minimax-h3-image", cfg.variant_name(), comp.name.clone())
        }
        COZY_ARCH_P_H3_IMAGE_DIT => {
            let cfg = minimax_h3::PH3ImageConfig::from_dit_component(comp)
                .map_err(|e| Error::Config(e.to_string()))?;
            ResolvedCheckpoint::new("p-h3-image", cfg.variant_name(), comp.name.clone())
        }
        COZY_ARCH_BIREFNET => {
            let cfg = birefnet::BiRefNetConfig::from_config(comp)?;
            let variant = if cfg.embed_dim == 192 && cfg.depths == [2, 2, 18, 2] {
                "birefnet-swin-l"
            } else {
                "birefnet"
            };
            ResolvedCheckpoint::new("bi-ref-net", variant, comp.name.clone())
        }
        COZY_ARCH_RELAYVSR_WAN => {
            let _ = relayvsr::WanVsrConfig::from_config(comp)?;
            ResolvedCheckpoint::new("relay-vsr", "relayvsr-wan5b-flash-s", comp.name.clone())
        }
        COZY_ARCH_SAM3 => {
            sam3::Sam3Config::from_component(comp).map_err(Error::Config)?;
            ResolvedCheckpoint::new("sam3", "sam3.1", comp.name.clone())
        }
        COZY_ARCH_SEEDVR2_DIT => {
            let _ = seedvr2::SeedVr2DitConfig::from_config(comp)?;
            ResolvedCheckpoint::new("seedvr2", "seedvr2-7b", comp.name.clone())
        }
        _ => return Ok(None),
    };
    Ok(Some(resolved))
}

/// Bind declared primary transformer slots at load.
pub(crate) struct DeclaredTransformer {
    spec: &'static ModelSpec,
    expected_arch: &'static str,
    components: Vec<&'static str>,
}

impl DeclaredTransformer {
    pub(crate) fn selections(
        bindings: &[&executor_api::Binding],
        fallback_app: &str,
    ) -> Result<BTreeMap<usize, Self>> {
        let mut required_by = None;
        let selections: BTreeMap<_, _> = bindings
            .iter()
            .enumerate()
            .filter_map(|(index, binding)| {
                let app = if binding.application.is_empty() {
                    fallback_app
                } else {
                    &binding.application
                };
                let spec = cozy_model_catalog::find_spec_by_application(app)?;
                let expected_arch = expected_v2_dit_arch(spec)?;
                let (function, name) = binding.model_binding_path.rsplit_once(".models.")?;
                let entry = spec.entrypoint(function)?;
                let direct_slots = entry.slots.unwrap_or(spec.slots);
                let promoted_slots = entry
                    .calls
                    .iter()
                    .filter(|call| spec.matches_id(call.package))
                    .flat_map(|call| call.models.iter().map(|slot| (call.function, slot)));
                if direct_slots
                    .iter()
                    .chain(promoted_slots.clone().map(|(_, slot)| slot))
                    .any(|slot| slot.primary_transformer_component().is_some())
                {
                    required_by = Some((spec.id, entry.name));
                }
                let direct = direct_slots.iter().find(|s| s.name == name);
                let components = if let Some(slot) = direct {
                    vec![slot.primary_transformer_component()?]
                } else {
                    let mut promoted = promoted_slots
                        .filter(|(child, slot)| {
                            slot.name == name
                                || api::interface::child_param(child, slot.name) == name
                        })
                        .map(|(_, slot)| slot);
                    let first = promoted.next()?;
                    let mut cands = vec![first.primary_transformer_component()?];
                    for slot in promoted {
                        if slot.class != first.class {
                            return None;
                        }
                        let comp = slot.primary_transformer_component()?;
                        if !cands.contains(&comp) {
                            cands.push(comp);
                        }
                    }
                    cands
                };
                Some((
                    index,
                    Self {
                        spec,
                        expected_arch,
                        components,
                    },
                ))
            })
            .collect();
        if selections.is_empty()
            && let Some((package, function)) = required_by
        {
            return Err(Error::Weights(format!(
                "{package}/{function} requires a main checkpoint, only companions were supplied"
            )));
        }
        Ok(selections)
    }

    pub(crate) fn bind(
        &self,
        header: &Header,
        components: &[String],
        have_primary: bool,
    ) -> Result<Option<ResolvedCheckpoint>> {
        let resolved = self.resolve(header, components)?;
        if have_primary {
            strassen::internal::weights::ResolvedModelWeights::from_v2_header(
                header,
                resolved.component_name(),
            )?;
            Ok(None)
        } else {
            Ok(Some(resolved))
        }
    }

    pub(crate) fn resolve(
        &self,
        header: &Header,
        components: &[String],
    ) -> Result<ResolvedCheckpoint> {
        require_v2_header(header)?;
        let selected = self
            .components
            .iter()
            .copied()
            .find(|&cand| {
                (components.is_empty() || components.iter().any(|c| c == cand))
                    && header.component(cand).is_some()
            });
        let Some(comp_name) = selected else {
            let any_selected = components.is_empty()
                || self
                    .components
                    .iter()
                    .any(|&cand| components.iter().any(|c| c == cand));
            if !any_selected {
                return Err(Error::Weights(format!(
                    "{} requires component one of {:?} but the binding selected {:?}",
                    self.spec.id, self.components, components
                )));
            }
            return Err(Error::Weights(format!(
                "{} requires component one of {:?}",
                self.spec.id, self.components
            )));
        };
        let component = header.component(comp_name).ok_or_else(|| {
            Error::Weights(format!(
                "{} requires component {}",
                self.spec.id, comp_name
            ))
        })?;
        let found_arch = header.component_arch(comp_name);
        if found_arch != Some(self.expected_arch) {
            return Err(Error::Config(format!(
                "package {} requires {} {} (arch {:?}), got arch {:?}",
                self.spec.id, self.spec.family, comp_name, self.expected_arch, found_arch
            )));
        }
        let resolved = resolve_v2_component(header, component)?.ok_or_else(|| {
            Error::Config(format!(
                "package {} failed to resolve {} {} (arch {:?})",
                self.spec.id, self.spec.family, comp_name, self.expected_arch
            ))
        })?;
        if resolved.family() != self.spec.family || resolved.component_name() != component.name {
            return Err(Error::Config(format!(
                "package {} requires {} {}, resolved {} {}",
                self.spec.id,
                self.spec.family,
                comp_name,
                resolved.family(),
                resolved.component_name()
            )));
        }
        Ok(resolved)
    }
}

fn resolve_v2_within(header: &Header, requested: &[&str]) -> Result<ResolvedCheckpoint> {
    require_v2_header(header)?;
    if requested.is_empty() {
        for preferred in ["transformer", "model"] {
            if let Some(comp) = header.component(preferred)
                && let Some(resolved) = resolve_v2_component(header, comp)?
            {
                return Ok(resolved);
            }
        }
        for comp in header.components() {
            if let Some(resolved) = resolve_v2_component(header, comp)? {
                return Ok(resolved);
            }
        }
        let names: Vec<String> = header
            .components()
            .iter()
            .map(|c| {
                format!(
                    "{}:{}",
                    c.name,
                    header.component_arch(&c.name).unwrap_or(&c.class.name)
                )
            })
            .collect();
        return Err(Error::UnsupportedArchitecture(format!(
            "model_unmigrated: no migrated #[entrypoint] architecture found in this checkpoint (components: {})",
            names.join(", ")
        )));
    }
    for preferred in ["transformer", "model"] {
        if requested.contains(&preferred)
            && let Some(comp) = header.component(preferred)
            && let Some(resolved) = resolve_v2_component(header, comp)?
        {
            return Ok(resolved);
        }
    }
    for &name in requested {
        if let Some(comp) = header.component(name)
            && let Some(resolved) = resolve_v2_component(header, comp)?
        {
            return Ok(resolved);
        }
    }
    Err(Error::UnsupportedArchitecture(format!(
        "model_unmigrated: no migrated #[entrypoint] architecture found in requested component(s) {}",
        requested.join(", ")
    )))
}

/// Identify any migrated Strassen model from a `cozytensors/2` [`Header`].
pub fn resolve_checkpoint(header: &Header) -> Result<ResolvedCheckpoint> {
    resolve_v2_within(header, &[])
}

enum LlmResolveOutcome {
    Matched(ResolvedCheckpoint),
    ValidationError(Error),
    NotLlm,
}

fn resolve_llm_within(
    ckpt: &tensorfs::store::Checkpoint,
    requested: &[&str],
) -> LlmResolveOutcome {
    crate::ensure_builtin_llm_architectures_registered();
    if requested.is_empty() {
        return match strassen_model::native_llm::check_generative_llm_checkpoint_header(ckpt, None)
        {
            Ok((spec, comp_name)) => LlmResolveOutcome::Matched(ResolvedCheckpoint::new(
                "llm",
                format!("{}:{comp_name}", spec.id()),
                comp_name,
            )),
            Err(llm_err) => {
                if strassen_model::native_llm::names_language_model(ckpt, None) {
                    LlmResolveOutcome::ValidationError(llm_err)
                } else {
                    LlmResolveOutcome::NotLlm
                }
            }
        };
    }

    let mut first_llm_err: Option<Error> = None;
    for &name in requested {
        match strassen_model::native_llm::check_generative_llm_checkpoint_header(ckpt, Some(name)) {
            Ok((spec, comp_name)) => {
                return LlmResolveOutcome::Matched(ResolvedCheckpoint::new(
                    "llm",
                    format!("{}:{comp_name}", spec.id()),
                    comp_name,
                ));
            }
            Err(llm_err) => {
                if first_llm_err.is_none()
                    && strassen_model::native_llm::names_language_model(ckpt, Some(name))
                {
                    first_llm_err = Some(llm_err);
                }
            }
        }
    }
    match first_llm_err {
        Some(err) => LlmResolveOutcome::ValidationError(err),
        None => LlmResolveOutcome::NotLlm,
    }
}

/// Identify any migrated Strassen model (DiT, vision, OR generative native LLM/VLM) from an opened
/// `cozytensors/2` [`tensorfs::store::Checkpoint`] with awareness of the binding's application
/// family (`prefer_llm`) and explicit component selector (`components`, e.g. `["prompt_upsampler"]`
/// on `prunaai/p-h3-image@0.2.1:prompt_upsampler`).
pub fn resolve_checkpoint_for_binding(
    ckpt: &tensorfs::store::Checkpoint,
    prefer_llm: bool,
    components: &[String],
) -> Result<ResolvedCheckpoint> {
    require_v2_header(ckpt.header())?;
    let requested: Vec<&str> = components
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    if prefer_llm && !requested.is_empty() {
        return match resolve_llm_within(ckpt, &requested) {
            LlmResolveOutcome::Matched(res) => Ok(res),
            LlmResolveOutcome::ValidationError(err) => Err(err),
            LlmResolveOutcome::NotLlm => resolve_v2_within(ckpt.header(), &requested),
        };
    }

    match resolve_v2_within(ckpt.header(), &requested) {
        Ok(res) => return Ok(res),
        Err(Error::UnsupportedArchitecture(_)) => {}
        Err(err) => return Err(err),
    }
    match resolve_llm_within(ckpt, &requested) {
        LlmResolveOutcome::Matched(res) => Ok(res),
        LlmResolveOutcome::ValidationError(err) => Err(err),
        LlmResolveOutcome::NotLlm => resolve_v2_within(ckpt.header(), &requested),
    }
}

/// Identify any migrated Strassen model (DiT, vision, OR generative native LLM/VLM) from an opened
/// `cozytensors/2` [`tensorfs::store::Checkpoint`], validating headers upfront before GPU work
/// with real user-facing error reasons.
pub fn resolve_checkpoint_for_ckpt(ckpt: &tensorfs::store::Checkpoint) -> Result<ResolvedCheckpoint> {
    resolve_checkpoint_for_binding(ckpt, false, &[])
}

/// Load a `cozytensors/2` header file or folder on disk and inspect its model weight geometry
/// and recommended `varena` lookahead depth.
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
    let resolved = resolve_checkpoint(header)?;
    inspect_v2_header(
        header,
        resolved.family(),
        resolved.variant_name(),
        resolved.component_name(),
        vram_budget_bytes,
        geom,
        steps,
        turbo,
        target_arch,
    )
}

// ============================================================================
// Unified Host Warm Session, Progress, VRAM Relief, & Staged Media Adapters
// ============================================================================

/// Resident warm GPU session wrapping [`HostAuthorSession`] inside `ConstructionWarmCache`.
///
/// Field declaration order is safety-critical: `native_te_cache` drops BEFORE `host` (which
/// unregisters its `varena` reclaim hook and tears down `AuthorSession` while its CUDA `Engine`
/// context is still live).
pub struct WarmEntrypointSession {
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    native_te_cache: SharedNativeTeCache,
    host: HostAuthorSession,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    active_adapters: Vec<WarmAdapterKey>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) active_loras: Arc<LoraSet>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    custom_adapter_fingerprint: Option<Vec<String>>,
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    custom_adapter_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
}

impl WarmEntrypointSession {
    pub fn new(host: HostAuthorSession) -> Self {
        Self {
            native_te_cache: SharedNativeTeCache::new(),
            host,
            active_adapters: Vec::new(),
            active_loras: LoraSet::empty_arc(),
            custom_adapter_fingerprint: None,
            custom_adapter_resources: BTreeMap::new(),
        }
    }

    pub fn host_mut(&mut self) -> &mut HostAuthorSession {
        &mut self.host
    }

    /// Merges a package's own adapters for a request into the weights, and keeps them for the next one. `caller`: the caller's among them.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn hold_adapters(&mut self, resolved: strassen_model::ResolvedRequestAdapters, caller: Vec<WarmAdapterKey>) -> strassen_model::Result<()> {
        self.host.sync_loras(&resolved.loras)?;
        self.active_adapters = caller;
        self.custom_adapter_fingerprint = Some(resolved.fingerprint);
        self.active_loras = resolved.loras;
        self.custom_adapter_resources = resolved.resources;
        Ok(())
    }

    /// Reads the LoRAs in `slots` and merges them into the weights. None if it holds them already, else whether one brings PDD heads.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn hold_loras(&mut self, label: &str, slots: &[(String, Arc<tensorfs::store::Checkpoint>, f32)], default_slot: &str) -> Result<Option<bool>> {
        let wanted = crate::lora_slots::transformer_adapter_keys(slots);
        if self.active_adapters == wanted {
            return Ok(None);
        }
        self.let_go_of_adapters().map_err(model_error_to_strassen)?;
        let (loras, pdd) = crate::lora_slots::load_model_adapter_bundle(label, slots, self.host.store().as_ref(), default_slot)?;
        let heads = (strassen_model::PDD_SLOT, "pdd_head", pdd.as_ref().map(|(heads, _)| heads));
        let config = (strassen_model::PDD_SLOT, pdd.as_ref().map(|(_, config)| config.clone()));
        self.host.sync_loras_with_dim0_slices(&loras, Some(heads), Some(config)).map_err(model_error_to_strassen)?;
        self.active_adapters = wanted;
        self.active_loras = loras;
        Ok(Some(pdd.is_some()))
    }

    /// Lets go of the last request's adapters before others are read: both at once can be more than the computer's RAM (cr-704).
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn let_go_of_adapters(&mut self) -> strassen_model::Result<()> {
        if self.active_adapters.is_empty() && self.custom_adapter_fingerprint.is_none() {
            return Ok(());
        }
        self.active_adapters.clear();
        self.custom_adapter_fingerprint = None;
        self.custom_adapter_resources.clear();
        self.active_loras = LoraSet::empty_arc();
        let (heads, config) = ((strassen_model::PDD_SLOT, "pdd_head", None), (strassen_model::PDD_SLOT, None));
        self.host.sync_loras_with_dim0_slices(&self.active_loras, Some(heads), Some(config)).map(drop)
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        vec![Arc::clone(self.host.engine())]
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn supports_host_ram_demotion(&self) -> bool {
        self.host.engine().is_cuda()
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn release_scratch(&mut self) {
        self.host.release_scratch();
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn demote(&mut self) {
        self.native_te_cache.clear();
        self.host.demote();
    }

    #[cfg_attr(
        not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))),
        allow(dead_code)
    )]
    pub(crate) fn has_mapped_gpu_weights(&self) -> Option<bool> {
        Some(self.host.has_mapped_gpu_weights())
    }

    /// Whether it keeps anything in the computer's RAM besides the GPU.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn keeps_host_ram(&self) -> bool {
        self.host.keeps_host_ram()
    }

    /// Resident GPU weight bytes this session's `LiveExecBackend` holds on `dev`.
    #[cfg_attr(
        not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))),
        allow(dead_code)
    )]
    pub(crate) fn resident_weight_vram_bytes(&self, dev: i32) -> u64 {
        let eng = self.host.engine();
        if eng.device_ordinal() != dev {
            return 0;
        }
        self.host.resident_pinned_bytes()
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn take_vram_telemetry(
        &mut self,
        request_id: &str,
    ) -> Option<(strassen_model::RequestVramTelemetry, Option<u64>)> {
        self.host.take_vram_telemetry_for_request(request_id)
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

/// Live IPC [`RunProgressSink`] translating `#[entrypoint]` / `req.sample` step & stage events
/// into 1-based `gpu-worker` progress frames while keeping `wants_previews() == false`.
pub struct IpcRunProgressSink<'a> {
    request_id: String,
    writer: &'a mut (dyn Write + Send),
    cancel: Arc<AtomicBool>,
    stage: String,
    global_step: u64,
    last_at: Instant,
    io_error: Option<std::io::Error>,
    previews_enabled: bool,
    signs: u64,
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
            signs: 0,
        }
    }

    /// Its last word is out.
    fn on_text_end(&mut self, output: &str) {
        if self.cancel.load(Ordering::Acquire) || self.io_error.is_some() {
            return;
        }
        self.io_error = send_text_end(&mut self.writer, &self.request_id, output).err();
    }

    pub fn take_io_error(&mut self) -> Option<std::io::Error> {
        self.io_error.take()
    }

    /// `unit` is empty for steps (`Frame::unit`); `phase` marks those a run can pause after.
    fn report(&mut self, done: usize, total: usize, unit: &str, phase: Option<executor_api::StagePhase>) {
        if self.cancel.load(Ordering::Acquire) || self.io_error.is_some() {
            return;
        }
        let elapsed_ms = self.last_at.elapsed().as_secs_f64() * 1000.0;
        self.last_at = Instant::now();
        self.global_step = self.global_step.saturating_add(1);
        let one_based_done = (done as u64).max(1);
        let one_based_total = (total as u64).max(one_based_done);
        if let Err(err) = send_progress_frame(
            &mut self.writer,
            &self.request_id,
            &self.stage,
            phase,
            one_based_done,
            one_based_total,
            unit,
            elapsed_ms,
            self.global_step,
        ) {
            self.cancel.store(true, Ordering::Release);
            self.io_error = Some(err);
        }
    }
}

impl RunProgressSink for IpcRunProgressSink<'_> {
    fn on_stage(&mut self, stage: &str) {
        self.on_stage_with_phase(stage, None);
    }

    fn on_stage_with_phase(&mut self, stage: &str, phase: Option<&str>) {
        tracing::info!(stage, heap_mib = platform::heap::held() >> 20, "what the run holds in RAM as a stage begins, pinned memory aside");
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
        self.report(step, total, "", None);
    }

    fn on_step(&mut self, step: usize, total: usize) {
        self.report(step, total, "", Some(executor_api::StagePhase::Denoise));
    }

    fn on_count(&mut self, done: usize, total: usize, unit: &str) {
        self.report(done, total, unit, None);
    }

    fn on_sign(&mut self) {
        if self.cancel.load(Ordering::Acquire) || self.io_error.is_some() {
            return;
        }
        self.signs += 1;
        if let Err(err) = send_sign_frame(&mut self.writer, &self.request_id, self.signs) {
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

    fn on_committed_text_delta(
        &mut self,
        output: &str,
        index: u32,
        part_index: u32,
        part_kind: &str,
        sequence: u64,
        byte_offset: u64,
        delta: &str,
    ) {
        if delta.is_empty() || self.cancel.load(Ordering::Acquire) || self.io_error.is_some() {
            return;
        }
        if let Err(err) = send_committed_text_delta(
            &mut self.writer,
            &self.request_id,
            output,
            index,
            part_index,
            part_kind,
            sequence,
            byte_offset,
            delta,
        ) {
            self.cancel.store(true, Ordering::Release);
            self.io_error = Some(err);
        }
    }

    fn wants_previews(&self) -> bool {
        self.previews_enabled
    }
}

/// Host [`VramReliever`] adapter forwarding pre-decode / OOM VRAM relief through
/// `gpu_worker::gpu_residency` while evicting cached fallback native TE weights when VRAM is tight.
struct HostVramReliever<'a> {
    native_te_cache: Option<&'a SharedNativeTeCache>,
}

impl VramReliever for HostVramReliever<'_> {
    fn release_ephemera(&self, engine: &Engine) {
        crate::gpu_residency::release_engine_ephemera_only(engine);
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
        crate::gpu_residency::reclaim_vram_for_vae_decode(engine, min_free_bytes, force_aggressive);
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

/// Convert Engine's `Invoke.inputs` staged allowlist into [`cozy_plugin_spec::StagedInputs`].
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

/// Prepared invocation state stored between `PrepareRequest` and `Invoke` for a registered
/// `#[entrypoint]` package.
pub struct PreparedPluginCall {
    pub plugin_id: &'static str,
    pub entrypoint: String,
    /// Live decoded typed input carried from `PrepareRequest` -> `Invoke` so staged resolution
    /// mutates `ModelInputs` in-place with ZERO JSON re-parsing (`cr-455`).
    pub boundary_state: PreparedBoundaryState,
    pub prepare_meta: PluginPrepareMeta,
    pub hints: EntrypointPrepareHints,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    pub adjustments: Vec<Value>,
    pub features: BTreeMap<String, Value>,
    pub geometry: Option<DenoiseGeometry>,
}

pub(crate) fn model_error_to_strassen(err: ModelError) -> Error {
    match err {
        ModelError::Cancelled => Error::Cancelled,
        ModelError::Paused {
            next_step,
            total_steps,
            ..
        } => Error::Config(format!(
            "unhandled step-boundary pause at step {next_step}/{total_steps}"
        )),
        ModelError::Strassen(inner) => inner,
        ModelError::Weights(msg) => Error::Weights(msg),
        ModelError::TextEncoder(msg) => Error::TextEncoder(msg),
        ModelError::LlmUnavailable(err) => {
            Error::TextEncoder(format!("{}: {err}", cozy_plugin_spec::LlmUnavailable::CODE))
        }
        ModelError::Media(err) => Error::Media(err.to_string()),
        ModelError::Schema(err) => Error::Config(err.to_string()),
        ModelError::OracleMismatch(msg)
        | ModelError::InvalidInput(msg)
        | ModelError::Execution(msg) => Error::Config(msg),
    }
}

/// Pure `#[entrypoint]` runtime host dispatching registered [`TypedEntrypointPackage`]s directly
/// through [`HostAuthorSession::run_entrypoint`] + [`OperationRegistry`].
#[derive(Debug, Default)]
pub struct PluginHost {
    registry: PluginRegistry,
}

impl PluginHost {
    pub fn new(registry: PluginRegistry) -> Self {
        Self { registry }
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

    /// Resolve a registered package by canonical ID, family slug, short name, or alias.
    pub fn resolve(&self, id_or_family: &str) -> Option<Arc<TypedEntrypointPackage>> {
        self.registry.resolve(id_or_family).cloned()
    }

    /// Parse, validate, and prepare a wire request during `PrepareRequest` for a registered
    /// `#[entrypoint]` package.
    pub fn prepare_request(
        &self,
        id_or_family: &str,
        entrypoint: &str,
        payload: &Value,
        meta: &HostPrepareMeta<'_>,
    ) -> std::result::Result<PreparedPluginCall, String> {
        let pkg = self.registry.resolve_for_application(id_or_family, meta.application).ok_or_else(|| {
            if self.registry.is_known_unmigrated(id_or_family) {
                format!(
                    "model_unmigrated: `{id_or_family}` has not yet been migrated onto #[entrypoint] + req.sample"
                )
            } else {
                format!("no #[entrypoint] package registered for `{id_or_family}`")
            }
        })?;
        let spec = pkg.spec();

        let normalized = if payload.is_null() {
            serde_json::json!({})
        } else {
            payload.clone()
        };
        let obj = normalized
            .as_object()
            .ok_or_else(|| format!("request payload for `{}` must be a JSON object", spec.id))?;

        let effective_entrypoint = pkg
            .resolve_entrypoint_alias(meta.application, entrypoint, &normalized)
            .unwrap_or(entrypoint);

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
        let ep_fields = pkg
            .wire_fields_for_entrypoint(ep_lookup)
            .or_else(|| spec.entrypoint(ep_lookup).map(|ep| ep.fields))
            .or_else(|| {
                pkg.companion_specs()
                    .iter()
                    .find_map(|cs| cs.entrypoint(ep_lookup).map(|ep| ep.fields))
            });
        let ep_declares = |name: &str| {
            ep_fields.is_some_and(|fields| {
                fields
                    .iter()
                    .any(|f| f.name == name || f.aliases.contains(&name))
            })
        };
        // Owner decision (2026-12-22 / cr-455): refuse retired universal/package fields loudly
        // before any host-envelope stripping, and validate host-consumed `lora_mode`.
        for (key, value) in obj {
            let lower = key.to_ascii_lowercase();
            if !ep_declares(key)
                && let Some(reason) = api::calcifer::tool::retired_option_reason(spec.id, &lower)
            {
                let remedy = api::calcifer::tool::retired_option_remedy(&lower);
                return Err(format!("option_retired: {reason} {remedy}"));
            }
            if key == "lora_mode" && !ep_declares("lora_mode") && !value.is_null() {
                api::calcifer::tool::validate_lora_mode_value(value)?;
            }
        }
        if ep_declares("lora_mode") {
            consumed_host_fields.push("lora_mode");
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
            // Strip an explicitly-null `edit_frame` when the entrypoint does not declare it, while
            // letting any non-null undeclared `edit_frame` reach strict schema validation and fail fast.
            if !ep_declares("edit_frame") && map.get("edit_frame").is_some_and(Value::is_null) {
                map.remove("edit_frame");
            }
        }

        let prepare_meta = PluginPrepareMeta {
            application: meta.application.to_owned(),
            variant_name: meta.variant_name.to_owned(),
            block_count: meta.block_count,
            residency_mode: meta.residency_mode.clone(),
            single_image_output: matches!(meta.output_schema, Some(OutputSchema::Single(_))),
            encode_only: meta.encode_only,
            profile: crate::pinned_profile(obj)?,
        };
        let (boundary_state, mut hints) = pkg
            .begin_prepare(effective_entrypoint, sanitized, &prepare_meta)
            .map_err(|e| e.to_string())?;
        let (profile, attention_backend) =
            crate::parse_inference_profile_and_attention_with_default(obj, hints.default_profile)?;
        if pkg.workload() == Some(ModelWorkload::ImageDit) {
            strassen_model::diffusion::validate_dit_pin(spec.title, profile, attention_backend)
                .map_err(|e| e.to_string())?;
        }
        let mut features = hints.features.clone();
        features.insert("profile".into(), Value::from(profile.as_str()));
        if let Some(backend) = attention_backend {
            features.insert("attention_backend".into(), Value::from(backend.as_str()));
        }
        let geometry = hints.geometry;
        adjustments.append(&mut hints.adjustments);

        Ok(PreparedPluginCall {
            plugin_id: spec.id,
            entrypoint: effective_entrypoint.to_owned(),
            boundary_state,
            prepare_meta,
            hints,
            profile,
            attention_backend,
            adjustments,
            features,
            geometry,
        })
    }

    /// Resolve staged media ONCE after `Invoke.inputs` arrive so BOTH VRAM admission
    /// (`call.geometry`) AND `#[entrypoint]` execution (`call.hints.prepared_resources`,
    /// `call.hints.staged_media`) read the exact same immutable resolved geometry with ZERO JSON
    /// re-parsing (`cr-455`)!
    pub fn resolve_prepared_inputs(
        &self,
        id_or_family: &str,
        call: &mut PreparedPluginCall,
        invoke_inputs: &BTreeMap<String, executor_api::InputFile>,
    ) -> std::result::Result<(), ResolvePreparedError> {
        let Some(pkg) = self.registry.resolve_for_application(id_or_family, &call.prepare_meta.application) else {
            return Err(ResolvePreparedError::TypeMismatch(format!(
                "model_unmigrated: no #[entrypoint] package registered for `{id_or_family}`"
            )));
        };
        let staged = staged_inputs_from_invoke(invoke_inputs);
        let res = pkg.resolve_staged_prepare(&mut call.boundary_state, &staged);
        let resolved_hints = match res {
            Ok(h) => h,
            Err(ModelError::Schema(SchemaError::UnresolvedStagedMedia { field, id, .. })) => {
                return Err(ResolvePreparedError::NotStaged(StagedInputError::new(
                    field, id,
                )));
            }
            Err(other) => return Err(ResolvePreparedError::TypeMismatch(other.to_string())),
        };
        call.geometry = resolved_hints.geometry;
        call.hints = resolved_hints;
        Ok(())
    }

    /// Execute a weightless / CPU-only `#[entrypoint]` package (such as a multi-child workflow
    /// orchestrator spawning typed GPU children through `Engine::calls`) on ANY build without
    /// requiring CUDA/Metal or bound checkpoints.
    pub(crate) fn execute_weightless(
        &self,
        id_or_family: &str,
        call: PreparedPluginCall,
        invoke_inputs: &BTreeMap<String, executor_api::InputFile>,
        spool_dir: Option<&Path>,
        run_ctx: &mut HostRunCtx<'_>,
    ) -> Result<AppOutputs> {
        let pkg = self.registry.resolve_for_application(id_or_family, &call.prepare_meta.application).ok_or_else(|| {
            Error::Config(format!(
                "model_unmigrated: no #[entrypoint] package registered for `{id_or_family}`"
            ))
        })?;
        let spec = pkg.spec();
        let engine = Engine::cpu(SmArch::Sm120);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&engine), store)
            .map_err(model_error_to_strassen)?;

        let weights = strassen_model::WeightSlots::new();
        let request_id = run_ctx.request_id().to_owned();
        let target_pkg = call.hints.target_package.unwrap_or(spec.id);
        let invoke_meta = strassen_model::InvokeMeta {
            variant_name: target_pkg.to_owned(),
            vram_cap_bytes: None,
            invoke_unbound: BTreeMap::new(),
            request_id: Some(request_id.clone()),
            authority_scope: run_ctx.authority_scope().map(str::to_owned),
            operation_package: Some(target_pkg.to_owned()),
            operation_name: Some(call.hints.canonical_entrypoint.clone()),
            resume_checkpoint: run_ctx.resume_checkpoint().cloned(),
        };
        let work_dir = run_ctx.create_optional_work_dir()?;
        let cancel_token = run_ctx.cancel_token();
        let child_dispatcher = run_ctx.child_dispatcher().cloned();
        let wait_permit = run_ctx.wait_permit().cloned();
        let yield_gate = crate::server::active_yield_gate(&request_id);
        let expected_hash = self
            .registry
            .operations()
            .get(target_pkg, &call.hints.canonical_entrypoint)
            .map(|r| r.schema_hash());

        let mut progress_sink = IpcRunProgressSink::new(
            &request_id,
            run_ctx.writer_mut(),
            Arc::clone(&cancel_token),
        );
        let fallback_te = strassen_model::NullTextEncoder;
        let staged = staged_inputs_from_invoke(invoke_inputs);
        let mut extra_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>> = BTreeMap::new();
        extra_resources.insert(
            strassen_model::STAGED_INPUTS_RESOURCE_KEY.to_owned(),
            Arc::new(staged),
        );
        if let Some(spool) = spool_dir {
            extra_resources.insert(
                strassen_model::SPOOL_DIR_RESOURCE_KEY.to_owned(),
                Arc::new(spool.to_path_buf()),
            );
        }
        let mut env = InvocationEnv::new(
            Arc::clone(&engine),
            &weights,
            &fallback_te,
            &mut progress_sink,
            yield_gate,
            Arc::clone(&cancel_token),
        )
        .with_policies(
            call.profile,
            call.attention_backend,
            strassen::adapter::QuantPolicy::auto(),
        )
        .with_invoke_meta(invoke_meta);
        if let Some(ref wd) = work_dir {
            env = env.with_work_dir(wd.path().to_path_buf());
        }
        if let Some(dispatcher) = child_dispatcher {
            env = env.with_child_dispatcher(dispatcher);
        }
        if let Some(permit) = wait_permit {
            env = env.with_wait_permit(permit);
        }

        let run_res = host.run_entrypoint_with_resources(
            &mut env,
            self.registry.operations(),
            target_pkg,
            &call.hints.canonical_entrypoint,
            expected_hash,
            &call.hints,
            Default::default(),
            &extra_resources,
        );
        drop(env);

        let io_err = progress_sink.take_io_error();
        if let Some(io_err) = io_err {
            return Err(Error::Io(io_err));
        }
        if cancel_token.load(Ordering::Acquire) || matches!(run_res, Err(ModelError::Cancelled)) {
            return Ok(AppOutputs::Cancelled { peak_vram_bytes: 0 });
        }
        if let Err(ModelError::Paused {
            state,
            next_step,
            total_steps,
        }) = run_res
        {
            return Ok(AppOutputs::Paused {
                state,
                next_step: next_step as u32,
                total_steps: total_steps as u32,
                peak_vram_bytes: 0,
            });
        }
        match run_res {
            Ok(mut outcome) => {
                for w in std::mem::take(&mut outcome.meta.warnings) {
                    run_ctx.warn(w);
                }
                convert_entrypoint_output(
                    outcome.value,
                    outcome.emitted_images,
                    outcome.emitted_videos,
                    outcome.emitted_sidecars,
                    outcome.meta,
                    outcome.peak_vram_bytes,
                    false,
                )
            }
            Err(err) => Err(model_error_to_strassen(err)),
        }
    }

    /// Execute a prepared `#[entrypoint]` package end-to-end on the live runtime host:
    /// declarative slot mounting, warm [`HostAuthorSession`] reuse, atomic adapter/DoRA hot-swap,
    /// policy validation (`S4`), independent attention precision, native on-device TE, 1-based IPC
    /// progress, cooperative cancellation preserving warm weights, RAII artifact cleanup (`S3`),
    /// high-water peak VRAM (`S5`), and spool output conversion.
    pub(crate) fn execute_prepared(
        &self,
        id_or_family: &str,
        bind: &AppBinding<'_>,
        warm_cache: &ConstructionWarmCache,
        call: PreparedPluginCall,
        load_ctx: &LoadCtx<'_>,
        run_ctx: &mut HostRunCtx<'_>,
    ) -> Result<AppOutputs> {
        let pkg = self.registry.resolve_for_application(id_or_family, &call.prepare_meta.application).ok_or_else(|| {
            Error::Config(format!(
                "model_unmigrated: no #[entrypoint] package registered for `{id_or_family}`"
            ))
        })?;
        let spec = pkg.spec();

        let turbo = call.hints.turbo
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

        let plugin_companions: Vec<(&str, &str, Arc<tensorfs::store::Checkpoint>)> = pkg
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
                    .find_map(|s| {
                        bind.active_bound_slots()
                            .find(|bs| {
                                crate::host_binding::slot_leaf_name(bs.name) == *s
                                    || bs.checkpoint.header().component(s).is_some()
                            })
                            .map(|bs| Arc::clone(&bs.checkpoint))
                    })
                    .or_else(|| {
                        bind.active_bound_slots()
                            .find(|bs| {
                                bs.checkpoint
                                    .header()
                                    .component(comp_spec.component_name)
                                    .is_some()
                            })
                            .map(|bs| Arc::clone(&bs.checkpoint))
                    })?;
                Some((
                    comp_spec.slot_name,
                    comp_spec.component_name,
                    ck,
                ))
            })
            .collect();

        let invoke_sources = bind.open_invoke_source_checkpoints()?;
        let session_key_tags = call.hints.session_key_tags.clone();

        let mut load_weights = strassen_model::WeightSlots::new();
        insert_primary_binding_weights(&mut load_weights, bind, &active_dit, turbo);
        if let Some(ref vae_ckpt) = vae_source {
            let vae_comp = if vae_ckpt.header().component("vae").is_some() {
                "vae"
            } else if vae_ckpt.header().component("video_vae").is_some() {
                "video_vae"
            } else {
                "vae_decoder"
            };
            load_weights.insert_checkpoint(
                "vae",
                Arc::clone(vae_ckpt),
                Some(vae_comp.to_owned()),
            );
        }
        for (slot_name, comp_name, ck) in &plugin_companions {
            load_weights.insert_checkpoint(
                *slot_name,
                Arc::clone(ck),
                Some((*comp_name).to_owned()),
            );
        }
        populate_bound_slots_and_tokenizers(&mut load_weights, bind, &active_dit);
        for (slot_name, ck) in &invoke_sources {
            load_weights.insert_checkpoint(format!("invoke_source.{slot_name}"), Arc::clone(ck), None);
            if !RESERVED_PRIMARY_SLOTS.contains(&slot_name.as_str())
                && load_weights.checkpoint(slot_name).is_none()
            {
                load_weights.insert_checkpoint(slot_name.clone(), Arc::clone(ck), None);
            }
        }
        load_weights.insert_resource(
            strassen_model::QUANT_POLICY_RESOURCE_KEY,
            Arc::new(load_ctx.quant_policy.clone()),
        );
        load_weights.insert_resource(
            strassen_model::VRAM_BUDGET_BYTES_RESOURCE_KEY,
            Arc::new(load_ctx.vram_budget_bytes),
        );
        load_weights.insert_resource(
            strassen_model::VARIANT_NAME_RESOURCE_KEY,
            Arc::new(bind.variant_name.to_owned()),
        );
        load_weights.insert_resource(
            strassen_model::INVOKE_UNBOUND_RESOURCE_KEY,
            Arc::new(bind.invoke_unbound.clone()),
        );
        load_weights.insert_resource(strassen_model::INVOKE_STRENGTHS_RESOURCE_KEY, Arc::new(bind.invoke_strengths.clone()));
        let lora_activations = crate::lora_slots::at_strengths_asked(&call.hints.lora_activations, bind.invoke_strengths);
        if let Some(cap) = load_ctx.effective_live_vram_cap() {
            load_weights.insert_resource(
                strassen_model::VRAM_CAP_BYTES_RESOURCE_KEY,
                Arc::new(cap),
            );
        }
        for (tag_k, tag_v) in &session_key_tags {
            load_weights.insert_resource(format!("session_tag:{tag_k}"), Arc::new(tag_v.clone()));
        }

        pkg.validate_before_load(&call.hints, &load_weights)
            .map_err(model_error_to_strassen)?;

        let Some(mount_plan) = pkg
            .build_mount_plan(&load_weights, &call.hints)
            .map_err(model_error_to_strassen)?
        else {
            let empty_inputs = BTreeMap::new();
            return self.execute_weightless(id_or_family, call, &empty_inputs, None, run_ctx);
        };

        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            let target_pkg = call.hints.target_package.unwrap_or(spec.id);
            let primary_lane = mount_plan
                .primary_quant_slot
                .as_ref()
                .and_then(|(slot, comp_hint)| {
                    let ck = load_weights
                        .checkpoint(slot)
                        .or_else(|| load_weights.checkpoint("transformer"))?;
                    let comp = comp_hint
                        .as_deref()
                        .and_then(|c| ck.header().component(c))
                        .or_else(|| ck.header().component("transformer"))
                        .or_else(|| ck.components().first())?;
                    Some(detect_component_quant_lane(comp))
                })
                .unwrap_or(QuantLane::Bf16);
            let supported_policies = SupportedPolicies::for_native_checkpoint_lane(
                pkg.workload().unwrap_or(ModelWorkload::ImageDit),
                primary_lane,
            );
            if !mount_plan.concurrent_llm_worker {
                validate_quant_policy(&load_ctx.quant_policy, spec.title, &supported_policies)
                    .map_err(model_error_to_strassen)?;
            }

            let mut warm_key = if let Some(ref spec_key) = mount_plan.warm_key {
                let primary_sha = spec_key
                    .primary_sha
                    .as_deref()
                    .unwrap_or(active_dit.base_sha256());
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
                    Some(src) if src.component("vae").is_ok() => {
                        SharedComponentKey::from_checkpoint_component(load_ctx.device, src, "vae")
                            .warm_key_tag()
                    }
                    Some(src) => src.base_sha256().to_owned(),
                    None => String::new(),
                };
                let mut key = WarmRunnerKey::new(
                    bind.family,
                    load_ctx.device,
                    active_dit.base_sha256(),
                    &vae_warm_tag,
                    load_ctx.quant_policy.clone(),
                )
                .with_flag("variant", bind.variant_name);
                let mut companion_keys: Vec<(String, String)> = Vec::new();
                for (slot_name, ck) in bind.active_slots() {
                    let leaf = slot_name.rsplit('.').next().unwrap_or(slot_name);
                    let force_base_companion = matches!(
                        leaf,
                        "text_encoder" | "text_encoder_2" | "flash"
                    ) || ck.header().component("text_encoder").is_some()
                        || ck.header().component("text_encoder_2").is_some();
                    if Arc::ptr_eq(ck, &active_dit)
                        || ck.base_sha256() == active_dit.base_sha256()
                        || vae_source
                            .as_ref()
                            .is_some_and(|v| ck.base_sha256() == v.base_sha256())
                        || plugin_companions.iter().any(|(_, _, companion)| ck.base_sha256() == companion.base_sha256())
                        || matches!(leaf, "full" | "model")
                        || (!force_base_companion
                            && crate::server::is_optional_companion_slot(slot_name))
                        || crate::lora_slots::checkpoint_is_lora_only(ck)
                    {
                        continue;
                    }
                    companion_keys.push((slot_name.to_owned(), ck.base_sha256().to_owned()));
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
            // One with a slot of its own is mounted onto the loaded model when a request brings it. Another needs a model of its own.
            for (slot_name, _, ck) in &plugin_companions {
                if !mount_plan.slots.iter().any(|slot| slot.slot_name == *slot_name) {
                    warm_key = warm_key.with_companion(*slot_name, ck.base_sha256());
                }
            }

            if mount_plan.concurrent_llm_worker {
                static NEXT_LLM_WORKER_REQ_ID: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                let worker = warm_cache.get_or_open_shared(
                    warm_key,
                    |r| match r {
                        WarmRunner::LlmWorker(w) => Some(Arc::clone(w)),
                        WarmRunner::Entrypoint(_) => None,
                    },
                    WarmRunner::LlmWorker,
                    |ev_dev| {
                        let _ = crate::gpu_residency::reclaim_after_eviction(ev_dev);
                    },
                    || -> Result<Arc<strassen_model::WorkerLlmHost>> {
                        let engine = build_plugin_engine(
                            load_ctx.device,
                            load_ctx.sidecar_path,
                            load_ctx.effective_live_vram_cap(),
                        )?;
                        let host = strassen_model::WorkerLlmHost::open_for_plan(
                            engine,
                            &load_weights,
                            &mount_plan,
                        )
                        .map_err(model_error_to_strassen)?;
                        Ok(Arc::new(host))
                    },
                )?;
                if warm_cache.applied_vram_cap().is_none() {
                    warm_cache.set_applied_vram_cap(load_ctx.effective_live_vram_cap());
                }
                if let Some(ctrl) = load_ctx.vram_cap_controller.clone().or_else(|| {
                    crate::server::active_yield_gate(run_ctx.request_id())
                        .and_then(|g| g.vram_cap_controller())
                }) {
                    worker.set_vram_cap_controller(Some(ctrl));
                }

                let lora_slots = crate::lora_slots::extract_plugin_lora_slots(
                    &active_dit,
                    bind.active_slots()
                        .chain(invoke_sources.iter().map(|(k, ck)| (k.as_str(), ck)))
                        .filter(|(k, _)| !pkg.is_excluded_adapter_slot(k)),
                    &lora_activations,
                );
                let active_loras = if lora_slots.is_empty() {
                    LoraSet::empty_arc()
                } else {
                    crate::lora_slots::load_model_lora_set(spec.title, &lora_slots)?
                };
                let request_id = run_ctx.request_id().to_owned();
                let cancel_token = run_ctx.cancel_token();
                let authority_scope = run_ctx.authority_scope().map(str::to_owned);
                let is_follower = run_ctx
                    .process_group()
                    .is_some_and(|pg| pg.is_distributed() && pg.rank() > 0);
                let expected_hash = self
                    .registry
                    .operations()
                    .get(target_pkg, &call.hints.canonical_entrypoint)
                    .map(|r| r.schema_hash());
                let text_output_field = call
                    .hints
                    .output_meta
                    .text_output_field
                    .clone()
                    .unwrap_or_else(|| "text".to_owned());
                let numeric_req_id =
                    NEXT_LLM_WORKER_REQ_ID.fetch_add(1, Ordering::Relaxed).max(1);
                let work_dir = run_ctx.create_optional_work_dir()?;
                let mut job = strassen_model::LlmWorkerJob::from_hints(
                    numeric_req_id,
                    target_pkg,
                    expected_hash,
                    Arc::clone(self.registry.operations_arc()),
                    &call.hints,
                    authority_scope,
                    Arc::clone(&cancel_token),
                    active_loras,
                );
                job.folder = work_dir.as_ref().map(|dir| dir.path().to_path_buf());

                let mut progress_sink = IpcRunProgressSink::new(
                    &request_id,
                    run_ctx.writer_mut(),
                    Arc::clone(&cancel_token),
                );
                let mut answering = false;
                let stream_res = worker.submit_and_stream(job, |heard| {
                    let delta = match heard {
                        strassen_model::Heard::Words(delta) => delta,
                        strassen_model::Heard::Sign => return progress_sink.on_sign(),
                    };
                    let (part_kind, chunk) = match &delta.part {
                        strassen::llm::prelude::Part::Text(s) => ("text", s.as_str()),
                        strassen::llm::prelude::Part::Thinking(s) => ("thinking", s.as_str()),
                        strassen::llm::prelude::Part::ToolCall { .. } => return,
                    };
                    if chunk.is_empty() {
                        return;
                    }
                    // The worker says no stages. With the first word of its answer the model is loaded and has read what it was asked.
                    if part_kind == "text" && !std::mem::replace(&mut answering, true) {
                        progress_sink.on_stage("answering");
                    }
                    let index = if text_output_field == "texts" {
                        (delta.item as u32).saturating_add(1)
                    } else {
                        0
                    };
                    progress_sink.on_committed_text_delta(
                        &text_output_field,
                        index,
                        delta.part_index as u32,
                        part_kind,
                        delta.seq,
                        delta.byte_offset as u64,
                        chunk,
                    );
                });
                if stream_res.is_ok() {
                    progress_sink.on_text_end(&text_output_field);
                }
                let io_err = progress_sink.take_io_error();
                if let Some(io_err) = io_err {
                    return Err(Error::Io(io_err));
                }
                if cancel_token.load(Ordering::Acquire)
                    || matches!(stream_res, Err(ModelError::Cancelled))
                {
                    return Ok(AppOutputs::Cancelled {
                        peak_vram_bytes: worker
                            .engine()
                            .mem_info()
                            .map_or(0, |(used, _)| used),
                    });
                }
                return match stream_res {
                    Ok(outcome) => {
                        let mut meta = call.hints.output_meta.clone();
                        for (k, v) in outcome.output_meta {
                            meta.extra_doc_fields.insert(k, v);
                        }
                        outcome.warnings.into_iter().for_each(|w| run_ctx.warn(w));
                        let st = &outcome.llm_stats;
                        meta.extra_doc_fields.insert(
                            "timing".into(),
                            serde_json::json!({
                                "prefill_ms": st.last_prefill_us as f64 / 1000.0,
                                "decode_ms": st.last_decode_us as f64 / 1000.0,
                                "ttft_ms": st.last_ttft_us as f64 / 1000.0,
                                "first_visible_delta_ms": st.last_first_visible_text_us as f64 / 1000.0,
                                "prefill_tokens": st.last_prefill_tokens,
                                "decode_steps": st.last_decode_steps,
                                "prefix_cache_hits": st.prefix_cache_hits,
                                "prefix_cache_misses": st.prefix_cache_misses,
                                "pinned_uploaded_bytes": outcome.pinned_uploaded_bytes_delta,
                                "pinned_weights_evicted": outcome.pinned_weights_evicted_delta,
                                "resident_pinned_bytes": outcome.resident_pinned_bytes,
                                "cuda_graph_captures": outcome.cuda_graph_captures_delta,
                                "cuda_graph_replays": outcome.cuda_graph_replays_delta,
                                "kv_grows": st.kv_grows,
                                "cow_kv_writes": st.cow_kv_writes,
                                "in_place_kv_writes": st.in_place_kv_writes,
                            }),
                        );
                        convert_entrypoint_output(
                            outcome.raw_output,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            meta,
                            outcome.peak_vram_bytes,
                            is_follower,
                        )
                    }
                    Err(err) => {
                        let mapped = model_error_to_strassen(err);
                        if is_sticky_device_fault_error(&mapped) {
                            let _ = warm_cache.clear();
                        } else if mapped.is_oom() {
                            worker.release_scratch();
                        }
                        Err(mapped)
                    }
                };
            }

            let mut lease = warm_cache.acquire_typed_lease(
                warm_key,
                |r| match r {
                    WarmRunner::Entrypoint(s) => Ok(*s),
                    other => Err(other),
                },
                |runner| WarmRunner::Entrypoint(Box::new(runner)),
                |ev_dev| {
                    let _ = crate::gpu_residency::reclaim_after_eviction(ev_dev);
                },
                || -> Result<WarmEntrypointSession> {
                    let engine = build_plugin_engine(
                        load_ctx.device,
                        load_ctx.sidecar_path,
                        load_ctx.effective_live_vram_cap(),
                    )?;
                    let store = Arc::new(CheckpointWeightStore::new());
                    let mut host =
                        HostAuthorSession::open_for_session(engine, &load_weights, store)
                            .map_err(model_error_to_strassen)?;
                    if let Some(ctrl) = load_ctx.vram_cap_controller.clone() {
                        host.set_vram_cap_controller(Some(ctrl));
                    }
                    Ok(WarmEntrypointSession::new(host))
                },
            )?;
            if let Some(ctrl) = load_ctx.vram_cap_controller.clone() {
                lease.host_mut().set_vram_cap_controller(Some(ctrl));
                let _ = lease.host_mut().apply_pending_live_vram_cap();
            }
            if let Err(err) = lease.host.mount_plan(&load_weights, &mount_plan) {
                lease.discard();
                return Err(model_error_to_strassen(err));
            }

            // Populate per-invoke adapter metadata & hot-swap LoRAs/DoRAs on the warm session
            // without reloading base weights.
            let mut run_weights = load_weights;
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
                    .filter(|(k, _)| !pkg.is_excluded_adapter_slot(k)),
                &lora_activations,
            );
            let active_lora_slot_names: Vec<String> =
                lora_slots.iter().map(|(name, _, _)| name.clone()).collect();
            run_weights.insert_resource(
                strassen_model::ACTIVE_LORA_SLOTS_RESOURCE_KEY,
                Arc::new(active_lora_slot_names),
            );

            if let Some(resolve_custom) = pkg.resolve_request_adapters() {
                let t_swap = Instant::now();
                let store = Arc::clone(lease.host.store());
                let (caller_held, fingerprint) = (lease.active_adapters.clone(), lease.custom_adapter_fingerprint.clone());
                let mut gone = Ok(());
                let mut let_go = || gone = lease.let_go_of_adapters();
                let resolved = crate::lora_slots::request_adapters(
                    spec.title,
                    resolve_custom,
                    &call.hints,
                    &mount_plan,
                    &run_weights,
                    store.as_ref(),
                    &caller_held,
                    &mut strassen_model::HeldAdapters::new(fingerprint, &mut let_go),
                )?;
                gone.map_err(model_error_to_strassen)?;
                if let Some((resolved, caller)) = resolved {
                    lease.hold_adapters(resolved, caller).map_err(model_error_to_strassen)?;
                    let inv = lease.host.last_weight_invalidation();
                    tracing::info!(
                        package = spec.id,
                        invalidated_slots = ?inv.invalidated_slots,
                        invalidated_plans = inv.invalidated_plans,
                        evicted_pinned_weights = inv.evicted_pinned_weights,
                        evicted_pinned_bytes = inv.evicted_pinned_bytes,
                        retained_pinned_weights = inv.retained_pinned_weights,
                        retained_pinned_bytes = inv.retained_pinned_bytes,
                        swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                        "EntrypointHost updated custom request adapter stack on warm session"
                    );
                }
            } else {
                let t_swap = Instant::now();
                if let Some(has_pdd) = lease.hold_loras(spec.title, &lora_slots, &mount_plan.default_slot)? {
                    let inv = lease.host.last_weight_invalidation();
                    tracing::info!(
                        package = spec.id,
                        lora_slots = lora_slots.len(),
                        has_pdd,
                        invalidated_slots = ?inv.invalidated_slots,
                        invalidated_plans = inv.invalidated_plans,
                        evicted_pinned_weights = inv.evicted_pinned_weights,
                        evicted_pinned_bytes = inv.evicted_pinned_bytes,
                        retained_pinned_weights = inv.retained_pinned_weights,
                        retained_pinned_bytes = inv.retained_pinned_bytes,
                        swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0,
                        "EntrypointHost updated runtime LoraSet/DoRA/PDD atomically on warm session"
                    );
                }
            }

            // Re-drain any live ShrinkVram/ExpandVram that arrived during mount_plan or LoRA swap,
            // then propagate the freshest effective cap into `run_weights`, `NativeTeAdapter`, and
            // `InvokeMeta` so `run_request_configured` never sees a stale pre-shrink/pre-expand cap.
            if load_ctx.vram_cap_controller.is_some() {
                let _ = lease.host_mut().apply_pending_live_vram_cap();
            }
            let effective_vram_cap_bytes = load_ctx.effective_live_vram_cap();
            let primary_engine = Arc::clone(lease.host.engine());
            run_weights.insert_resource(
                strassen_model::VRAM_CAP_BYTES_RESOURCE_KEY,
                Arc::new(effective_vram_cap_bytes.unwrap_or(0)),
            );
            let effective_vram_budget_bytes = match effective_vram_cap_bytes {
                Some(cap) => {
                    let eng_budget = primary_engine.vram_budget_bytes();
                    if eng_budget > 0 {
                        eng_budget.min(cap)
                    } else {
                        cap
                    }
                }
                None => {
                    let eng_budget = primary_engine.vram_budget_bytes();
                    if eng_budget > 0 {
                        eng_budget
                    } else {
                        load_ctx.vram_budget_bytes
                    }
                }
            };
            run_weights.insert_resource(
                strassen_model::VRAM_BUDGET_BYTES_RESOURCE_KEY,
                Arc::new(effective_vram_budget_bytes),
            );
            let native_te_cache = lease.native_te_cache.clone();
            let bound_te_checkpoints: Vec<(&str, &Arc<tensorfs::store::Checkpoint>)> = bind
                .active_slots()
                .chain(invoke_sources.iter().map(|(k, ck)| (k.as_str(), ck)))
                .collect();
            let text_encoder = run_ctx.te_binding().cloned().map(|binding| {
                NativeTeAdapter::new(
                    Arc::clone(&primary_engine),
                    binding,
                    Some(&native_te_cache),
                    &bound_te_checkpoints,
                    spec.title,
                )
                .with_vram_cap_bytes(effective_vram_cap_bytes)
            });
            let vram_reliever = HostVramReliever {
                native_te_cache: Some(&native_te_cache),
            };
            let request_id = run_ctx.request_id().to_owned();
            let invoke_meta = strassen_model::InvokeMeta {
                variant_name: bind.variant_name.to_owned(),
                vram_cap_bytes: effective_vram_cap_bytes,
                invoke_unbound: bind.invoke_unbound.clone(),
                request_id: Some(request_id.clone()),
                authority_scope: run_ctx.authority_scope().map(str::to_owned),
                operation_package: Some(target_pkg.to_owned()),
                operation_name: Some(call.hints.canonical_entrypoint.clone()),
                resume_checkpoint: run_ctx.resume_checkpoint().cloned(),
            };
            let work_dir = run_ctx.create_optional_work_dir()?;
            let cancel_token = run_ctx.cancel_token();
            let active_pg = run_ctx.process_group().cloned();
            let is_follower = active_pg
                .as_ref()
                .is_some_and(|pg| pg.is_distributed() && pg.rank() > 0);
            let child_dispatcher = run_ctx.child_dispatcher().cloned();
            let wait_permit = run_ctx.wait_permit().cloned();
            let yield_gate = crate::server::active_yield_gate(&request_id);
            let op_pkg = call
                .hints
                .target_package
                .or_else(|| {
                    pkg.find_registration(&call.hints.canonical_entrypoint)
                        .map(|r| r.package)
                })
                .unwrap_or(target_pkg);
            let expected_hash = self
                .registry
                .operations()
                .get(op_pkg, &call.hints.canonical_entrypoint)
                .map(|r| r.schema_hash());

            let arch = primary_engine.arch();
            let mut policy = strassen::adapter::AttentionPolicy::from_table_for_lane(
                supported_policies.workload, call.profile, arch, primary_lane,
            );
            if let Some(pin) = call.attention_backend.filter(|b| *b != AttentionBackend::Auto) {
                policy = policy.with_validated_backend(pin, arch)?;
                if supported_policies.workload == ModelWorkload::ImageDit
                    && pin == AttentionBackend::Int8Mma
                {
                    // Match resolve_dit_attention_policy for an explicit dense INT8 pin.
                    policy.outlier_layers.clear();
                }
            }
            let dense_attention = strassen::prelude::DenseAttention::from_policy(policy);

            let mut run_warnings: Vec<Value> = Vec::new();
            let exec_outcome: Result<AppOutputs> = {
                let mut progress_sink = IpcRunProgressSink::new(
                    &request_id,
                    run_ctx.writer_mut(),
                    Arc::clone(&cancel_token),
                );
                primary_engine.bind_current_thread_context()?;
                let fallback_te = strassen_model::NullTextEncoder;
                let te_ref: &dyn TextEncoderService = match text_encoder.as_ref() {
                    Some(enc) => enc,
                    None => &fallback_te,
                };
                let active_loras = Arc::clone(&lease.active_loras);
                let vram_monitor = strassen_model::VramHighWaterMonitor::start(
                    Arc::clone(&primary_engine),
                    strassen_model::DEFAULT_VRAM_SAMPLING_INTERVAL_MS,
                );
                let mut env = InvocationEnv::new(
                    Arc::clone(&primary_engine),
                    &run_weights,
                    te_ref,
                    &mut progress_sink,
                    yield_gate,
                    Arc::clone(&cancel_token),
                )
                .with_vram_monitor(&vram_monitor)
                .with_loras(active_loras)
                .with_policies(
                    call.profile,
                    call.attention_backend,
                    load_ctx.quant_policy.clone(),
                )
                .with_vram_reliever(&vram_reliever)
                .with_invoke_meta(invoke_meta);
                if let Some(ref wd) = work_dir {
                    env = env.with_work_dir(wd.path().to_path_buf());
                }
                if let Some(pg) = active_pg {
                    env = env.with_ulysses(UlyssesContext::new(pg));
                }
                if let Some(dispatcher) = child_dispatcher {
                    env = env.with_child_dispatcher(dispatcher);
                }
                if let Some(permit) = wait_permit {
                    env = env.with_wait_permit(permit);
                }

                // Enforce full request policy validation BEFORE executing the entrypoint (`S4`).
                let extra_resources = lease.custom_adapter_resources.clone();
                let run_res =
                    validate_author_request_policy(&env, spec.title, &supported_policies)
                        .and_then(|()| {
                            lease.host.run_entrypoint_with_resources(
                                &mut env,
                                self.registry.operations(),
                                op_pkg,
                                &call.hints.canonical_entrypoint,
                                expected_hash,
                                &call.hints,
                                dense_attention,
                                &extra_resources,
                            )
                        });
                drop(env);

                let io_err = progress_sink.take_io_error();
                let cancelled = cancel_token.load(Ordering::Acquire)
                    || matches!(run_res, Err(ModelError::Cancelled));
                // Sample strictly from this invocation's `vram_monitor` (stopping its sampler
                // thread cleanly) so early cancel or policy refusal never leaks a prior request's
                // stale `peak_vram_bytes`.
                let fallback_peak_vram = vram_monitor
                    .finish(lease.host.resident_pinned_bytes(), None)
                    .peak_vram_bytes;

                if let Some(io_err) = io_err {
                    Err(Error::Io(io_err))
                } else if cancelled {
                    Ok(AppOutputs::Cancelled {
                        peak_vram_bytes: fallback_peak_vram,
                    })
                } else if let Err(ModelError::Paused {
                    state,
                    next_step,
                    total_steps,
                }) = run_res
                {
                    Ok(AppOutputs::Paused {
                        state,
                        next_step: next_step as u32,
                        total_steps: total_steps as u32,
                        peak_vram_bytes: fallback_peak_vram,
                    })
                } else {
                    match run_res {
                        Ok(mut outcome) => {
                            let callers: Vec<_> = lease
                                .active_loras
                                .adapters()
                                .iter()
                                .filter(|a| a.name.starts_with("caller:"))
                                .map(|a| {
                                    serde_json::json!({
                                        "name": a.name, "strength": a.strength, "targets": a.len(),
                                    })
                                })
                                .collect();
                            if !callers.is_empty() {
                                outcome
                                    .meta
                                    .extra_doc_fields
                                    .insert("caller_adapters".into(), Value::Array(callers));
                            }
                            run_warnings = std::mem::take(&mut outcome.meta.warnings);
                            run_warnings.extend(undeclared_outputs(spec, &call.entrypoint, &outcome.emitted_sidecars));
                            let peak = outcome
                                .meta
                                .peak_vram_bytes
                                .max(outcome.peak_vram_bytes)
                                .max(fallback_peak_vram);
                            convert_entrypoint_output(
                                outcome.value,
                                outcome.emitted_images,
                                outcome.emitted_videos,
                                outcome.emitted_sidecars,
                                outcome.meta,
                                peak,
                                is_follower,
                            )
                        }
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
            let _ = (warm_cache, load_ctx, run_ctx, mount_plan, plugin_companions);
            Err(Error::Unsupported(
                "GPU #[entrypoint] execution requires a CUDA or Metal build (`gpu-worker --features cuda`)"
                    .into(),
            ))
        }
    }

    /// Execute a registered `#[entrypoint]` directly against an already-built [`HostAuthorSession`]
    /// and [`InvocationEnv`] (used by standalone tests and offline harnesses).
    pub fn invoke_entrypoint(
        &self,
        host: &mut HostAuthorSession,
        id_or_alias: &str,
        entrypoint: &str,
        payload: Value,
        staged_inputs: Option<&PluginStagedInputs>,
        env: &mut InvocationEnv<'_>,
    ) -> std::result::Result<ExecOutcome<Value>, PluginHostError> {
        let pkg = self
            .registry
            .resolve(id_or_alias)
            .ok_or_else(|| PluginHostError::UnknownPlugin {
                query: id_or_alias.to_owned(),
            })?;
        let spec = pkg.spec();
        let meta = PluginPrepareMeta::default();
        let hints = pkg.prepare_invocation(entrypoint, payload, &meta, staged_inputs)?;
        let op_pkg = hints
            .target_package
            .or_else(|| {
                pkg.find_registration(&hints.canonical_entrypoint)
                    .map(|r| r.package)
            })
            .unwrap_or(spec.id);
        let expected_hash = self
            .registry
            .operations()
            .get(op_pkg, &hints.canonical_entrypoint)
            .map(|r| r.schema_hash());
        if expected_hash.is_none() {
            return Err(PluginHostError::UnsupportedEntrypoint {
                id: op_pkg.to_owned(),
                entrypoint: hints.canonical_entrypoint,
            });
        }
        Ok(host.run_entrypoint(
            env,
            self.registry.operations(),
            op_pkg,
            &hints.canonical_entrypoint,
            expected_hash,
            &hints,
            Default::default(),
        )?)
    }
}

const RESERVED_PRIMARY_SLOTS: &[&str] =
    &["transformer", "model", "primary", "vae", "unet"];

fn populate_bound_slots_and_tokenizers(
    load_weights: &mut strassen_model::WeightSlots,
    bind: &AppBinding<'_>,
    active_dit: &Arc<tensorfs::store::Checkpoint>,
) {
    // Generic single-loop slot + companion component + tokenizer population (`cl-1499`).
    // Pass 1: explicit bound slots and non-primary checkpoint components (so explicit
    // companion checkpoints always override bundled components inside `active_dit`).
    for bs in bind.active_bound_slots() {
        let slot_name = bs.name;
        let leaf = crate::host_binding::slot_leaf_name(slot_name);
        let slot_comp = bs.component.map(str::to_owned);
        if !RESERVED_PRIMARY_SLOTS.contains(&slot_name)
            && load_weights.checkpoint(slot_name).is_none()
        {
            load_weights.insert_checkpoint(
                slot_name,
                Arc::clone(&bs.checkpoint),
                slot_comp.clone(),
            );
        }
        if !RESERVED_PRIMARY_SLOTS.contains(&leaf) && load_weights.checkpoint(leaf).is_none() {
            load_weights.insert_checkpoint(leaf, Arc::clone(&bs.checkpoint), slot_comp);
        }
        if !Arc::ptr_eq(&bs.checkpoint, active_dit) {
            let is_lora_only = crate::lora_slots::checkpoint_is_lora_only(&bs.checkpoint);
            for comp in bs.checkpoint.header().components() {
                if !RESERVED_PRIMARY_SLOTS.contains(&comp.name.as_str())
                    && (!is_lora_only || comp.name != "lora")
                    && !bind.is_slot_leaf_unbound(&comp.name)
                    && load_weights.checkpoint(&comp.name).is_none()
                {
                    load_weights.insert_checkpoint(
                        comp.name.clone(),
                        Arc::clone(&bs.checkpoint),
                        Some(comp.name.clone()),
                    );
                }
            }
        }
    }
    // Pass 2: bundled non-primary components living inside `active_dit` (e.g. bundled
    // `audio_vae`, `text_connector`, `connectors`, `vocoder`, `tokenizer_2`), skipping any
    // component leaf explicitly unbound on this invoke (`bind.is_slot_leaf_unbound`).
    for comp in active_dit.header().components() {
        if !RESERVED_PRIMARY_SLOTS.contains(&comp.name.as_str())
            && !bind.is_slot_leaf_unbound(&comp.name)
            && load_weights.checkpoint(&comp.name).is_none()
        {
            load_weights.insert_checkpoint(
                comp.name.clone(),
                Arc::clone(active_dit),
                Some(comp.name.clone()),
            );
        }
    }
    // A tokenizer is the first one found in deterministic role priority order (`SlotRole::Primary` ->
    // `SlotRole::TextEncoder` -> others) rather than lexicographical `BTreeMap` slot-name order.
    let mut tok_slots: Vec<&crate::host_binding::BoundSlot<'_>> = bind
        .active_bound_slots()
        .filter(|bs| bs.tokenizers.is_some())
        .collect();
    tok_slots.sort_by_key(|bs| (bs.role.tokenizer_priority(), bs.name));
    let mut tokenizers: BTreeMap<&String, Vec<_>> = BTreeMap::new();
    for (tok_key, tok) in tok_slots.iter().filter_map(|bs| bs.tokenizers).flatten() {
        tokenizers.entry(tok_key).or_default().push(Arc::clone(tok));
    }
    for (tok_key, in_order) in tokenizers {
        load_weights.insert_resource(tok_key.clone(), Arc::new(in_order));
    }
}

fn insert_primary_binding_weights(
    load_weights: &mut strassen_model::WeightSlots,
    bind: &AppBinding<'_>,
    active_dit: &Arc<tensorfs::store::Checkpoint>,
    turbo: bool,
) {
    let active_model_comp = bind
        .active_primary_component(active_dit, turbo)
        .map(str::to_owned);
    let primary_comp = bind.primary_component.map(str::to_owned);
    load_weights.insert_checkpoint(
        "transformer",
        Arc::clone(active_dit),
        Some("transformer".to_owned()),
    );
    load_weights.insert_checkpoint("model", Arc::clone(active_dit), active_model_comp);
    load_weights.insert_checkpoint("primary", Arc::clone(&bind.primary_checkpoint), primary_comp);
}

/// A warning for each file beside the main output that `entrypoint`'s interface doesn't name: nothing that reads the
/// interface can keep it or pass it on.
fn undeclared_outputs(
    spec: &cozy_plugin_spec::ModelSpec,
    entrypoint: &str,
    emitted: &[EmittedSidecar],
) -> Vec<Value> {
    let result = spec.entrypoint(entrypoint).and_then(|ep| serde_json::from_str::<Value>(ep.result_json?).ok());
    let declares = |name: &str| result.as_ref().and_then(|result| result["fields"].as_array())
        .is_some_and(|fields| fields.iter().any(|field| field["name"] == name));
    emitted.iter().filter(|file| !declares(&file.output_id))
        .map(|file| serde_json::json!({
            "field": file.output_id, "kind": "warn", "requested": "", "applied": "", "source": "runtime",
            "reason": format!("{}/{entrypoint} made `{}`, which its interface doesn't name, so it isn't kept", spec.id, file.output_id),
        }))
        .collect()
}

fn convert_entrypoint_output(
    raw_output: Value,
    emitted_images: Vec<EmittedImage>,
    emitted_videos: Vec<EmittedVideo>,
    emitted_sidecars: Vec<EmittedSidecar>,
    meta: strassen_model::RunArtifactMeta,
    peak_vram_bytes: u64,
    is_follower: bool,
) -> Result<AppOutputs> {
    if is_follower && emitted_images.is_empty() && emitted_videos.is_empty() {
        return Ok(AppOutputs::FollowerCompleted { peak_vram_bytes });
    }
    if !meta.named_image_outputs.is_empty() {
        if meta.named_image_outputs.len() != emitted_images.len() || !raw_output.is_object() {
            return Err(Error::Config("image outputs do not match the declared record".into()));
        }
        return Ok(AppOutputs::NamedImages {
            images: meta.named_image_outputs.into_iter().zip(emitted_images).collect(),
            document: raw_output,
            peak_vram_bytes,
        });
    }
    if !emitted_images.is_empty() {
        if meta.single_image_result && emitted_images.len() == 1 {
            let img = emitted_images.into_iter().next().unwrap();
            let media_type = img.artifact.format.media_type();
            // Preserve the same resolved inputs as the image collection path.
            // In particular a seed of zero is a valid requested seed.
            let mut extra_doc_fields = meta.extra_doc_fields;
            let prompt = img.artifact.prompt.unwrap_or(meta.prompt);
            extra_doc_fields.entry("prompt".into()).or_insert(Value::String(prompt));
            extra_doc_fields.entry("seed".into()).or_insert_with(|| {
                Value::from(img.artifact.seed.unwrap_or(meta.seed))
            });
            if !meta.references.is_empty() {
                let references = convert_bound_references(meta.references)
                    .into_iter()
                    .map(|r| serde_json::json!({"digest": r.digest, "role": r.role.as_str()}))
                    .collect();
                extra_doc_fields.entry("references".into()).or_insert(Value::Array(references));
            }
            return Ok(AppOutputs::SingleImage {
                bytes: img.bytes,
                media_type,
                width: img.artifact.width,
                height: img.artifact.height,
                has_alpha: meta.has_alpha,
                extra_doc_fields,
                peak_vram_bytes,
            });
        }
        if meta.image_collection_result {
            let media_type = emitted_images
                .first()
                .map(|i| i.artifact.format.media_type())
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
        let format = emitted_images
            .first()
            .map(|i| i.artifact.format)
            .unwrap_or(ImageFormat::Webp);
        let out_w = emitted_images.first().map_or(meta.width, |i| i.artifact.width);
        let out_h = emitted_images.first().map_or(meta.height, |i| i.artifact.height);
        let prompt = if !meta.prompt.is_empty() {
            meta.prompt
        } else {
            emitted_images
                .first()
                .and_then(|i| i.artifact.prompt.clone())
                .unwrap_or_default()
        };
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
        return Ok(AppOutputs::GeneratedImages {
            images,
            format,
            prompt,
            width: out_w,
            height: out_h,
            seed: meta.seed,
            references,
            extra_doc_fields: meta.extra_doc_fields,
            peak_vram_bytes,
        });
    }
    if !emitted_videos.is_empty() {
        let vid = emitted_videos.into_iter().next().unwrap();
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
        if let Some(seed) = vid.artifact.seed {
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
        return Ok(AppOutputs::Video {
            bytes: vid.bytes,
            media_type: "video/mp4",
            width,
            height,
            model_override: meta.model_override,
            video_fields,
            sidecars,
            extra_doc_fields,
            peak_vram_bytes,
        });
    }
    if let Some(text) = raw_output.as_str() {
        return Ok(AppOutputs::Text {
            text: text.to_owned(),
            extra_doc_fields: meta.extra_doc_fields,
            peak_vram_bytes,
        });
    }
    if let Some(obj) = raw_output.as_object()
        && obj.len() == 1
    {
        if let Some(text) = obj.get("text").and_then(Value::as_str) {
            return Ok(AppOutputs::Text {
                text: text.to_owned(),
                extra_doc_fields: meta.extra_doc_fields,
                peak_vram_bytes,
            });
        }
        if let Some(arr) = obj.get("texts").and_then(Value::as_array)
            && arr.iter().all(|v| v.is_string())
        {
            let texts = arr
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect();
            return Ok(AppOutputs::TextBatch {
                texts,
                extra_doc_fields: meta.extra_doc_fields,
                peak_vram_bytes,
            });
        }
    }
    Ok(AppOutputs::Json {
        document: raw_output,
        peak_vram_bytes,
    })
}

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
    use cozy_plugin_spec::{ModelSpec, OutputKind, PromptingSpec, RuntimeKind, entrypoint_spec};
    use cozy_plugin_spec::ModelInputs as _;
    use serde_json::json;
    use strassen::prelude::{
        Grid, HostImage, HostTensor, Image, ImageEncode, ModelInputs, PredictionKind, Request, Sampler, SamplerKind, SigmaSpace, entrypoint,
    };
    use strassen_model::{EntrypointPrepareHints, LocalRunHarness, TypedEntrypointPackage};

    use super::*;

    #[derive(ModelInputs)]
    #[cozy(
        entrypoint = "generate",
        summary = "Synthetic CPU #[entrypoint] test package",
        retired("legacy_knob" => "Removed in v1")
    )]
    struct SyntheticInputs {
        prompt: String,
        #[cozy(default = 4, range(1..=16))]
        steps: u32,
    }

    #[entrypoint(package = "_/synthetic-migrated")]
    async fn generate(req: &mut Request<'_>, args: SyntheticInputs) -> strassen::AuthorResult<Image> {
        let SyntheticInputsFields { prompt, steps } = args.into_fields();
        req.set_output_meta("prompt", json!(prompt));
        req.set_output_meta("steps", json!(steps));
        for clip in 1..=3 {
            req.progress(clip, 3, "encoding reference video");
        }
        let sigmas = (0..=steps).map(|i| 1.0 - i as f32 / steps as f32).collect();
        let sampler = Sampler::new(SamplerKind::Euler, Grid::Sigmas { sigmas, space: SigmaSpace::Flow }, PredictionKind::Velocity)?
            .with_progress_stage(Some("denoising"));
        let x = req.import(HostTensor::from_f32(&[0.5; 4], [1, 4])?).await?;
        req.sample_resumable(x, 0, &sampler, &(), |ops, cur, _st, ()| ops.scale(cur, 0.0)).await?;
        req.progress(1, 1, "decoding");
        let img = HostImage::from_rgb8(8, 8, vec![64u8; 8 * 8 * 3])?;
        req.image_from_host(img, &ImageEncode::png()).await
    }

    #[derive(ModelInputs)]
    #[cozy(entrypoint = "film", summary = "Writes a video of 12 frames with the encoder it is given")]
    struct FilmInputs {
        encoder: String,
    }

    #[entrypoint(package = "_/synthetic-migrated")]
    async fn film(req: &mut Request<'_>, args: FilmInputs) -> strassen::AuthorResult<Image> {
        use strassen_media::mux::{Mp4StreamWriter, Mp4StreamWriterConfig};
        let FilmInputsFields { encoder } = args.into_fields();
        let mut config = Mp4StreamWriterConfig::new(format!("{encoder}.mp4"), 256, 256);
        config.ffmpeg_bin = Some(encoder.into());
        let mut writer = Mp4StreamWriter::start(config, None).unwrap();
        writer.push_rgb8_chunk_owned(vec![0; 256 * 256 * 3 * 12], 12).unwrap();
        writer.finish().unwrap();
        req.image_from_host(HostImage::from_rgb8(8, 8, vec![64u8; 8 * 8 * 3])?, &ImageEncode::png()).await
    }

    #[test]
    fn a_file_the_interface_does_not_name_is_said() {
        let made = |output_id: &str| EmittedSidecar {
            output_id: output_id.into(), ref_name: String::new(), spool_filename: String::new(),
            kind: "tensor".into(), media_type: String::new(), bytes: vec![], extra_fields: Default::default(),
        };
        let h3 = &cozy_model_catalog::models::minimax_h3::SPEC;
        assert_eq!(undeclared_outputs(h3, "generate", &[made("latents")]), Vec::<Value>::new());
        assert_eq!(undeclared_outputs(h3, "generate", &[made("latents"), made("av_context")])[0]["field"], "av_context");
        assert_eq!(undeclared_outputs(&TEST_SPEC, "generate", &[made("latents")]).len(), 1);
    }

    const TEST_ENTRYPOINTS: &[cozy_plugin_spec::EntrypointSpec] =
        &[entrypoint_spec::<SyntheticInputs>(OutputKind::Image), entrypoint_spec::<FilmInputs>(OutputKind::Image)];

    const TEST_SPEC: ModelSpec = ModelSpec {
        id: "_/synthetic-migrated",
        aliases: &["synthetic-migrated-alias"],
        title: "Synthetic Migrated Package",
        summary: "Verifies pure #[entrypoint] PluginRegistry resolution and dispatch",
        runtime: RuntimeKind::Strassen,
        family: "synthetic-migrated",
        application: "synthetic_migrated:app",
        entrypoints: TEST_ENTRYPOINTS,
        slots: &[],
        parallel_degrees: &[1],
        canvas: None,
        prompting: PromptingSpec {
            form: Some(cozy_plugin_spec::PromptForm::Words),
            edit_first: false,
            ..PromptingSpec::NONE
        },
        prompt_guide: None,
        recipes: &[],
        retired_fields: &[],
        capabilities: cozy_plugin_spec::EntrypointCapabilities::DEFAULT,
    };

    fn synthetic_package() -> TypedEntrypointPackage {
        TypedEntrypointPackage::new(&TEST_SPEC).with_entrypoint(
            &GENERATE_REGISTRATION,
            |input: &SyntheticInputs, ctx| {
                let mut hints = EntrypointPrepareHints::typed(ctx.entrypoint);
                hints.steps_hint = input.steps as usize;
                hints.output_meta.prompt = input.prompt.clone();
                Ok(hints)
            },
        )
        .with_entrypoint(&FILM_REGISTRATION, |_: &FilmInputs, ctx| Ok(EntrypointPrepareHints::typed(ctx.entrypoint)))
    }

    #[test]
    fn plugin_host_registers_resolves_and_dispatches_pure_entrypoint_package() {
        let mut reg = PluginRegistry::new();
        reg.register_package(synthetic_package()).unwrap();
        assert!(matches!(
            reg.register_package(synthetic_package()),
            Err(PluginHostError::DuplicatePlugin { .. })
        ));
        assert!(reg.contains("_/synthetic-migrated"));
        assert!(reg.contains("synthetic-migrated"));
        assert!(reg.contains("synthetic-migrated-alias"));
        assert!(reg.operations().get("_/synthetic-migrated", "generate").is_some());

        let host_runtime = PluginHost::new(reg);
        let engine = Engine::cpu(SmArch::Sm120);
        let mut author_host =
            HostAuthorSession::open_cpu(Arc::clone(&engine), Arc::new(CheckpointWeightStore::new()))
                .unwrap();
        let mut harness = LocalRunHarness::new().with_engine(engine);
        let mut env = harness.env();
        let outcome = host_runtime
            .invoke_entrypoint(
                &mut author_host,
                "synthetic-migrated-alias",
                "generate",
                json!({ "prompt": "a red kite", "steps": 6 }),
                None,
                &mut env,
            )
            .expect("pure #[entrypoint] invoke succeeds");
        let img: Image = serde_json::from_value(outcome.value).expect("returns Image handle");
        assert_eq!((img.width(), img.height()), (8, 8));
        assert_eq!(outcome.meta.extra_doc_fields["steps"], json!(6));
        assert_eq!(outcome.emitted_images.len(), 1);
    }

    /// cr-592: the scheduler took a reference clip's three pieces for 6, 7 and 8 of the run's 8 steps, and a chat waited for the whole video.
    #[test]
    fn only_the_steps_a_run_can_pause_after_are_marked_as_such() {
        let mut reg = PluginRegistry::new();
        reg.register_package(synthetic_package()).unwrap();
        let (engine, weights) = (Engine::cpu(SmArch::Sm120), strassen_model::WeightSlots::default());
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&engine), Arc::new(CheckpointWeightStore::new())).unwrap();
        let mut wire = Vec::<u8>::new();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut sink = IpcRunProgressSink::new("r1", &mut wire, Arc::clone(&cancel));
        let mut env = InvocationEnv::new(engine, &weights, &strassen_model::NullTextEncoder, &mut sink, None, cancel);
        let payload = json!({ "prompt": "a red kite", "steps": 8 });
        PluginHost::new(reg).invoke_entrypoint(&mut host, "_/synthetic-migrated", "generate", payload, None, &mut env).unwrap();

        let mut wire = std::io::Cursor::new(wire);
        let mut counted = Vec::new();
        while let Some(bytes) = executor_api::read_frame(&mut wire).unwrap() {
            let frame: executor_api::Frame = serde_json::from_slice(&bytes).unwrap();
            if let (Some(at), Some(of)) = (frame.position, frame.total) {
                counted.push((frame.stage, at, of, frame.phase));
            }
        }
        let mut expected: Vec<_> = (1..=3).map(|n| ("encoding reference video".to_owned(), n, 3, None)).collect();
        expected.extend((1..=8).map(|n| ("denoising".to_owned(), n, 8, Some(executor_api::StagePhase::Denoise))));
        expected.push(("decoding".to_owned(), 1, 1, None));
        assert_eq!(counted, expected);
    }

    /// cr-596: the engine takes 240 s without a frame for a hang.
    #[test]
    fn a_sign_within_a_step_is_a_frame_that_names_no_stage_and_no_step() {
        let mut wire = Vec::<u8>::new();
        let mut sink = IpcRunProgressSink::new("r1", &mut wire, Arc::new(AtomicBool::new(false)));
        sink.on_stage("denoising");
        sink.on_sign();
        sink.on_sign();
        sink.on_step(1, 4);

        let mut wire = std::io::Cursor::new(wire);
        let mut frames = Vec::new();
        while let Some(bytes) = executor_api::read_frame(&mut wire).unwrap() {
            let frame: executor_api::Frame = serde_json::from_slice(&bytes).unwrap();
            assert_eq!((frame.event, frame.request_id.as_str()), (Some(executor_api::Event::Progress), "r1"));
            frames.push((frame.stage, frame.phase, frame.position, frame.total, frame.substep.map(|sign| sign.done)));
        }
        let expected = [
            ("denoising".to_owned(), None, None, None, None),
            (String::new(), None, None, None, Some(1)),
            (String::new(), None, None, None, Some(2)),
            ("denoising".to_owned(), Some(executor_api::StagePhase::Denoise), Some(1), Some(4), None),
        ];
        assert_eq!(frames, expected);
    }

    /// cr-656: a finished video took minutes to be written on a full computer, and at 240 s its run was ended as a hang.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_run_whose_video_is_written_slowly_says_that_it_goes_on() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let encoder = dir.path().join("encoder");
        std::fs::write(&encoder, "#!/bin/sh\nfor n in $(seq 12); do head -c 196608 > /dev/null; sleep 0.4; done\n").unwrap();
        std::fs::set_permissions(&encoder, std::fs::Permissions::from_mode(0o755)).unwrap();

        let mut reg = PluginRegistry::new();
        reg.register_package(synthetic_package()).unwrap();
        let (engine, weights) = (Engine::cpu(SmArch::Sm120), strassen_model::WeightSlots::default());
        let mut host = HostAuthorSession::open_cpu(Arc::clone(&engine), Arc::new(CheckpointWeightStore::new())).unwrap();
        let (mut wire, cancel) = (Vec::<u8>::new(), Arc::new(AtomicBool::new(false)));
        let mut sink = IpcRunProgressSink::new("r1", &mut wire, Arc::clone(&cancel));
        let mut env = InvocationEnv::new(engine, &weights, &strassen_model::NullTextEncoder, &mut sink, None, cancel);
        let payload = json!({ "encoder": encoder.to_str().unwrap() });
        PluginHost::new(reg).invoke_entrypoint(&mut host, "_/synthetic-migrated", "film", payload, None, &mut env).unwrap();

        let (mut wire, mut signs) = (std::io::Cursor::new(wire), 0);
        while let Some(bytes) = executor_api::read_frame(&mut wire).unwrap() {
            let frame: executor_api::Frame = serde_json::from_slice(&bytes).unwrap();
            signs += usize::from(frame.substep.is_some());
        }
        assert!(signs >= 3, "{signs} signs in 4.8 s, looked for once a second");
    }

    #[test]
    fn h3_generate_loads_the_one_trunk_its_request_binds() {
        let binding = |slot: &str| executor_api::Binding {
            application: "h3:app".into(),
            model_binding_path: format!("generate.models.{slot}"),
            ..Default::default()
        };
        let text_encoder = binding("text_encoder");
        for (slot, component) in
            [("base_model", "transformer"), ("ref2va_segment_base_model", "transformer_ref")]
        {
            let declared =
                DeclaredTransformer::selections(&[&binding(slot), &text_encoder], "").unwrap();
            assert_eq!(declared.keys().collect::<Vec<_>>(), [&0], "{slot}");
            assert_eq!(declared[&0].components.first(), Some(&component), "{slot}");
        }
        assert!(DeclaredTransformer::selections(&[&text_encoder], "").is_err());
    }

    #[test]
    fn builtin_registry_serves_every_builtin_and_refuses_an_unknown_model_by_name() {
        let host = PluginHost::default_builtin();
        assert!(host.registry().contains("birefnet"));
        assert!(host.registry().contains("_/birefnet"));
        assert!(host.registry().contains("bi-ref-net"));
        assert!(
            host.registry()
                .operations()
                .get("_/birefnet", "remove_background")
                .is_some(),
            "missing built-in birefnet #[entrypoint] remove_background"
        );
        assert!(host.registry().contains("flux3-klein"));
        assert!(host.registry().contains("_/flux.3-klein"));
        assert!(host.registry().contains("_/qwen3.5"));
        assert!(host.registry().contains("_/qwen3"));
        assert!(host.registry().contains("_/qwen4"));
        assert!(host.registry().contains("llm"));
        for op in ["generate", "generate_turbo", "image", "upscale"] {
            assert!(
                host.registry()
                    .operations()
                    .get("_/flux.3-klein", op)
                    .is_some(),
                "missing built-in #[entrypoint] {op}"
            );
        }
        assert!(host.registry().contains("qwen-image-2"));
        assert!(host.registry().contains("_/qwen-image-2"));
        for op in ["generate", "generate_turbo", "image", "upscale"] {
            assert!(
                host.registry()
                    .operations()
                    .get("_/qwen-image-2", op)
                    .is_some(),
                "missing built-in qwen-image-2 #[entrypoint] {op}"
            );
        }
        for family in [
            "minimax-h3",
            "_/minimax-h3",
            "orbit",
            "_/orbit",
            "minimax-h3-image",
            "_/minimax-h3-image",
            "p-h3-image",
            "_/p-h3-image",
        ] {
            assert!(
                host.registry().contains(family),
                "missing built-in MiniMax-H3 package `{family}`"
            );
        }
        for (pkg, op) in [
            ("_/minimax-h3", "generate"),
            ("_/minimax-h3", "edit"),
            ("_/minimax-h3", "retake"),
            ("_/minimax-h3", "upscale"),
            ("_/minimax-h3", "fl2va_segment"),
            ("_/minimax-h3", "ref2va_segment"),
            ("_/minimax-h3", "regenerate_shot"),
            ("_/orbit", "orbit"),
            ("_/minimax-h3-image", "generate"),
            ("_/p-h3-image", "generate"),
            ("_/p-h3-image", "upscale"),
            ("_/ideogram-4-6", "generate"),
            ("_/ideogram-4-6", "image"),
            ("_/ltx-2.5", "generate"),
            ("_/sam3", "segment"),
        ] {
            assert!(
                host.registry().operations().get(pkg, op).is_some(),
                "missing built-in #[entrypoint] {pkg}.{op}"
            );
        }
        for pkg in ["_/qwen3.5", "_/qwen3", "_/qwen4"] {
            for op in ["ask", "caption", "write"] {
                assert!(
                    host.registry().operations().get(pkg, op).is_some(),
                    "missing built-in #[entrypoint] {pkg}/{op}"
                );
            }
        }

        // Lockstep invariant (cr-446 / #5423 / GEMINI-NEXT-11): `api::builtins::servable()` must
        // match the exact set of packages registered in `PluginRegistry::default_builtin()` so
        // Calcifer/Engine refuse unmigrated models upfront and re-enable each model as it lands.
        let registered_ids: Vec<&str> = host
            .registry()
            .packages()
            .into_iter()
            .map(|spec| spec.id)
            .collect();
        let mut servable_ids: Vec<&str> = api::builtins::all()
            .iter()
            .filter(|b| b.servable().is_ok())
            .map(|b| b.package)
            .collect();
        servable_ids.sort_unstable();
        assert_eq!(
            servable_ids, registered_ids,
            "api::builtins::SERVABLE_*_PACKAGES drifted from PluginRegistry::default_builtin()"
        );
        for builtin in api::builtins::all() {
            if builtin.servable().is_err() {
                assert!(
                    !host.registry().contains(builtin.package),
                    "unservable builtin `{}` is unexpectedly registered in PluginRegistry",
                    builtin.package
                );
            }
        }

        // A model without a crate is refused before a run, by its name.
        let meta = HostPrepareMeta {
            application: "sdxl:app",
            variant_name: "sdxl",
            block_count: 0,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        let err = host
            .prepare_request("sdxl", "generate", &json!({"prompt": "hi"}), &meta)
            .err()
            .expect("sdxl has no crate");
        assert_eq!(err, "no #[entrypoint] package registered for `sdxl`");
    }

    #[test]
    fn resolve_checkpoint_identifies_birefnet_and_refuses_truncated_checkpoint() {
        use tensorfs::format::{
            Body, ClassRef, Component, ComponentV2, Dtype, GROUP_PINNED_SHARED, GroupKind,
            GroupMeta, Location, Metadata, ObjectRef, Tensor,
        };

        let biref_cfg = birefnet::BiRefNetConfig {
            embed_dim: 16,
            depths: [2, 2, 2, 2],
            num_heads: [2, 4, 4, 8],
            window_size: 2,
            mlp_ratio: 2.0,
            dec_inter_channels: 8,
            aspp_mid_channels: 8,
            ipt_inter_channels: 8,
            gdt_channels: 4,
            input_size: 32,
            ..birefnet::BiRefNetConfig::default()
        };
        let make_header = |specs: &[(String, Vec<usize>, strassen::DType)]| {
            let mut cursor = 0u64;
            let align = tensorfs::format::ALIGN;
            let mut tensors = Vec::with_capacity(specs.len());
            for (key, shape, dt) in specs {
                cursor = (cursor + align - 1) & !(align - 1);
                let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
                let cdt = match dt {
                    strassen::DType::Bf16 => Dtype::BF16,
                    _ => Dtype::F32,
                };
                let len = cdt.byte_len(&shape_u64).unwrap();
                tensors.push(Tensor {
                    key: key.clone(),
                    dtype: cdt,
                    shape: shape_u64,
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: cursor,
                        length: len,
                    }),
                });
                cursor += len;
            }
            cursor = (cursor + align - 1) & !(align - 1);
            let chunk = ObjectRef {
                sha256: "b".repeat(64),
                length: cursor,
            };
            let n = tensors.len();
            let comp = Component {
                name: "model".into(),
                class: ClassRef::new("cozy", "0.30.0", "BiRefNet"),
                config: serde_json::to_value(&biref_cfg)
                    .unwrap()
                    .as_object()
                    .unwrap()
                    .clone(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            };
            Header::new_v2(
                vec![chunk],
                None,
                vec![ComponentV2 {
                    component: comp,
                    arch: COZY_ARCH_BIREFNET.into(),
                    groups: BTreeMap::from([(
                        GROUP_PINNED_SHARED,
                        GroupMeta {
                            kind: GroupKind::PinnedShared,
                            aligned_bytes: cursor,
                        },
                    )]),
                    tensor_groups: vec![GROUP_PINNED_SHARED; n],
                }],
                Metadata::new(),
            )
            .unwrap()
        };

        let in_desc = strassen::prelude::TensorDesc::new(
            vec![1, biref_cfg.in_channels, biref_cfg.input_size, biref_cfg.input_size],
            strassen::DType::Bf16,
            strassen::prelude::Layout::Nchw,
        );
        let graph = strassen::prelude::Ops::record(
            &[("image", in_desc)],
            &strassen::author::ProbeWeightResolver,
            |ops, ins| birefnet::birefnet_logits_forward(ops, ins[0], &biref_cfg, false),
        )
        .unwrap();
        let specs: Vec<(String, Vec<usize>, strassen::DType)> =
            strassen::author::derive_manifest_from_graph(&graph, |_| false)
                .unwrap()
                .weights
                .into_iter()
                .map(|w| {
                    let dt = birefnet::BiRefNetConfig::dense_weight_dtype(&w.key);
                    (w.key, w.shape.as_slice().to_vec(), dt)
                })
                .collect();
        let valid_header = make_header(&specs);
        let resolved = resolve_checkpoint(&valid_header).expect("resolve valid BiRefNet header");
        assert_eq!(resolved.family(), "bi-ref-net");
        assert_eq!(resolved.component_name(), "model");

        // Legacy v1 header must be refused loudly (`tfs-324` Phase 3).
        let v1_header = Header::new(
            valid_header.chunks.clone(),
            None,
            valid_header.components().to_vec(),
            Metadata::new(),
        )
        .unwrap();
        let v1_err = resolve_checkpoint(&v1_header)
            .err()
            .expect("legacy v1 header must be refused");
        assert!(
            v1_err.to_string().contains(V2_REQUIRED_ERROR),
            "expected v2 required error, got: {v1_err}"
        );

        // Dropping a required non-sentinel eval tensor must fail loudly instead of silently loading.
        let truncated_specs: Vec<_> = specs
            .into_iter()
            .filter(|(k, _, _)| k != "decoder.lateral_block2.conv.weight")
            .collect();
        let truncated_header = make_header(&truncated_specs);
        let err = resolve_checkpoint(&truncated_header)
            .err()
            .expect("truncated BiRefNet checkpoint must be refused");
        assert!(
            err.to_string().contains("missing"),
            "expected missing tensor error, got: {err}"
        );
    }

    #[test]
    fn a_pinned_profile_counts_for_admission_as_the_run_uses_it() {
        let host = PluginHost::default_builtin();
        let meta = HostPrepareMeta { application: "h3:app", variant_name: "minimax-h3", block_count: 50, ..Default::default() };
        let has_sol = |profile: Value| {
            let payload = json!({ "prompt": "a red fox", "turbo": false, "steps": 8, "profile": profile });
            host.prepare_request("minimax-h3", "generate", &payload, &meta).unwrap().geometry.unwrap().sol_steps
        };
        // The first ten steps are dense, in `aggressive` only the first six.
        assert_eq!([has_sol(Value::Null), has_sol(json!("aggressive"))], [false, true]);
    }

    #[test]
    fn a_part_that_only_some_requests_bring_has_a_slot_of_its_own() {
        let host = PluginHost::default_builtin();
        let mut parts = Vec::new();
        for spec in host.registry().packages() {
            let pkg = host.registry().resolve(spec.id).unwrap();
            if pkg.companion_slots().is_empty() {
                continue;
            }
            let meta = HostPrepareMeta { application: spec.id, variant_name: spec.id, block_count: 50, ..Default::default() };
            // Orbit wants a picture to go around.
            let prompt = json!({ "text": "<fox> on a stone", "references": [{ "key": "fox", "type": "image", "file": "fox" }] });
            let payload = json!({ "prompt": if spec.id == "_/orbit" { prompt } else { json!("a red fox") } });
            let call = host.prepare_request(spec.id, "generate", &payload, &meta).unwrap();
            let plan = pkg.build_mount_plan(&strassen_model::WeightSlots::new(), &call.hints).unwrap().unwrap();
            for part in pkg.companion_slots() {
                assert!(plan.slots.iter().any(|slot| slot.slot_name == part.slot_name && !slot.required), "{}: {} would cost a second load", spec.id, part.slot_name);
                parts.push(part.slot_name);
            }
        }
        assert_eq!(parts, ["latent_upscaler"; 2], "H3's and Orbit's");
    }

    #[test]
    fn flux_3_klein_staged_input_resolution_updates_admission_geometry_from_real_ref_size() {
        let host = PluginHost::default_builtin();
        let meta = HostPrepareMeta {
            application: "flux_3_klein:app",
            variant_name: "flux3-klein-9b-distilled",
            block_count: 28,
            residency_mode: None,
            output_schema: None,
            encode_only: false,
        };
        let mut call = host
            .prepare_request(
                "flux3-klein",
                "generate_turbo",
                &json!({
                    "prompt": {
                        "text": "a portrait matching <ref>",
                        "references": { "ref": "ref0" }
                    },
                    "width": 512,
                    "height": 512
                }),
                &meta,
            )
            .expect("prepare succeeds");

        let dir = tempfile::tempdir().unwrap();
        let ref_path = dir.path().join("ref2048.png");
        let png = strassen_media::image::encode_png_rgb(&vec![96u8; 2048 * 2048 * 3], 2048, 2048)
            .unwrap();
        std::fs::write(&ref_path, &png).unwrap();

        let mut inputs = BTreeMap::new();
        inputs.insert(
            "ref0".to_owned(),
            executor_api::InputFile {
                local: ref_path,
                digest: "sha256:".to_owned() + &"a".repeat(64),
                media_type: "image/png".to_owned(),
                length: png.len() as u64,
                order: 0,
                ..executor_api::InputFile::default()
            },
        );
        host.resolve_prepared_inputs("flux3-klein", &mut call, &inputs)
            .expect("staged resolution succeeds");
        let geom = call.geometry.expect("geometry present");
        // 512x512 target = 1,024 tokens; 2048x2048 ref = 16,384 tokens!
        assert_eq!((geom.width, geom.height), (512, 512));
        assert_eq!(geom.reference_tokens, 16_384);
        assert_eq!(call.hints.staged_media.len(), 1);
    }

    #[test]
    fn shared_llm_family_uses_the_application_through_preparation() {
        let host = PluginHost::default_builtin();
        for (application, expected) in [
            (" QWEN3:app ", "_/qwen3"),
            ("_/Qwen3", "_/qwen3"),
            ("Qwen-4", "_/qwen4"),
            ("qwen4:app", "_/qwen4"),
            ("qwen3.5", "_/qwen3.5"),
        ] {
            let meta = HostPrepareMeta {
                application,
                variant_name: "",
                block_count: 0,
                residency_mode: None,
                output_schema: None,
                encode_only: false,
            };
            let mut input = json!({"prompt": "hello"});
            if expected == "_/qwen3" {
                input["reasoning_effort"] = json!("low");
            }
            let mut call = host.prepare_request("llm", "ask", &input, &meta).unwrap();
            assert_eq!(call.hints.target_package, Some(expected));
            host.resolve_prepared_inputs("llm", &mut call, &BTreeMap::new()).unwrap();
            assert_eq!(call.hints.target_package, Some(expected));
        }
    }

    #[test]
    fn prepare_request_enforces_strict_host_envelope_and_refuses_unknown_and_retired_fields() {
        // Owner decision (2026-12-22) / cr-455 / cl-1453: `PluginHost::prepare_request` handles
        // only genuine runtime envelope keys (`profile`, `attention_backend`, `attention_kernel`,
        // `lora_mode`) and refuses retired fields (`face_identity`), invalid envelope values,
        // undeclared non-null `edit_frame`, and arbitrary unknown model fields loudly.
        let host = PluginHost::default_builtin();
        let klein_meta = HostPrepareMeta {
            application: "flux_3_klein:app",
            variant_name: "flux3-klein-9b-base",
            block_count: 28,
            residency_mode: None,
            output_schema: Some(&OutputSchema::Single("image".into())),
            encode_only: false,
        };

        // 1. Retired `face_identity` is NOT silently stripped — fails loudly with `option_retired`.
        let err_face = host
            .prepare_request(
                "flux3-klein",
                "generate",
                &json!({"prompt": "portrait", "face_identity": "refine"}),
                &klein_meta,
            )
            .err()
            .expect("face_identity must fail loudly");
        assert!(err_face.contains("option_retired"), "got: {err_face}");

        // 2. Arbitrary unknown keys (`fps`, `bogus_key`), unsupported `num_images=2`, invalid
        //    `lora_mode`, invalid `profile`, retired `attention_backend`, and invalid `edit_frame`
        //    all fail fast on `flux3-klein/generate`.
        for bad in [
            json!({"prompt": "fox", "fps": 24}),
            json!({"prompt": "fox", "bogus_key": "x"}),
            json!({"prompt": "fox", "num_images": 2}),
            json!({"prompt": "fox", "lora_mode": "invalid"}),
            json!({"prompt": "fox", "profile": "bogus"}),
            json!({"prompt": "fox", "attention_backend": "flash-attn3-fp8"}),
            json!({"prompt": "fox", "edit_frame": {"x": 2.0, "y": 0.0, "w": 1.0, "h": 1.0}}),
        ] {
            assert!(
                host.prepare_request("flux3-klein", "generate", &bad, &klein_meta)
                    .is_err(),
                "expected fail-fast refusal for payload={bad}"
            );
        }

        // 2b. Non-null undeclared `edit_frame` on an entrypoint that does NOT declare `edit_frame`
        //     (`flux3-klein/upscale`) fails fast, while explicit `edit_frame: null` is stripped.
        assert!(
            host.prepare_request(
                "flux3-klein",
                "upscale",
                &json!({"image": "img0", "edit_frame": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}}),
                &klein_meta,
            )
            .is_err(),
            "undeclared non-null edit_frame on upscale must fail fast"
        );
        host.prepare_request(
            "flux3-klein",
            "upscale",
            &json!({"image": "img0", "edit_frame": null}),
            &klein_meta,
        )
        .expect("explicit null edit_frame on undeclared upscale must be stripped cleanly");

        // 3. Genuine host envelope keys (`profile`, `attention_backend`, `lora_mode`) and declared
        //    `edit_frame` (null or valid rect) pass cleanly on `flux3-klein/generate` and `image`.
        let ok = host
            .prepare_request(
                "flux3-klein",
                "generate",
                &json!({
                    "prompt": "a red fox",
                    "seed": 0,
                    "profile": "fast",
                    "attention_backend": "flash-attention",
                    "lora_mode": "bake",
                    "edit_frame": null
                }),
                &klein_meta,
            )
            .expect("valid host envelope must pass");
        assert_eq!(ok.profile, strassen::adapter::InferenceProfile::Fast);
        assert_eq!(
            ok.attention_backend,
            Some(strassen::adapter::AttentionBackend::FlashAttention)
        );
        for ep in ["generate", "generate_turbo", "image"] {
            host.prepare_request(
                "flux3-klein",
                ep,
                &json!({
                    "prompt": "extend sky",
                    "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0},
                    "profile": "quality",
                    "lora_mode": "bake"
                }),
                &klein_meta,
            )
            .unwrap_or_else(|e| panic!("declared edit_frame on flux3-klein/{ep} must pass: {e}"));
        }

        // 4. Declared `edit_frame` on edit-capable `qwen-image-2/generate` still passes cleanly.
        let qwen_meta = HostPrepareMeta {
            application: "qwen_image_2:app",
            variant_name: "qwen-image-2.1",
            block_count: 60,
            residency_mode: None,
            output_schema: Some(&OutputSchema::Single("image".into())),
            encode_only: false,
        };
        host.prepare_request(
            "qwen-image-2",
            "generate",
            &json!({
                "prompt": "extend sky",
                "edit_frame": {"x": -0.5, "y": 0.0, "w": 2.0, "h": 1.0},
                "profile": "quality",
                "lora_mode": "per_step"
            }),
            &qwen_meta,
        )
        .expect("declared edit_frame on qwen-image-2 must pass");
    }

    #[test]
    fn plugin_image_format_preserves_png_jpeg_and_webp_media_types() {
        let cases = [
            (ImageFormat::Png, "image/png"),
            (ImageFormat::Jpeg, "image/jpeg"),
            (ImageFormat::Webp, "image/webp"),
        ];

        for (plugin_fmt, expected_mime) in cases {
            assert_eq!(plugin_fmt.media_type(), expected_mime);

            let make_image = || EmittedImage {
                artifact: cozy_plugin_spec::ImageArtifact {
                    id: "image-0".into(),
                    format: plugin_fmt,
                    width: 64,
                    height: 64,
                    seed: Some(7),
                    prompt: Some("fox".into()),
                    byte_len: 4,
                    sha256: None,
                },
                bytes: vec![1, 2, 3, 4],
            };

            let single = convert_entrypoint_output(
                Value::Null,
                vec![make_image()],
                vec![],
                vec![],
                strassen_model::RunArtifactMeta {
                    single_image_result: true,
                    ..Default::default()
                },
                0,
                false,
            )
            .expect("single image output");
            match single {
                AppOutputs::SingleImage { media_type, .. } => {
                    assert_eq!(media_type, expected_mime);
                }
                other => panic!("expected SingleImage, got {other:?}"),
            }

            let collection = convert_entrypoint_output(
                Value::Null,
                vec![make_image()],
                vec![],
                vec![],
                strassen_model::RunArtifactMeta {
                    image_collection_result: true,
                    ..Default::default()
                },
                0,
                false,
            )
            .expect("image collection output");
            match collection {
                AppOutputs::ImageCollection { media_type, .. } => {
                    assert_eq!(media_type, expected_mime);
                }
                other => panic!("expected ImageCollection, got {other:?}"),
            }

            let generated = convert_entrypoint_output(
                Value::Null,
                vec![make_image()],
                vec![],
                vec![],
                strassen_model::RunArtifactMeta::default(),
                0,
                false,
            )
            .expect("generated images output");
            match generated {
                AppOutputs::GeneratedImages { format, .. } => {
                    assert_eq!(format, plugin_fmt);
                    assert_eq!(format.media_type(), expected_mime);
                }
                other => panic!("expected GeneratedImages, got {other:?}"),
            }
        }
    }

    #[test]
    fn resolve_checkpoint_for_binding_and_weight_slots_select_prompt_upsampler_and_guard_negatives() {
        use tensorfs::format::{
            Body, COZY_ARCH_P_H3_TEXT_CONNECTOR, COZY_ARCH_QWEN3_5_LM, COZY_ARCH_QWEN3_VL_LM,
            ClassRef, Component, ComponentV2, Dtype, GROUP_PINNED_SHARED, GroupKind, GroupMeta,
            Header, Location, Metadata, Tensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let align = tensorfs::format::ALIGN;
        let mut chunks = Vec::new();
        let mut build_comp_tensors =
            |specs: &[(&str, Dtype, Vec<u64>)]| -> (Vec<Tensor>, BTreeMap<u32, GroupMeta>, Vec<u32>) {
                let chunk_idx = chunks.len() as u32;
                let mut cursor = 0u64;
                let mut tensors = Vec::with_capacity(specs.len());
                for (key, dtype, shape) in specs {
                    cursor = (cursor + align - 1) & !(align - 1);
                    let length = dtype.byte_len(shape).unwrap();
                    tensors.push(Tensor {
                        key: (*key).to_owned(),
                        dtype: dtype.clone(),
                        shape: shape.clone(),
                        body: Body::Data(Location {
                            chunk: u64::from(chunk_idx),
                            offset: cursor,
                            length,
                        }),
                    });
                    cursor += length;
                }
                cursor = (cursor + align - 1) & !(align - 1);
                let chunk_ref = store.put_bytes(&vec![0u8; cursor as usize]).unwrap();
                chunks.push(chunk_ref);
                let n = tensors.len();
                let groups = BTreeMap::from([(
                    GROUP_PINNED_SHARED,
                    GroupMeta {
                        kind: GroupKind::PinnedShared,
                        aligned_bytes: cursor,
                    },
                )]);
                (tensors, groups, vec![GROUP_PINNED_SHARED; n])
            };

        let (transformer_tensors, transformer_groups, transformer_tg) = build_comp_tensors(&[
            ("audio_proj_in.weight", Dtype::BF16, vec![64, 32]),
            ("token_refiner.final_norm.weight", Dtype::BF16, vec![64]),
            ("transformer_blocks.0.adaln_proj.table", Dtype::BF16, vec![1, 6, 64]),
        ]);
        let (connector_tensors, connector_groups, connector_tg) = build_comp_tensors(&[
            ("input_mean", Dtype::F32, vec![4]),
            ("input_std", Dtype::F32, vec![4]),
            ("proj.weight", Dtype::F32, vec![4, 4]),
            ("output_mean", Dtype::F32, vec![4]),
            ("output_std", Dtype::F32, vec![4]),
            ("sink_embedding", Dtype::F32, vec![4]),
        ]);
        let (te_tensors, te_groups, te_tg) = build_comp_tensors(&[
            ("token_embd.weight", Dtype::BF16, vec![16, 16]),
        ]);
        let (pup_tensors, pup_groups, pup_tg) = build_comp_tensors(&[
            ("token_embd.weight", Dtype::BF16, vec![16, 16]),
            ("blk.0.ffn_gate.weight", Dtype::BF16, vec![16, 16]),
            ("output.weight", Dtype::BF16, vec![16, 16]),
        ]);

        let mut dit_cfg = minimax_h3::MinimaxH3Config::fl2va();
        dit_cfg.modulation = minimax_h3::MinimaxH3Modulation::AdalnPruned;
        let dit_cfg_map = serde_json::to_value(&dit_cfg)
            .unwrap()
            .as_object()
            .unwrap()
            .clone();
        let conn_cfg_map = serde_json::to_value(&minimax_h3::TextConnectorConfig::canonical())
            .unwrap()
            .as_object()
            .unwrap()
            .clone();
        let te_cfg = json!({ "model_type": "qwen3_vl", "tie_word_embeddings": false })
            .as_object()
            .unwrap()
            .clone();
        let pup_cfg = json!({ "model_type": "qwen3_5", "tie_word_embeddings": false })
            .as_object()
            .unwrap()
            .clone();

        let hdr = Header::new_v2(
            chunks,
            None,
            vec![
                ComponentV2 {
                    component: Component {
                        name: "transformer".into(),
                        class: ClassRef::new("diffusers", "0.36.0", "PH3Image"),
                        config: dit_cfg_map,
                        tensors: transformer_tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    arch: COZY_ARCH_P_H3_IMAGE_DIT.into(),
                    groups: transformer_groups,
                    tensor_groups: transformer_tg,
                },
                ComponentV2 {
                    component: Component {
                        name: "text_connector".into(),
                        class: ClassRef::new("cozy", "0.30.0", "TextConnector"),
                        config: conn_cfg_map,
                        tensors: connector_tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    arch: COZY_ARCH_P_H3_TEXT_CONNECTOR.into(),
                    groups: connector_groups,
                    tensor_groups: connector_tg,
                },
                ComponentV2 {
                    component: Component {
                        name: "text_encoder".into(),
                        class: ClassRef::new("transformers", "5", "Qwen3VLModel"),
                        config: te_cfg,
                        tensors: te_tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    arch: COZY_ARCH_QWEN3_VL_LM.into(),
                    groups: te_groups,
                    tensor_groups: te_tg,
                },
                ComponentV2 {
                    component: Component {
                        name: "prompt_upsampler".into(),
                        class: ClassRef::new("transformers", "5", "Qwen3_5ForConditionalGeneration"),
                        config: pup_cfg,
                        tensors: pup_tensors,
                        assets: BTreeMap::new(),
                        config_file: None,
                    },
                    arch: COZY_ARCH_QWEN3_5_LM.into(),
                    groups: pup_groups,
                    tensor_groups: pup_tg,
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint(&href).unwrap());

        // 1. Selecting `:prompt_upsampler` on an LLM app resolves as generative `llm` (Qwen3.5).
        let pup = resolve_checkpoint_for_binding(&ck, true, &["prompt_upsampler".into()])
            .expect("p-h3-image:prompt_upsampler must resolve as llm");
        assert_eq!(pup.family(), "llm");
        assert_eq!(pup.component_name(), "prompt_upsampler");
        assert_eq!(pup.variant_name(), "qwen3_5:prompt_upsampler");

        // 2. Omitting components or explicitly requesting `transformer` still resolves the DiT so
        //    `foreign_weights_detail` refuses cleanly with `weight_validation_failed`.
        let no_comp = resolve_checkpoint_for_binding(&ck, true, &[])
            .expect("unscoped p-h3-image must resolve as DiT for foreign_weights_detail");
        assert_eq!(no_comp.family(), "p-h3-image");
        let explicit_dit = resolve_checkpoint_for_binding(&ck, true, &["transformer".into()])
            .expect("explicit transformer must resolve as DiT");
        assert_eq!(explicit_dit.family(), "p-h3-image");

        // 3. Explicitly requesting encode-only `text_encoder` refuses loudly (never falls back to
        //    sibling `prompt_upsampler` or `transformer`).
        let te_err = resolve_checkpoint_for_binding(&ck, true, &["text_encoder".into()])
            .err()
            .expect("encode-only text_encoder must fail");
        assert!(
            te_err.to_string().contains("encode-only"),
            "expected encode-only error, got: {te_err}"
        );

        // 4. Non-LLM multi-component diffusion binding still resolves `transformer` cleanly.
        let dit_bundle = resolve_checkpoint_for_binding(
            &ck,
            false,
            &[
                "text_connector".into(),
                "text_encoder".into(),
                "transformer".into(),
            ],
        )
        .expect("non-LLM bundle must resolve p-h3-image transformer");
        assert_eq!(dit_bundle.family(), "p-h3-image");
        assert_eq!(dit_bundle.component_name(), "transformer");

        // 5. `insert_primary_binding_weights` forwards `Some("prompt_upsampler")` into `WeightSlots`
        //    so `qwen_lm::qwen3_5_package().validate_before_load` validates `prompt_upsampler` instead of
        //    falling back to encode-only `text_encoder`.
        let empty_unbound = BTreeMap::new();
        let empty_sources = BTreeMap::new();
        let bind_with_comp = AppBinding {
            family: "llm",
            variant_name: "qwen3_5:prompt_upsampler",
            primary_checkpoint: Arc::clone(&ck),
            primary_component: Some("prompt_upsampler"),
            slots: vec![crate::host_binding::BoundSlot::new(
                "ask.models.model",
                Arc::clone(&ck),
                crate::host_binding::SlotRole::Primary,
                Some("prompt_upsampler"),
            )],
            unbound_slots: BTreeSet::new(),
            invoke_unbound: &empty_unbound,
            store_root: None,
            invoke_sources: &empty_sources,
            invoke_strengths: &BTreeMap::new(),
            invoke_store: None,
            object_fetcher: None,
        };
        let mut load_weights = strassen_model::WeightSlots::new();
        insert_primary_binding_weights(&mut load_weights, &bind_with_comp, &ck, false);
        assert_eq!(load_weights.component_name("model"), Some("prompt_upsampler"));
        assert_eq!(load_weights.component_name("primary"), Some("prompt_upsampler"));
        let qwen_pkg = qwen_lm::qwen3_5_package();
        let hints = EntrypointPrepareHints::new("ask", json!({}));
        qwen_pkg
            .validate_before_load(&hints, &load_weights)
            .expect("validate_before_load must accept prompt_upsampler via WeightSlots component");

        // Regression check: dropping component (`None`) hits encode-only `text_encoder` and fails!
        let bind_missing_comp = AppBinding {
            primary_component: None,
            slots: vec![crate::host_binding::BoundSlot::new(
                "ask.models.model",
                Arc::clone(&ck),
                crate::host_binding::SlotRole::Primary,
                None,
            )],
            ..bind_with_comp
        };
        let mut uncomp_weights = strassen_model::WeightSlots::new();
        insert_primary_binding_weights(&mut uncomp_weights, &bind_missing_comp, &ck, false);
        assert_eq!(uncomp_weights.component_name("model"), None);
        let uncomp_err = qwen_pkg
            .validate_before_load(&hints, &uncomp_weights)
            .expect_err("without component forwarding, encode-only text_encoder would fail");
        assert!(
            uncomp_err.to_string().contains("encode-only"),
            "unexpected error: {uncomp_err}"
        );
    }

    #[test]
    fn populate_bound_slots_skips_unbound_bundled_components_and_prioritizes_tokenizers_by_role() {
        use strassen::internal::tokenizer::Tokenizer;
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata, Tensor,
        };

        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();
        let chunk_ref = store.put_bytes(&[0u8; 64]).unwrap();
        let mk_tensor = |key: &str| Tensor {
            key: key.into(),
            dtype: Dtype::BF16,
            shape: vec![4, 8],
            body: Body::Data(Location {
                chunk: 0,
                offset: 0,
                length: 64,
            }),
        };
        let hdr = Header::new(
            vec![chunk_ref],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("diffusers", "0.36.0", "Transformer"),
                    config: Config::new(),
                    tensors: vec![mk_tensor("transformer.weight")],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "vae_encoder".into(),
                    class: ClassRef::new("diffusers", "0.36.0", "VaeEncoder"),
                    config: Config::new(),
                    tensors: vec![mk_tensor("vae_encoder.weight")],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "audio_vae".into(),
                    class: ClassRef::new("diffusers", "0.36.0", "AudioVae"),
                    config: Config::new(),
                    tensors: vec![mk_tensor("audio_vae.weight")],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
            ],
            Metadata::new(),
        )
        .unwrap();
        let href = store.put_bytes(&hdr.to_cbor().unwrap()).unwrap();
        let ck = Arc::new(store.checkpoint(&href).unwrap());

        // Companion slot `"a_companion"` sorts alphabetically BEFORE `"model"` (Primary) and
        // `"z_te"` (TextEncoder), yet Primary must win `"tokenizer"` and TextEncoder must beat
        // Companion for `"tokenizer_2"`.
        let comp_tok = Arc::new(Tokenizer::from_whitespace_vocab(&["comp_only"]));
        let primary_tok = Arc::new(Tokenizer::from_whitespace_vocab(&["primary_only"]));
        let te_tok2 = Arc::new(Tokenizer::from_whitespace_vocab(&["te_second"]));
        let comp_tok2 = Arc::new(Tokenizer::from_whitespace_vocab(&["comp_second"]));

        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let lazy = |tok: Option<&Arc<Tokenizer>>| {
            let (tok, reads) = (tok.cloned(), Arc::clone(&reads));
            Arc::new(strassen_model::LazyResource::new(move || {
                reads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                tok.clone()
            }))
        };
        let comp_toks = BTreeMap::from([
            ("tokenizer".to_owned(), lazy(Some(&comp_tok))),
            ("tokenizer_2".to_owned(), lazy(Some(&comp_tok2))),
        ]);
        let primary_toks = BTreeMap::from([
            ("tokenizer".to_owned(), lazy(Some(&primary_tok))),
            ("tokenizer_2".to_owned(), lazy(None)),
        ]);
        let te_toks = BTreeMap::from([("tokenizer_2".to_owned(), lazy(Some(&te_tok2)))]);

        let mut comp_slot = crate::host_binding::BoundSlot::new(
            "a_companion",
            Arc::clone(&ck),
            crate::host_binding::SlotRole::Companion,
            None,
        );
        comp_slot.tokenizers = Some(&comp_toks);
        let mut primary_slot = crate::host_binding::BoundSlot::new(
            "model",
            Arc::clone(&ck),
            crate::host_binding::SlotRole::Primary,
            Some("transformer"),
        );
        primary_slot.tokenizers = Some(&primary_toks);
        let mut te_slot = crate::host_binding::BoundSlot::new(
            "z_text_encoder",
            Arc::clone(&ck),
            crate::host_binding::SlotRole::TextEncoder,
            None,
        );
        te_slot.tokenizers = Some(&te_toks);

        let empty_unbound = BTreeMap::new();
        let empty_sources = BTreeMap::new();
        let bind = AppBinding {
            family: "test",
            variant_name: "test",
            primary_checkpoint: Arc::clone(&ck),
            primary_component: Some("transformer"),
            slots: vec![comp_slot, primary_slot, te_slot],
            unbound_slots: BTreeSet::from(["generate.models.vae_encoder".to_owned()]),
            invoke_unbound: &empty_unbound,
            store_root: None,
            invoke_sources: &empty_sources,
            invoke_strengths: &BTreeMap::new(),
            invoke_store: None,
            object_fetcher: None,
        };

        let mut load_weights = strassen_model::WeightSlots::new();
        populate_bound_slots_and_tokenizers(&mut load_weights, &bind, &ck);
        let read = || reads.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(read(), 0, "a tokenizer is read once a model asks for it");

        // Pass 2 must NOT re-inject explicitly unbound `vae_encoder`, while keeping bound `audio_vae`.
        assert!(
            load_weights.checkpoint("vae_encoder").is_none(),
            "explicitly unbound bundled component `vae_encoder` must not leak into load_weights"
        );
        assert!(
            load_weights.checkpoint("audio_vae").is_some(),
            "non-unbound bundled component `audio_vae` must still be populated"
        );

        // Tokenizer selection must follow role priority (`Primary` -> `TextEncoder` -> `Companion`),
        // NOT alphabetical slot order (`a_companion` < `model` < `z_text_encoder`).
        let selected_tok = load_weights
            .resource::<Tokenizer>("tokenizer")
            .expect("primary tokenizer selected");
        assert!(
            Arc::ptr_eq(&selected_tok, &primary_tok),
            "SlotRole::Primary tokenizer must beat lexicographically earlier Companion slot"
        );
        let selected_tok2 = load_weights
            .resource::<Tokenizer>("tokenizer_2")
            .expect("tokenizer_2 selected");
        assert!(
            Arc::ptr_eq(&selected_tok2, &te_tok2),
            "SlotRole::TextEncoder tokenizer_2 must beat lexicographically earlier Companion slot"
        );
        load_weights.resource::<Tokenizer>("tokenizer_2");
        assert_eq!(
            read(),
            4,
            "one that's read is kept, a slot that had none is asked again"
        );
    }

    #[test]
    fn prompt_enhancer_is_registered_weightless_and_matches_llm_child_schema_hashes() {
        let reg = PluginRegistry::default_builtin();
        let pkg = reg
            .resolve("_/prompt-enhancer")
            .expect("_/prompt-enhancer must be registered in PluginRegistry::default_builtin()");
        assert!(pkg.is_weightless(), "_/prompt-enhancer must be weightless (0 GPU lease)");
        assert_eq!(pkg.spec().slots.len(), 0);
        let ep = pkg.spec().entrypoint("enhance").unwrap();
        assert_eq!(ep.accelerator, Some(false));
        assert!(ep.ephemeral);
        assert!(ep.no_enhance);
        let caps = pkg.spec().entrypoint_capabilities("enhance");
        assert!(caps.ephemeral_outputs);

        // Child schema hashes computed by prompt-enhancer MUST match qwen_lm's exact registered
        // Operation schema hashes bit-for-bit so Engine::calls schema verification never drifts.
        assert_eq!(
            prompt_enhancer::qwen4_ask_schema_hash(),
            qwen_lm::qwen4_ops::ASK.schema_hash()
        );
        assert_eq!(
            prompt_enhancer::qwen3_5_ask_schema_hash(),
            qwen_lm::qwen3_5_ops::ASK.schema_hash()
        );
    }
}
