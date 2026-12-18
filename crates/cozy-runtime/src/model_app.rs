//! Unified `ModelApp` host contract, object-safe `ErasedModelApp`, `AppRegistry`, and `RunCtx`
//! (`cr-362`, Owner decision 2026-12-16).
//!
//! Replaces `strassen::v1::model::{Pipeline, GenerateRequest}`:
//! - Each model app declares its own strongly-typed `Request` (`#[serde(deny_unknown_fields)]`)
//!   and explicit entrypoint field schema (`AppInfo`), validated at `Load` time against the
//!   package's `cozy.package/1` manifest *before* any checkpoint download or open so an advertised
//!   field can never be silently dropped (`cr-356`).
//! - `cozy-runtime` owns one shared host: warm cache (`ConstructionWarmCache` + RAII lease via
//!   `WarmRunner::ModelApp`), non-VMM demotion policy (`Runner::supports_host_ram_demotion`),
//!   cancel/error policy (`cr-358`), unified 1-based progress, host `num_images` batching, and
//!   spool output custody.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde::de::DeserializeOwned;
use serde_json::Value;
use strassen::adapter::{AttentionBackend, InferenceProfile, LoraSet, QuantPolicy};
use strassen::engine::Engine;
use strassen::internal::tokenizer::Tokenizer;
use strassen::{DenoiseGeometry, Error, Result};
use tensorfs::store::{Checkpoint, ObjectFetcher};

use crate::dispatch::ResolvedModel;
use crate::face_identity_app::FaceIdentityBindings;
use crate::llm_client::{LlmClientConfig, LlmHiddenStateQuery, SharedLlmClientCache};
use crate::media_io::{ImageFormat, StagedInputError, StagedInputs};
use crate::server::{GeneratedImage, OutputSchema, send_progress_frame};
use crate::warm_cache::{ConstructionWarmCache, WarmRunnerKey};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::{SharedFlux2VaeCache, WarmRunner};

// ============================================================================
// Host Envelope & Engine System Fields
// ============================================================================

/// Host-injected attention-kernel pin fields (`ExecutorSession::apply_attention_kernel_pin`) and
/// Engine `SYSTEM_FIELDS` (`crates/engine/src/runs/inputs.rs`) that the host or Engine may forward
/// alongside any callable's request payload.
///
/// Centralized in one place (`cr-362`) so every `ModelApp` wire schema can keep strict
/// `#[serde(deny_unknown_fields)]` for arbitrary unknown keys while uniformly accepting host pin
/// and Engine system metadata.
pub const HOST_ENVELOPE_FIELDS: &[&str] = &[
    "profile",
    "attention_backend",
    "attention_kernel",
    "lora_mode",
    "edit_frame",
    "face_identity",
];

/// Return a shallow copy of `payload` with unconsumed [`HOST_ENVELOPE_FIELDS`] stripped while
/// keeping every field listed in `consumed_fields` AND every non-host field intact so
/// `#[serde(deny_unknown_fields)]` still refuses arbitrary unknown keys loudly.
///
/// For each stripped field that carries a non-null, non-blank value, emits a
/// `{"field", "kind": "ignored", "reason"}` adjustment warning (`cr-378` RT-15).
pub fn strip_unconsumed_host_fields_with_adjustments(
    payload: &Value,
    consumed_fields: &[&str],
    family: &str,
    entrypoint: &str,
) -> (Value, Vec<Value>) {
    let Some(obj) = payload.as_object() else {
        return (payload.clone(), Vec::new());
    };
    let mut filtered = serde_json::Map::with_capacity(obj.len());
    let mut adjustments = Vec::new();
    for (k, v) in obj {
        if HOST_ENVELOPE_FIELDS.contains(&k.as_str()) && !consumed_fields.contains(&k.as_str()) {
            let is_empty = v.is_null() || matches!(v, Value::String(s) if s.trim().is_empty());
            if !is_empty {
                let target = if entrypoint.is_empty() {
                    family.to_owned()
                } else {
                    format!("{family}/{entrypoint}")
                };
                adjustments.push(serde_json::json!({
                    "field": k,
                    "kind": "ignored",
                    "reason": format!("field `{k}` is not supported by `{target}` and was ignored"),
                }));
            }
            continue;
        }
        filtered.insert(k.clone(), v.clone());
    }
    (Value::Object(filtered), adjustments)
}

/// Return a shallow copy of `payload` with unconsumed [`HOST_ENVELOPE_FIELDS`] stripped while
/// keeping every field listed in `consumed_fields` AND every non-host field intact so
/// `#[serde(deny_unknown_fields)]` still refuses arbitrary unknown keys loudly.
pub fn strip_unconsumed_host_fields(payload: &Value, consumed_fields: &[&str]) -> Value {
    strip_unconsumed_host_fields_with_adjustments(payload, consumed_fields, "", "").0
}

// ============================================================================
// App Metadata & Load-Time Manifest Field Validation
// ============================================================================

/// Schema for a single entrypoint accepted by a [`ModelApp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntrypointSchema {
    /// Canonical entrypoint name matching `cozy.package/1` `functions[*].name`.
    pub name: &'static str,
    /// Optional legacy aliases accepted at Invoke/PrepareRequest time (e.g. `""`, `"upscale"`).
    pub aliases: &'static [&'static str],
    /// Exact field names accepted by this entrypoint's typed `Request`.
    pub fields: &'static [&'static str],
}

impl EntrypointSchema {
    /// Returns `true` if `ep` matches this entrypoint's canonical name or any legacy alias.
    pub fn matches_entrypoint(&self, ep: &str) -> bool {
        self.name == ep || self.aliases.contains(&ep)
    }

    /// Returns `true` if `field` is accepted by this entrypoint's typed `Request`.
    pub fn accepts_field(&self, field: &str) -> bool {
        self.fields.contains(&field)
    }
}

/// Static capabilities and schema declared by a [`ModelApp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppInfo {
    /// Canonical family slug matching `cozy.package/1` `"family"` and `ModelFamily::as_str()`.
    pub family: &'static str,
    /// Supported entrypoints and their accepted manifest field lists.
    pub entrypoints: &'static [EntrypointSchema],
    /// Whether this app's runner supports host-RAM demotion (`false` for non-VMM runners such as
    /// `BiRefNet`, `UpscaleDat2`, and `FaceIdentity`).
    pub supports_host_ram_demotion: bool,
    /// Supported multi-GPU parallel degrees (defaults to `&[1]`).
    pub parallel_degrees: &'static [usize],
    /// Optional latent-space identifier when the app supports live step previews.
    pub latent_space: Option<&'static str>,
}

/// Validate a flat list of manifest-declared field names against `info`.
///
/// Refuses cleanly in one line if any declared field is absent from every entrypoint's accepted
/// `Request` fields.
pub fn validate_manifest_fields_against_info(
    info: &AppInfo,
    declared: &[String],
) -> std::result::Result<(), String> {
    for field in declared {
        let accepted = info
            .entrypoints
            .iter()
            .any(|ep| ep.accepts_field(field.as_str()));
        if !accepted {
            return Err(format!(
                "manifest for family `{}` declares field `{}` which `{}`'s typed Request does not accept",
                info.family, field, info.family
            ));
        }
    }
    Ok(())
}

/// Validate one entrypoint's manifest-declared field names against `info`.
///
/// Host-owned `"quantize"` entrypoints are skipped cleanly.
pub fn validate_entrypoint_manifest_fields(
    info: &AppInfo,
    entrypoint: &str,
    declared: &[String],
) -> std::result::Result<(), String> {
    if entrypoint == "quantize" {
        return Ok(());
    }
    let Some(schema) = info
        .entrypoints
        .iter()
        .find(|ep| ep.matches_entrypoint(entrypoint))
    else {
        return Err(format!(
            "manifest for family `{}` declares unknown entrypoint `{entrypoint}`",
            info.family
        ));
    };
    for field in declared {
        if !schema.accepts_field(field.as_str()) {
            return Err(format!(
                "manifest for family `{}` entrypoint `{entrypoint}` declares field `{}` which its typed Request does not accept",
                info.family, field
            ));
        }
    }
    Ok(())
}

/// Validate an entire `cozy.package/1` package interface JSON document against `info` at `Load`
/// time *before* any checkpoint download or weight load.
pub fn validate_package_interface_against_info(
    info: &AppInfo,
    interface_doc: &Value,
) -> std::result::Result<(), String> {
    let Some(functions) = interface_doc.get("functions").and_then(Value::as_array) else {
        return Ok(());
    };
    for func in functions {
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        // Host-owned derive/quantize and package lane-builder entrypoints (`accelerator: false`,
        // `cozy_runtime.derive.*`, `*.lanes`, or `weights_outputs` producing model manifests) are
        // not inference entrypoints dispatched by `ModelApp`.
        let is_weights_derive = name == "quantize"
            || func
                .get("weights_outputs")
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty())
            || func
                .get("invocable")
                .and_then(|inv| inv.get("module"))
                .and_then(Value::as_str)
                .is_some_and(|m| m.starts_with("cozy_runtime.derive.") || m.ends_with(".lanes"));
        if is_weights_derive {
            continue;
        }
        let declared: Vec<String> = func
            .get("request")
            .and_then(|r| r.get("fields"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|f| f.get("name").and_then(Value::as_str).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        validate_entrypoint_manifest_fields(info, name, &declared)?;
    }
    Ok(())
}

// ============================================================================
// Runner Trait & Warm Cache Adapter
// ============================================================================

/// Warm model runner owned by the host's [`ConstructionWarmCache`] (`cr-362`).
pub trait Runner: Any + Send + 'static {
    /// Return every `strassen::engine::Engine` owned by this runner so `vram_authority` and
    /// cross-lane demotion see live GPU residency while warm or leased.
    fn engines(&self) -> Vec<Arc<Engine>>;

    /// Returns `true` when this runner's weights are VMM-backed and can be cleanly demoted to
    /// host RAM (`Command::Map(Level::Ram)`). Non-VMM runners (`BiRefNet`, `UpscaleDat2`,
    /// `FaceIdentity`) return `false` so demotion drops them to free 100% of GPU memory.
    fn supports_host_ram_demotion(&self) -> bool {
        true
    }

    /// Hot-swap runtime LoRAs on this warm runner (no-op for apps without LoRA support).
    fn set_loras(&mut self, _set: Option<Arc<LoraSet>>) -> Result<()> {
        Ok(())
    }

    /// Release ephemeral GPU scratch buffers, step states, and captured graphs WITHOUT unmapping
    /// resident VMM weight pages (called on recoverable OOM so warm weights remain resident when
    /// they fit, `cr-378` RT-4).
    fn release_scratch(&mut self);

    /// Demote this runner to host RAM (`Command::Map(Level::Ram)`): release ephemeral scratch
    /// buffers AND reclaim every owned VMM engine's mapped weight pages (`cr-378` RT-4).
    fn demote(&mut self) {
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let engines = self.engines();
        self.release_scratch();
        #[cfg(any(feature = "cuda", feature = "metal"))]
        for engine in engines {
            let _ = engine.reclaim_own_vmm_weights();
        }
    }

    /// Type-erased mutable access for blanket [`ErasedModelApp`] downcasting.
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// Consume the boxed runner into `Box<dyn Any + Send>` for warm-cache downcasting.
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send>;
}

/// Type-erased wrapper stored inside [`WarmRunner::ModelApp`] so any [`ModelApp::Runner`]
/// participates in `ConstructionWarmCache`, `WarmLease`, `WarmCacheDemoter`, and `vram_authority`
/// without adding per-family enum variants to `warm_cache.rs`.
pub(crate) struct WarmModelAppRunner(pub(crate) Box<dyn Runner>);

impl WarmModelAppRunner {
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn release_scratch(&mut self) {
        self.0.release_scratch();
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn demote(&mut self) {
        self.0.demote();
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn engines(&self) -> Vec<Arc<Engine>> {
        self.0.engines()
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn supports_host_ram_demotion(&self) -> bool {
        self.0.supports_host_ram_demotion()
    }

    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn downcast_mut<R: Runner>(&mut self) -> Option<&mut R> {
        self.0.as_any_mut().downcast_mut::<R>()
    }
}

// ============================================================================
// Binding, LoadCtx, RunCtx, Policies, and Outputs
// ============================================================================

/// Read-only view of a loaded construction's bound checkpoints and resolved model metadata passed
/// into [`ModelApp::key`], [`ModelApp::load`], and [`ModelApp::run`].
pub struct AppBinding<'a> {
    pub variant_name: &'a str,
    pub model: &'a ResolvedModel,
    pub primary_checkpoint: Arc<Checkpoint>,
    pub vae_checkpoint: Option<Arc<Checkpoint>>,
    pub vae_explicit: bool,
    pub text_connector_checkpoint: Option<Arc<Checkpoint>>,
    pub audio_vae_checkpoint: Option<Arc<Checkpoint>>,
    pub vocoder_checkpoint: Option<Arc<Checkpoint>>,
    pub connectors_checkpoint: Option<Arc<Checkpoint>>,
    pub latent_upsampler_checkpoint: Option<Arc<Checkpoint>>,
    pub pdd8_checkpoint: Option<Arc<Checkpoint>>,
    pub regenerate_lora_checkpoint: Option<Arc<Checkpoint>>,
    pub flash_vsr_checkpoint: Option<Arc<Checkpoint>>,
    pub slots: Vec<(&'a str, Arc<Checkpoint>)>,
    /// Optional per-slot TensorFS store paths matching `LoadedSlot.store_path`.
    pub slot_store_paths: BTreeMap<&'a str, Option<&'a Path>>,
    /// Optional per-slot snapshot paths matching `LoadedSlot.snapshot_path`.
    pub slot_snapshot_paths: BTreeMap<&'a str, Option<&'a Path>>,
    /// Slot names explicitly unbound on this `Invoke` (`invoke.sources.get(k) == Some("")`).
    pub unbound_slots: BTreeSet<String>,
    /// Structured `(code, reason)` map from `Invoke.unbound` for rich per-invoke refusal messages.
    pub invoke_unbound: &'a BTreeMap<String, (String, String)>,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub tokenizer_2: Option<Arc<Tokenizer>>,
    pub face_identity_bindings: &'a FaceIdentityBindings,
    pub upsampler_binding: Option<&'a (PathBuf, Option<PathBuf>, String)>,
    pub edit_upsampler_binding: Option<&'a (PathBuf, Option<PathBuf>, String)>,
    pub expander_binding: Option<&'a (PathBuf, Option<PathBuf>, String, Arc<Checkpoint>)>,
    pub magic_prompt_lora_binding: Option<&'a (PathBuf, Option<PathBuf>, String, Arc<Checkpoint>)>,
    pub store_root: Option<&'a Path>,
    pub invoke_sources: &'a BTreeMap<String, String>,
    pub invoke_store: Option<&'a Path>,
    pub object_fetcher: Option<Arc<dyn ObjectFetcher>>,
}

fn slot_leaf_name(slot: &str) -> &str {
    slot.rsplit('.').next().unwrap_or(slot)
}

impl AppBinding<'_> {
    /// Returns `true` when `slot_name` (or its leaf segment) was explicitly unbound on this invoke.
    pub fn is_slot_unbound(&self, slot_name: &str) -> bool {
        self.unbound_slots.contains(slot_name)
            || self.unbound_slots.contains(slot_leaf_name(slot_name))
    }

    /// Returns `true` when any explicitly unbound slot matches `leaf` directly or has `leaf` as
    /// its final dot-separated segment (e.g. `"image.models.upsampler"` matches `"upsampler"`).
    pub fn is_slot_leaf_unbound(&self, leaf: &str) -> bool {
        self.unbound_slots
            .iter()
            .any(|u| u == leaf || slot_leaf_name(u) == leaf)
    }

    /// Iterate over active (non-unbound) checkpoint slots as `(slot_name, &Arc<Checkpoint>)`.
    pub fn active_slots(&self) -> impl Iterator<Item = (&str, &Arc<Checkpoint>)> {
        self.slots
            .iter()
            .filter(|(k, _)| !self.is_slot_unbound(k))
            .map(|(k, ck)| (*k, ck))
    }

    /// Select active `(dit, vae)` checkpoints matching `server.rs::select_active_dit_and_vae`
    /// verbatim (`"model"` when `turbo == true`, `"full"` when `turbo == false`, plus unbound
    /// explicit-VAE fallback to `active_dit`'s bundled `"vae"` component).
    pub fn select_dit_and_vae(&self, turbo: bool) -> (Arc<Checkpoint>, Option<Arc<Checkpoint>>) {
        let find_bound = |leaf: &str| -> Option<Arc<Checkpoint>> {
            self.active_slots()
                .find(|(k, _)| slot_leaf_name(k) == leaf)
                .map(|(_, ck)| Arc::clone(ck))
        };
        let bound_model = find_bound("model");
        let bound_full = find_bound("full");
        let active_dit = if turbo {
            bound_model
                .or(bound_full)
                .unwrap_or_else(|| Arc::clone(&self.primary_checkpoint))
        } else {
            bound_full
                .or(bound_model)
                .unwrap_or_else(|| Arc::clone(&self.primary_checkpoint))
        };

        let active_vae = if self.vae_explicit {
            let explicit_bound = self
                .active_slots()
                .find(|(k, _)| {
                    let leaf = slot_leaf_name(k).to_ascii_lowercase();
                    matches!(leaf.as_str(), "vae" | "video_vae" | "vae_decoder")
                })
                .map(|(_, ck)| Arc::clone(ck));
            explicit_bound
                .or_else(|| {
                    (active_dit.header().component("vae").is_some())
                        .then(|| Arc::clone(&active_dit))
                })
                .or_else(|| self.vae_checkpoint.clone())
        } else if active_dit.header().component("vae").is_some() {
            Some(Arc::clone(&active_dit))
        } else {
            self.vae_checkpoint.clone()
        };

        (active_dit, active_vae)
    }

    /// Find any bound active checkpoint matching `sha256` across `primary_checkpoint`,
    /// `vae_checkpoint`, and `active_slots()`.
    pub fn find_checkpoint_by_sha(&self, sha256: &str) -> Option<Arc<Checkpoint>> {
        if self.primary_checkpoint.id().sha256 == sha256 {
            return Some(Arc::clone(&self.primary_checkpoint));
        }
        if let Some(vae) = self.vae_checkpoint.as_ref()
            && vae.id().sha256 == sha256
        {
            return Some(Arc::clone(vae));
        }
        self.active_slots()
            .find(|(_, ck)| ck.id().sha256 == sha256)
            .map(|(_, ck)| Arc::clone(ck))
    }

    /// Return the TensorFS store path recorded for a bound slot, if any.
    pub fn slot_store_path(&self, slot_name: &str) -> Option<&Path> {
        self.slot_store_paths.get(slot_name).copied().flatten()
    }

    /// Return the first available TensorFS store path from any bound slot.
    pub fn any_slot_store_path(&self) -> Option<&Path> {
        self.slot_store_paths.values().copied().flatten().next()
    }

    /// Return the `(snapshot_path, store_path)` recorded for the bound slot backing
    /// `self.primary_checkpoint`, if any (used by embedded prompt-upsampler fallbacks such as
    /// `p-h3-image`).
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub fn primary_snapshot_and_store(&self) -> Option<(PathBuf, Option<PathBuf>)> {
        self.slots.iter().find_map(|(k, ck)| {
            let same_ckpt = Arc::ptr_eq(ck, &self.primary_checkpoint)
                || ck.id().sha256 == self.primary_checkpoint.id().sha256;
            if !same_ckpt {
                return None;
            }
            let snap = self.slot_snapshot_paths.get(k).copied().flatten()?;
            let store = self
                .slot_store_path(k)
                .or(self.store_root)
                .map(Path::to_path_buf);
            Some((snap.to_path_buf(), store))
        })
    }

    /// Lazily open any bound per-invoke `weights: true` checkpoints delivered in `invoke_sources`
    /// (such as `on_demand` prompt expanders), skipping slots already bound or marked unbound.
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub fn open_invoke_source_checkpoints(&self) -> Result<Vec<(String, Arc<Checkpoint>)>> {
        crate::server::open_invoke_source_checkpoints_from_binding(self)
    }
}

/// Metadata available during `PrepareRequest` before device execution.
pub struct PrepareMeta<'a> {
    pub application: &'a str,
    pub variant_name: &'a str,
    pub block_count: usize,
    pub residency_mode: Option<Value>,
    pub output_schema: Option<&'a OutputSchema>,
}

/// Execution policies resolved once by the host from the request/profile and device caps.
#[derive(Debug, Clone)]
pub struct RunPolicies {
    pub device: i32,
    pub vram_budget_bytes: u64,
    pub vram_cap_bytes: Option<u64>,
    pub sidecar_path: PathBuf,
    pub profile: InferenceProfile,
    pub attention_backend: Option<AttentionBackend>,
    pub quant_policy: QuantPolicy,
}

/// Context passed into [`ModelApp::key`] and [`ModelApp::load`].
pub struct LoadCtx<'a> {
    pub device: i32,
    pub vram_budget_bytes: u64,
    pub vram_cap_bytes: Option<u64>,
    pub sidecar_path: &'a Path,
    pub quant_policy: QuantPolicy,
}

/// RAII temporary working directory under `invoke.scratch` / `invoke.spool` that removes itself
/// deterministically on drop (even on early error, cancellation, or panic).
pub struct ScopedWorkDir(PathBuf);

impl ScopedWorkDir {
    #[inline]
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScopedWorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Unified host runtime context passed into [`ModelApp::run`].
///
/// Owns cooperative cancellation, unified 1-based progress emission, structured run warnings,
/// resolved policies, shared component caches, and host `num_images` batching.
pub struct RunCtx<'a> {
    request_id: &'a str,
    entrypoint: &'a str,
    cancel: Arc<AtomicBool>,
    writer: &'a mut (dyn Write + Send),
    io_error: Option<std::io::Error>,
    last_progress_at: Instant,
    warnings: Vec<Value>,
    policies: RunPolicies,
    binding: &'a AppBinding<'a>,
    #[cfg(any(feature = "cuda", feature = "metal"))]
    shared_flux2_vae: Option<&'a SharedFlux2VaeCache>,
    target_devices: &'a [i32],
    #[cfg(feature = "cuda")]
    ulysses_runtime: Option<Arc<crate::ulysses_runtime::UlyssesRuntime>>,
    llm_cfg: Option<&'a LlmClientConfig>,
    llm_cache: Option<&'a SharedLlmClientCache>,
    precomputed_override: Option<&'a Path>,
    scratch_base: Option<&'a Path>,
}

impl<'a> RunCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        request_id: &'a str,
        entrypoint: &'a str,
        cancel: Arc<AtomicBool>,
        writer: &'a mut (dyn Write + Send),
        policies: RunPolicies,
        binding: &'a AppBinding<'a>,
    ) -> Self {
        Self {
            request_id,
            entrypoint,
            cancel,
            writer,
            io_error: None,
            last_progress_at: Instant::now(),
            warnings: Vec::new(),
            policies,
            binding,
            #[cfg(any(feature = "cuda", feature = "metal"))]
            shared_flux2_vae: None,
            target_devices: &[],
            #[cfg(feature = "cuda")]
            ulysses_runtime: None,
            llm_cfg: None,
            llm_cache: None,
            precomputed_override: None,
            scratch_base: None,
        }
    }

    pub fn with_scratch_base(mut self, base: &'a Path) -> Self {
        self.scratch_base = Some(base);
        self
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub fn with_shared_flux2_vae(mut self, cache: &'a SharedFlux2VaeCache) -> Self {
        self.shared_flux2_vae = Some(cache);
        self
    }

    pub fn with_target_devices(mut self, target_devices: &'a [i32]) -> Self {
        self.target_devices = target_devices;
        self
    }

    #[cfg(feature = "cuda")]
    pub fn with_ulysses_runtime(
        mut self,
        runtime: Arc<crate::ulysses_runtime::UlyssesRuntime>,
    ) -> Self {
        self.ulysses_runtime = Some(runtime);
        self
    }

    pub fn with_llm(
        mut self,
        cfg: &'a LlmClientConfig,
        cache: Option<&'a SharedLlmClientCache>,
        precomputed_override: Option<&'a Path>,
    ) -> Self {
        self.llm_cfg = Some(cfg);
        self.llm_cache = cache;
        self.precomputed_override = precomputed_override;
        self
    }

    #[inline]
    pub fn request_id(&self) -> &'a str {
        self.request_id
    }

    #[inline]
    pub fn entrypoint(&self) -> &'a str {
        self.entrypoint
    }

    #[inline]
    pub fn binding(&self) -> &'a AppBinding<'a> {
        self.binding
    }

    #[inline]
    pub fn policies(&self) -> &RunPolicies {
        &self.policies
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    #[inline]
    pub fn shared_flux2_vae(&self) -> Option<&'a SharedFlux2VaeCache> {
        self.shared_flux2_vae
    }

    #[inline]
    pub fn target_devices(&self) -> &'a [i32] {
        self.target_devices
    }

    #[cfg(feature = "cuda")]
    #[inline]
    pub fn ulysses_runtime(&self) -> Option<Arc<crate::ulysses_runtime::UlyssesRuntime>> {
        self.ulysses_runtime.clone()
    }

    #[inline]
    pub fn llm_cfg(&self) -> Option<&'a LlmClientConfig> {
        self.llm_cfg
    }

    #[inline]
    pub fn llm_cache(&self) -> Option<&'a SharedLlmClientCache> {
        self.llm_cache
    }

    #[inline]
    pub fn precomputed_override(&self) -> Option<&'a Path> {
        self.precomputed_override
    }

    /// Allocate an exclusively-owned, non-predictable RAII working directory under the invoke's
    /// scratch/spool root (automatically removed on drop).
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub fn create_work_dir(&self) -> Result<ScopedWorkDir> {
        let base = self
            .scratch_base
            .ok_or_else(|| Error::Config("RunCtx missing scratch/spool base directory".into()))?;
        let dir = crate::server::create_unique_work_dir_pub(base).map_err(Error::Io)?;
        Ok(ScopedWorkDir(dir))
    }

    #[inline]
    pub fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }

    /// Emit one **1-based** progress frame on the host IPC stream (`done` clamped to `>= 1`).
    pub fn progress(
        &mut self,
        stage: &str,
        done: u64,
        total: u64,
        step_ms: Option<f64>,
        global_step: u64,
    ) -> Result<()> {
        if self.is_cancelled() {
            return Ok(());
        }
        let elapsed_ms = step_ms.unwrap_or_else(|| {
            let ms = self.last_progress_at.elapsed().as_secs_f64() * 1000.0;
            self.last_progress_at = Instant::now();
            ms
        });
        let one_based_done = done.max(1);
        let one_based_total = total.max(one_based_done);
        let one_based_global = global_step.max(1);
        if let Err(err) = send_progress_frame(
            &mut self.writer,
            self.request_id,
            stage,
            one_based_done,
            one_based_total,
            elapsed_ms,
            one_based_global,
        ) {
            self.cancel.store(true, Ordering::Release);
            self.io_error = Some(err);
            return Err(Error::Io(self.io_error.take().expect("io_error just set")));
        }
        Ok(())
    }

    /// Record a structured adjustment/warning to be attached to the run record.
    pub fn warn(&mut self, adjustment: Value) {
        self.warnings.push(adjustment);
    }

    /// Drain all warnings accumulated during this run.
    pub fn take_warnings(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.warnings)
    }

    /// Take any deferred I/O error observed while writing IPC progress frames.
    pub fn take_io_error(&mut self) -> Option<std::io::Error> {
        self.io_error.take()
    }

    /// Mutable reference to the underlying IPC writer (for adapters transitioning from legacy
    /// `W: Write` entrypoints into `RunCtx`).
    pub fn writer_mut(&mut self) -> &mut (dyn Write + Send) {
        self.writer
    }

    /// Host-owned `num_images` batch loop (`seed + i` with cooperative cancel checks before and
    /// after each item).
    ///
    /// Closure returns `Ok(Some(item))` when produced, or `Ok(None)` if cancelled mid-item.
    pub fn run_batch<T, F>(
        &mut self,
        num_images: u32,
        base_seed: u64,
        mut f: F,
    ) -> Result<(Vec<T>, bool)>
    where
        F: FnMut(u32, u64, &mut Self) -> Result<Option<T>>,
    {
        let count = num_images.max(1);
        let mut out = Vec::with_capacity(count as usize);
        for idx in 0..count {
            if self.is_cancelled() {
                return Ok((Vec::new(), true));
            }
            let item_seed = base_seed.wrapping_add(u64::from(idx));
            match f(idx, item_seed, self)? {
                Some(item) => out.push(item),
                None => return Ok((Vec::new(), true)),
            }
            if self.is_cancelled() {
                return Ok((Vec::new(), true));
            }
        }
        Ok((out, false))
    }
}

/// One encoded image item returned inside [`AppOutputs::ImageCollection`].
#[derive(Debug, Clone)]
pub struct AppImageItem {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub extra_fields: BTreeMap<String, Value>,
}

/// Optional sidecar binary artifact spooled alongside a video output (e.g. MiniMax-H3 `AVContext`
/// v3 `tensor-av_context.safetensors`).
#[derive(Debug, Clone)]
pub struct AppSidecarArtifact {
    pub output_id: String,
    pub ref_name: String,
    pub spool_filename: String,
    pub kind: String,
    pub media_type: String,
    pub bytes: Vec<u8>,
    pub extra_fields: BTreeMap<String, Value>,
}

/// Typed outputs produced by [`ModelApp::run`] for unified host spool serialization.
#[derive(Debug, Clone)]
pub enum AppOutputs {
    /// Run was cooperatively cancelled before completion.
    Cancelled { peak_vram_bytes: u64 },
    /// Single image artifact (used by `birefnet`, `upscale-dat2`, `face-identity/refine_faces`,
    /// `face-identity/swap_face`, etc.).
    SingleImage {
        bytes: Vec<u8>,
        media_type: &'static str,
        width: u32,
        height: u32,
        has_alpha: bool,
        extra_doc_fields: BTreeMap<String, Value>,
        peak_vram_bytes: u64,
    },
    /// Zero or more image artifacts with per-image metadata and extra top-level result document
    /// fields (used by `face-identity/extract_faces`, etc.).
    ImageCollection {
        images: Vec<AppImageItem>,
        media_type: &'static str,
        extra_doc_fields: BTreeMap<String, Value>,
        peak_vram_bytes: u64,
    },
    /// One or more generated images with generation metadata (used by `flux2`, `sdxl`, `anima`,
    /// `fibo-2`, `flux3-klein`, `hidream-o1`, `qwen-image-2`, etc.).
    GeneratedImages {
        images: Vec<GeneratedImage>,
        format: ImageFormat,
        prompt: String,
        width: u32,
        height: u32,
        steps: usize,
        guidance_scale: f32,
        seed: u64,
        peak_vram_bytes: u64,
    },
    /// Encoded video artifact (`<spool>/video-0`) with optional sidecar artifacts and exact
    /// per-family `video` & top-level `result.canonical` metadata fields (used by `ltx25`,
    /// `hy-nomas`, `kandinsky-6`, `minimax-h3`, `orbit`, `relay-vsr`).
    Video {
        bytes: Vec<u8>,
        media_type: &'static str,
        width: u32,
        height: u32,
        model_override: Option<String>,
        video_fields: BTreeMap<String, Value>,
        sidecars: Vec<AppSidecarArtifact>,
        extra_doc_fields: BTreeMap<String, Value>,
        peak_vram_bytes: u64,
    },
}

impl AppOutputs {
    pub fn peak_vram_bytes(&self) -> u64 {
        match self {
            Self::Cancelled { peak_vram_bytes }
            | Self::SingleImage { peak_vram_bytes, .. }
            | Self::ImageCollection { peak_vram_bytes, .. }
            | Self::GeneratedImages { peak_vram_bytes, .. }
            | Self::Video { peak_vram_bytes, .. } => *peak_vram_bytes,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled { .. })
    }
}

/// Prepared request bundle returned by [`ErasedModelApp::parse_prepared`].
pub struct PreparedAppRequest {
    pub request: Box<dyn Any + Send>,
    pub geometry: Option<DenoiseGeometry>,
    pub features: BTreeMap<String, Value>,
    pub adjustments: Vec<Value>,
    pub pre_encode_query: Option<LlmHiddenStateQuery>,
    pub variant_name: Option<String>,
}

// ============================================================================
// ModelApp Trait, ErasedModelApp Blanket Impl, and AppRegistry
// ============================================================================

/// Strongly-typed model application contract implemented per model family (`cr-362`).
pub trait ModelApp: Send + Sync + 'static {
    /// Canonical family slug matching `cozy.package/1` `"family"` and `ModelFamily::as_str()`.
    const FAMILY: &'static str;

    /// Strongly-typed request payload (`#[serde(deny_unknown_fields)]` enforced on the wire).
    type Request: DeserializeOwned + Send + 'static;

    /// Resident warm runner cached by the host across consecutive `Invoke` calls.
    type Runner: Runner;

    /// Static app capabilities and per-entrypoint manifest field schema.
    fn info() -> AppInfo;

    /// Validate that every field declared by a package manifest is accepted by `Self::Request`.
    fn validate_manifest_fields(declared: &[String]) -> std::result::Result<(), String> {
        validate_manifest_fields_against_info(&Self::info(), declared)
    }

    /// Parse and validate an `(entrypoint, payload)` into `Self::Request`, returning the typed
    /// request plus any structured adjustments (warnings) and optional pre-encode query.
    fn parse_request(
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        meta: &PrepareMeta<'_>,
    ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String>;

    /// Resolve staged file references for a previously prepared `Request` at `Invoke` time.
    fn resolve_inputs(
        req: &mut Self::Request,
        staged: &StagedInputs,
    ) -> std::result::Result<(), StagedInputError>;

    /// Optional denoise geometry for VRAM pressure planning
    /// (`effective_verified_peak_vram_for_geometry`) and opportunistic TE preservation heuristics.
    /// Non-diffusion apps return `None`.
    fn denoise_geometry(_req: &Self::Request) -> Option<DenoiseGeometry> {
        None
    }

    /// Optional per-request variant label override (e.g. MiniMax-H3 reporting
    /// `"minimax-h3-ref2va"` on Ref2VA/Orbit calls instead of `"minimax-h3-fl2va"` on spool
    /// outputs and invoke error messages).
    fn active_variant_name(_req: &Self::Request, _fallback: &str) -> Option<String> {
        None
    }

    /// Produce summary features returned in `PrepareRequest`.
    fn summary_features(req: &Self::Request, meta: &PrepareMeta<'_>) -> BTreeMap<String, Value>;

    /// Optional pre-load validation hook called by the host right BEFORE `acquire_typed_lease` /
    /// `Self::load` so missing per-request adapters or required components fail fast before
    /// allocating multi-gigabyte DiT/VAE weights on GPU.
    fn validate_before_load(_bind: &AppBinding<'_>, _req: &Self::Request) -> Result<()> {
        Ok(())
    }

    /// Compute the deterministic warm-cache key for `(bind, req, ctx)`.
    fn key(bind: &AppBinding<'_>, req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey;

    /// Construct a fresh warm runner on cache miss.
    fn load(bind: &AppBinding<'_>, key: &WarmRunnerKey, ctx: &LoadCtx<'_>) -> Result<Self::Runner>;

    /// Execute the request against the leased warm runner using the host's [`RunCtx`].
    fn run(
        runner: &mut Self::Runner,
        req: Self::Request,
        ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs>;
}

/// Error returned by [`ErasedModelApp::resolve_prepared_inputs`] (`cr-378` RT-6).
#[derive(Debug)]
pub enum ResolvePreparedError {
    /// A staged input reference could not be resolved from `Invoke.inputs`.
    NotStaged(StagedInputError),
    /// The type-erased prepared request did not belong to this [`ModelApp`].
    TypeMismatch(String),
}

/// Object-safe host dispatch seam derived automatically via blanket impl for every [`ModelApp`].
pub trait ErasedModelApp: Send + Sync {
    fn family(&self) -> &'static str;
    fn info(&self) -> AppInfo;
    fn validate_manifest_fields(&self, declared: &[String]) -> std::result::Result<(), String>;
    fn validate_package_interface(&self, interface_doc: &Value) -> std::result::Result<(), String>;

    fn parse_prepared(
        &self,
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        meta: &PrepareMeta<'_>,
    ) -> std::result::Result<PreparedAppRequest, String>;

    fn resolve_prepared_inputs(
        &self,
        req: &mut (dyn Any + Send),
        staged: &StagedInputs,
    ) -> std::result::Result<(), ResolvePreparedError>;

    /// Recompute [`DenoiseGeometry`] from a typed request after staged inputs have been resolved
    /// (so reference-image dimensions can be probed via lightweight header inspection before VRAM
    /// pressure planning).
    fn denoise_geometry_erased(
        &self,
        req: &(dyn Any + Send),
    ) -> std::result::Result<Option<DenoiseGeometry>, String>;

    fn invoke_erased(
        &self,
        bind: &AppBinding<'_>,
        warm_cache: &ConstructionWarmCache,
        req: Box<dyn Any + Send>,
        load_ctx: &LoadCtx<'_>,
        run_ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs>;
}

impl<A: ModelApp> ErasedModelApp for A {
    fn family(&self) -> &'static str {
        A::FAMILY
    }

    fn info(&self) -> AppInfo {
        A::info()
    }

    fn validate_manifest_fields(&self, declared: &[String]) -> std::result::Result<(), String> {
        A::validate_manifest_fields(declared)
    }

    fn validate_package_interface(&self, interface_doc: &Value) -> std::result::Result<(), String> {
        validate_package_interface_against_info(&A::info(), interface_doc)
    }

    fn parse_prepared(
        &self,
        entrypoint: &str,
        payload: &Value,
        staged: &StagedInputs,
        meta: &PrepareMeta<'_>,
    ) -> std::result::Result<PreparedAppRequest, String> {
        let info = A::info();
        let Some(matched_ep) = info
            .entrypoints
            .iter()
            .find(|ep| ep.matches_entrypoint(entrypoint))
        else {
            let known: Vec<&str> = info.entrypoints.iter().map(|ep| ep.name).collect();
            return Err(format!(
                "unknown entrypoint `{entrypoint}` for family `{}` (supported: {})",
                info.family,
                known.join(", ")
            ));
        };
        let consumed: Vec<&str> = HOST_ENVELOPE_FIELDS
            .iter()
            .copied()
            .filter(|field| matched_ep.accepts_field(field))
            .collect();
        let (sanitized, mut host_adjustments) = strip_unconsumed_host_fields_with_adjustments(
            payload,
            &consumed,
            info.family,
            entrypoint,
        );
        let (typed, mut adjustments, pre_encode_query) =
            A::parse_request(entrypoint, &sanitized, staged, meta)?;
        host_adjustments.append(&mut adjustments);
        let geometry = A::denoise_geometry(&typed);
        let features = A::summary_features(&typed, meta);
        let variant_name = A::active_variant_name(&typed, meta.variant_name);
        Ok(PreparedAppRequest {
            request: Box::new(typed),
            geometry,
            features,
            adjustments: host_adjustments,
            pre_encode_query,
            variant_name,
        })
    }

    fn resolve_prepared_inputs(
        &self,
        req: &mut (dyn Any + Send),
        staged: &StagedInputs,
    ) -> std::result::Result<(), ResolvePreparedError> {
        let Some(typed) = req.downcast_mut::<A::Request>() else {
            return Err(ResolvePreparedError::TypeMismatch(format!(
                "mismatched prepared request type for app `{}`",
                A::FAMILY
            )));
        };
        A::resolve_inputs(typed, staged).map_err(ResolvePreparedError::NotStaged)
    }

    fn denoise_geometry_erased(
        &self,
        req: &(dyn Any + Send),
    ) -> std::result::Result<Option<DenoiseGeometry>, String> {
        let Some(typed) = req.downcast_ref::<A::Request>() else {
            return Err(format!(
                "mismatched prepared request type for app `{}`",
                A::FAMILY
            ));
        };
        Ok(A::denoise_geometry(typed))
    }

    fn invoke_erased(
        &self,
        bind: &AppBinding<'_>,
        warm_cache: &ConstructionWarmCache,
        req: Box<dyn Any + Send>,
        load_ctx: &LoadCtx<'_>,
        run_ctx: &mut RunCtx<'_>,
    ) -> Result<AppOutputs> {
        let typed = *req
            .downcast::<A::Request>()
            .map_err(|_| Error::Config(format!("mismatched request type for app `{}`", A::FAMILY)))?;
        A::validate_before_load(bind, &typed)?;
        let warm_key = A::key(bind, &typed, load_ctx);

        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            let mut lease = warm_cache.acquire_typed_lease(
                warm_key.clone(),
                |r| {
                    let WarmRunner::ModelApp(boxed) = r;
                    let any_box: Box<dyn Any + Send> = boxed.0.into_any();
                    match any_box.downcast::<A::Runner>() {
                        Ok(runner) => Ok(*runner),
                        Err(other) => {
                            // Type mismatch on the warm slot: drop cleanly; WarmRunnerKey carries
                            // `ModelFamily` so this branch is defensive only.
                            drop(other);
                            Err(WarmRunner::ModelApp(Box::new(WarmModelAppRunner(Box::new(
                                NullPlaceholderRunner,
                            )))))
                        }
                    }
                },
                |runner| {
                    WarmRunner::ModelApp(Box::new(WarmModelAppRunner(Box::new(runner))))
                },
                |ev_dev| {
                    let _ = crate::vram_authority::reclaim_after_eviction(ev_dev);
                },
                || A::load(bind, &warm_key, load_ctx),
            )?;
            let res = A::run(&mut lease, typed, run_ctx);
            lease.finish_result(&res);
            res
        }

        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = warm_cache;
            let mut runner = A::load(bind, &warm_key, load_ctx)?;
            A::run(&mut runner, typed, run_ctx)
        }
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
struct NullPlaceholderRunner;

#[cfg(any(feature = "cuda", feature = "metal"))]
impl Runner for NullPlaceholderRunner {
    fn engines(&self) -> Vec<Arc<Engine>> {
        Vec::new()
    }

    fn supports_host_ram_demotion(&self) -> bool {
        false
    }

    fn release_scratch(&mut self) {}

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
        self
    }
}

/// Host registry mapping canonical manifest `family` slugs to their [`ErasedModelApp`].
pub struct AppRegistry {
    apps: BTreeMap<&'static str, Box<dyn ErasedModelApp>>,
}

impl Default for AppRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl AppRegistry {
    pub fn new() -> Self {
        Self {
            apps: BTreeMap::new(),
        }
    }

    /// Build the default runtime registry populated with ALL 21 migrated `ModelApp` families
    /// across Waves 1, 2A, 2B, and 2C (100% of `ModelFamily` variants: `bi-ref-net`,
    /// `upscale-dat2`, `flux2`, `face-identity`, `sdxl`, `anima`, `fibo-2`, `flux3-klein`,
    /// `hidream-o1`, `qwen-image-2`, `hunyuan-image-3`, `ideogram-4-6`, `krea2`, `moss-image`,
    /// `p-h3-image`, `minimax-h3-image`, `ltx25`, `hy-nomas`, `kandinsky-6`, `minimax-h3`,
    /// `relay-vsr`).
    pub fn default_builtin() -> Self {
        let mut reg = Self::new();
        reg.register(crate::birefnet_app::BiRefNetApp);
        reg.register(crate::upscale_dat2_app::UpscaleDat2App);
        reg.register(crate::flux2_app::Flux2App);
        reg.register(crate::face_identity_app::FaceIdentityApp);
        reg.register(crate::sdxl_app::SdxlApp);
        reg.register(crate::anima_app::AnimaApp);
        reg.register(crate::fibo2_app::Fibo2App);
        reg.register(crate::flux3_klein_app::Flux3KleinApp);
        reg.register(crate::hidream_o1_app::HiDreamO1App);
        reg.register(crate::qwen_image_2_app::QwenImage2App);
        reg.register(crate::hunyuan_image_3_app::HunyuanImage3App);
        reg.register(crate::ideogram_4_6_app::Ideogram46App);
        reg.register(crate::krea2_app::Krea2App);
        reg.register(crate::moss_image_app::MossImageApp);
        reg.register(crate::p_h3_image_app::PH3ImageApp);
        reg.register(crate::minimax_h3_image_app::MinimaxH3ImageApp);
        reg.register(crate::ltx25_app::Ltx25App);
        reg.register(crate::hy_nomas_app::HyNomasApp);
        reg.register(crate::kandinsky_6_app::Kandinsky6App);
        reg.register(crate::minimax_h3_app::MinimaxH3App);
        reg.register(crate::relayvsr_app::RelayVsrApp);
        reg
    }

    /// Register a [`ModelApp`] keyed by `A::FAMILY`.
    pub fn register<A: ModelApp>(&mut self, app: A) {
        self.apps.insert(A::FAMILY, Box::new(app));
    }

    /// Look up a registered app by canonical manifest `family` slug.
    pub fn get(&self, family: &str) -> Option<&dyn ErasedModelApp> {
        self.apps.get(family).map(Box::as_ref)
    }

    /// Returns `true` when `family` is registered on the unified `ModelApp` host.
    pub fn contains(&self, family: &str) -> bool {
        self.apps.contains_key(family)
    }

    /// Canonical list of all registered `ModelApp` family slugs.
    pub fn families(&self) -> Vec<&'static str> {
        self.apps.keys().copied().collect()
    }

    /// Validate a `cozy.package/1` package interface document for `family` at `Load` time before
    /// any download or weight load. Returns `Ok(())` when `family` is not yet migrated to
    /// `ModelApp` or when every manifest-declared field is accepted by the app's typed `Request`.
    pub fn validate_load_manifest(
        &self,
        family: &str,
        interface_doc: &Value,
    ) -> std::result::Result<(), String> {
        if let Some(app) = self.get(family) {
            app.validate_package_interface(interface_doc)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use serde::Deserialize;
    use serde_json::json;
    use strassen::SmArch;

    use super::*;
    use crate::dispatch::ModelFamily;
    use crate::warm_cache::WarmRunnerCache;

    #[derive(Debug, Clone, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct TestEchoRequest {
        prompt: String,
        #[serde(default)]
        num_images: Option<u32>,
        #[serde(default)]
        seed: Option<u64>,
    }

    struct TestEchoRunner {
        engine: Arc<Engine>,
        demotable: bool,
        run_count: Arc<AtomicUsize>,
    }

    impl Runner for TestEchoRunner {
        fn engines(&self) -> Vec<Arc<Engine>> {
            vec![Arc::clone(&self.engine)]
        }

        fn supports_host_ram_demotion(&self) -> bool {
            self.demotable
        }

        fn release_scratch(&mut self) {}

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }

        fn into_any(self: Box<Self>) -> Box<dyn Any + Send> {
            self
        }
    }

    struct TestEchoApp;

    const TEST_ENTRYPOINTS: &[EntrypointSchema] = &[EntrypointSchema {
        name: "generate",
        aliases: &[""],
        fields: &["prompt", "num_images", "seed"],
    }];

    impl ModelApp for TestEchoApp {
        const FAMILY: &'static str = "test-echo";
        type Request = TestEchoRequest;
        type Runner = TestEchoRunner;

        fn info() -> AppInfo {
            AppInfo {
                family: Self::FAMILY,
                entrypoints: TEST_ENTRYPOINTS,
                supports_host_ram_demotion: false,
                parallel_degrees: &[1],
                latent_space: None,
            }
        }

        fn parse_request(
            entrypoint: &str,
            payload: &Value,
            _staged: &StagedInputs,
            _meta: &PrepareMeta<'_>,
        ) -> std::result::Result<(Self::Request, Vec<Value>, Option<LlmHiddenStateQuery>), String> {
            if !TEST_ENTRYPOINTS[0].matches_entrypoint(entrypoint) {
                return Err(format!("unknown entrypoint `{entrypoint}`"));
            }
            let req: TestEchoRequest = serde_json::from_value(payload.clone())
                .map_err(|e| format!("invalid test-echo request: {e}"))?;
            Ok((req, Vec::new(), None))
        }

        fn resolve_inputs(
            _req: &mut Self::Request,
            _staged: &StagedInputs,
        ) -> std::result::Result<(), StagedInputError> {
            Ok(())
        }

        fn summary_features(req: &Self::Request, _meta: &PrepareMeta<'_>) -> BTreeMap<String, Value> {
            let mut m = BTreeMap::new();
            m.insert("prompt_len".into(), Value::from(req.prompt.len()));
            m
        }

        fn key(bind: &AppBinding<'_>, _req: &Self::Request, ctx: &LoadCtx<'_>) -> WarmRunnerKey {
            WarmRunnerKey::new(
                ModelFamily::BiRefNet,
                ctx.device,
                &bind.primary_checkpoint.id().sha256,
                "",
                ctx.quant_policy.clone(),
            )
        }

        fn load(
            _bind: &AppBinding<'_>,
            _key: &WarmRunnerKey,
            _ctx: &LoadCtx<'_>,
        ) -> Result<Self::Runner> {
            Ok(TestEchoRunner {
                engine: Engine::cpu(SmArch::Sm89),
                demotable: false,
                run_count: Arc::new(AtomicUsize::new(0)),
            })
        }

        fn run(
            runner: &mut Self::Runner,
            req: Self::Request,
            ctx: &mut RunCtx<'_>,
        ) -> Result<AppOutputs> {
            let n = req.num_images.unwrap_or(1);
            let base_seed = req.seed.unwrap_or(42);
            let (images, cancelled) = ctx.run_batch(n, base_seed, |idx, seed, rctx| {
                runner.run_count.fetch_add(1, Ordering::SeqCst);
                rctx.progress("denoising", u64::from(idx) + 1, u64::from(n), Some(1.0), u64::from(idx) + 1)?;
                Ok(Some(GeneratedImage {
                    png_bytes: vec![idx as u8],
                    width: 64,
                    height: 64,
                    seed,
                }))
            })?;
            if cancelled {
                return Ok(AppOutputs::Cancelled { peak_vram_bytes: 0 });
            }
            Ok(AppOutputs::GeneratedImages {
                images,
                format: ImageFormat::Webp,
                prompt: req.prompt,
                width: 64,
                height: 64,
                steps: 1,
                guidance_scale: 1.0,
                seed: base_seed,
                peak_vram_bytes: 0,
            })
        }
    }

    #[test]
    fn manifest_field_validation_refuses_missing_field_and_accepts_valid_manifest() {
        let mut reg = AppRegistry::new();
        reg.register(TestEchoApp);
        let app = reg.get("test-echo").expect("registered");

        // (a) Manifest field missing from Request is refused cleanly in one line at Load.
        let err = app
            .validate_manifest_fields(&["prompt".into(), "unsupported_knob".into()])
            .unwrap_err();
        assert!(
            err.contains("unsupported_knob") && err.contains("test-echo"),
            "unexpected refusal: {err}"
        );

        let bad_pkg = json!({
            "format": "cozy.package/1",
            "family": "test-echo",
            "functions": [{
                "name": "generate",
                "request": {
                    "fields": [
                        {"name": "prompt"},
                        {"name": "secret_dropped_field"}
                    ]
                }
            }]
        });
        let pkg_err = reg.validate_load_manifest("test-echo", &bad_pkg).unwrap_err();
        assert!(
            pkg_err.contains("secret_dropped_field") && !pkg_err.contains('\n'),
            "expected one-line refusal naming missing field, got: {pkg_err}"
        );

        // (b) Valid manifest fields pass (and host-owned `quantize` function is skipped cleanly).
        app.validate_manifest_fields(&["prompt".into(), "seed".into()])
            .unwrap();
        let good_pkg = json!({
            "format": "cozy.package/1",
            "family": "test-echo",
            "functions": [
                {
                    "name": "generate",
                    "request": {
                        "fields": [
                            {"name": "prompt"},
                            {"name": "seed"}
                        ]
                    }
                },
                {
                    "name": "quantize",
                    "accelerator": false,
                    "invocable": { "module": "cozy_runtime.derive.recipes" },
                    "request": {
                        "fields": [
                            {"name": "lane"},
                            {"name": "package"}
                        ]
                    }
                }
            ]
        });
        reg.validate_load_manifest("test-echo", &good_pkg).unwrap();
    }

    #[test]
    fn unknown_internal_invoke_field_is_refused_by_deny_unknown_fields() {
        let mut reg = AppRegistry::new();
        reg.register(TestEchoApp);
        let app = reg.get("test-echo").unwrap();
        let meta = PrepareMeta {
            application: "",
            variant_name: "test-echo-v1",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };

        // Valid payload succeeds.
        let ok = app
            .parse_prepared(
                "generate",
                &json!({"prompt": "a cat", "seed": 7}),
                &StagedInputs::empty(),
                &meta,
            )
            .unwrap();
        assert_eq!(ok.features.get("prompt_len"), Some(&json!(5)));

        // Unknown field is refused loudly via `deny_unknown_fields`.
        let err = match app.parse_prepared(
            "generate",
            &json!({"prompt": "a cat", "rogue_field": true}),
            &StagedInputs::empty(),
            &meta,
        ) {
            Ok(_) => panic!("expected unknown field to be refused"),
            Err(e) => e,
        };
        assert!(
            err.contains("rogue_field") || err.contains("unknown field"),
            "expected unknown-field refusal, got: {err}"
        );
    }

    #[test]
    fn default_builtin_registry_validates_all_wave1_embedded_manifests() {
        let reg = AppRegistry::default_builtin();
        assert!(reg.contains("bi-ref-net"));
        assert!(reg.contains("upscale-dat2"));
        assert!(reg.contains("flux2"));

        for (app_name, expected_family) in [
            ("birefnet:app", "bi-ref-net"),
            ("upscale_models:app", "upscale-dat2"),
            ("flux_2:app", "flux2"),
        ] {
            let pkg = api::builtins::find_by_application(app_name)
                .unwrap_or_else(|| panic!("missing builtin manifest for {app_name}"));
            let doc = pkg.interface_value();
            assert_eq!(doc.get("family").and_then(Value::as_str), Some(expected_family));
            reg.validate_load_manifest(expected_family, &doc)
                .unwrap_or_else(|e| panic!("builtin manifest {app_name} failed validation: {e}"));
        }
    }

    #[test]
    fn run_ctx_progress_is_one_based_and_batch_helper_increments_seed_and_honors_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let ck_path = dir.path().join("dummy.cozytensors");
        let raw_hdr = tensorfs::format::Header::new(
            vec![],
            None,
            vec![],
            tensorfs::format::Metadata::new(),
        )
        .unwrap();
        let hdr_bytes = raw_hdr.to_cbor().unwrap();
        std::fs::write(&ck_path, &hdr_bytes).unwrap();
        let ck = Arc::new(tensorfs::store::Checkpoint::folder(&ck_path, None).unwrap());

        let resolved = ResolvedModel::BiRefNet {
            component_name: "model".into(),
            config: birefnet::BiRefNetConfig::tiny_test(),
            variant: "test".into(),
            key_prefix: String::new(),
        };
        let empty_face = FaceIdentityBindings::default();
        let empty_sources = BTreeMap::new();
        let empty_unbound = BTreeMap::new();
        let binding = AppBinding {
            variant_name: "test",
            model: &resolved,
            primary_checkpoint: ck,
            vae_checkpoint: None,
            vae_explicit: false,
            text_connector_checkpoint: None,
            audio_vae_checkpoint: None,
            vocoder_checkpoint: None,
            connectors_checkpoint: None,
            latent_upsampler_checkpoint: None,
            pdd8_checkpoint: None,
            regenerate_lora_checkpoint: None,
            flash_vsr_checkpoint: None,
            slots: Vec::new(),
            slot_store_paths: BTreeMap::new(),
            slot_snapshot_paths: BTreeMap::new(),
            unbound_slots: BTreeSet::new(),
            invoke_unbound: &empty_unbound,
            tokenizer: None,
            tokenizer_2: None,
            face_identity_bindings: &empty_face,
            upsampler_binding: None,
            edit_upsampler_binding: None,
            expander_binding: None,
            magic_prompt_lora_binding: None,
            store_root: None,
            invoke_sources: &empty_sources,
            invoke_store: None,
            object_fetcher: None,
        };

        let mut buf = Vec::new();
        let cancel = Arc::new(AtomicBool::new(false));
        let policies = RunPolicies {
            device: 0,
            vram_budget_bytes: 8 * 1024 * 1024 * 1024,
            vram_cap_bytes: None,
            sidecar_path: PathBuf::new(),
            profile: InferenceProfile::Quality,
            attention_backend: None,
            quant_policy: QuantPolicy::auto(),
        };
        let mut ctx = RunCtx::new("req-batch", "generate", Arc::clone(&cancel), &mut buf, policies.clone(), &binding);
        let (seeds, cancelled) = ctx
            .run_batch(3, 100, |idx, seed, rctx| {
                rctx.progress("denoising", u64::from(idx), 3, Some(2.0), u64::from(idx))?;
                Ok(Some(seed))
            })
            .unwrap();
        assert!(!cancelled);
        assert_eq!(seeds, vec![100, 101, 102]);
        let mut frames: Vec<executor_api::Frame> = Vec::new();
        let mut cursor = std::io::Cursor::new(&buf);
        while let Some(raw) = executor_api::read_frame(&mut cursor).unwrap() {
            frames.push(serde_json::from_slice(&raw).unwrap());
        }
        assert_eq!(frames.len(), 3);
        // Even when caller passed 0 for idx=0, RunCtx clamps to 1-based!
        assert_eq!(frames[0].position, Some(1));
        assert_eq!(frames[1].position, Some(1));
        assert_eq!(frames[2].position, Some(2));

        // Cancel stops immediately before running any item.
        cancel.store(true, Ordering::Release);
        let mut buf2 = Vec::new();
        let mut ctx2 = RunCtx::new("req-cancel", "generate", cancel, &mut buf2, policies, &binding);
        let (out2, cancelled2) = ctx2
            .run_batch(3, 100, |_, seed, _| Ok(Some(seed)))
            .unwrap();
        assert!(cancelled2);
        assert!(out2.is_empty());

        // Non-VMM runner reports `supports_host_ram_demotion() == false`.
        let runner = TestEchoRunner {
            engine: Engine::cpu(SmArch::Sm89),
            demotable: false,
            run_count: Arc::new(AtomicUsize::new(0)),
        };
        assert!(!runner.supports_host_ram_demotion());
        let cache = WarmRunnerCache::<()>::new();
        assert!(cache.residency().is_none());
    }

    #[test]
    fn host_envelope_pin_and_system_fields_accepted_on_birefnet_upscale_and_flux2_while_unknown_rejected() {
        let reg = AppRegistry::default_builtin();
        let meta = PrepareMeta {
            application: "",
            variant_name: "flux-2-klein-9b",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let staged = StagedInputs::empty();

        // BiRefNet + attention_kernel_pin (`profile=fast`, `sol`) + Engine SYSTEM_FIELDS.
        let birefnet = reg.get("bi-ref-net").expect("bi-ref-net registered");
        for pin in ["profile=fast", "sol", "transformer=int8"] {
            let mut payload = json!({
                "image": {"asset": "img-1"},
                "output_mode": "rgba",
                "lora_mode": "bake",
                "edit_frame": null,
                "face_identity": "off",
            });
            crate::server::ExecutorSession::apply_attention_kernel_pin(&mut payload, pin);
            let prep = birefnet
                .parse_prepared("remove_background", &payload, &staged, &meta)
                .unwrap_or_else(|e| panic!("birefnet rejected pin={pin} + SYSTEM_FIELDS: {e}"));
            assert!(prep.geometry.is_none());
        }
        let err = birefnet
            .parse_prepared(
                "remove_background",
                &json!({"image": {"asset": "img-1"}, "bogus_param": 1}),
                &staged,
                &meta,
            )
            .err()
            .expect("arbitrary unknown field on birefnet must be refused");
        assert!(err.contains("bogus_param") || err.contains("unknown field"), "{err}");

        // UpscaleDat2 + attention_kernel_pin (`profile=fast`, `flash-attn2`) + Engine SYSTEM_FIELDS.
        let upscale = reg.get("upscale-dat2").expect("upscale-dat2 registered");
        for pin in ["profile=fast", "flash-attn2"] {
            let mut payload = json!({
                "image": {"asset": "img-1"},
                "resolution": "2160p",
                "lora_mode": "bake",
                "edit_frame": null,
                "face_identity": "off",
            });
            crate::server::ExecutorSession::apply_attention_kernel_pin(&mut payload, pin);
            let prep = upscale
                .parse_prepared("upscale_image", &payload, &staged, &meta)
                .unwrap_or_else(|e| panic!("upscale-dat2 rejected pin={pin} + SYSTEM_FIELDS: {e}"));
            assert!(prep.geometry.is_none());
        }
        let err = upscale
            .parse_prepared(
                "upscale_image",
                &json!({"image": {"asset": "img-1"}, "bogus_param": 1}),
                &staged,
                &meta,
            )
            .err()
            .expect("arbitrary unknown field on upscale-dat2 must be refused");
        assert!(err.contains("bogus_param") || err.contains("unknown field"), "{err}");

        // FLUX.2 + Engine SYSTEM_FIELDS (`lora_mode=bake`, `face_identity=off`, real `edit_frame`)
        // + attention_kernel_pin.
        let flux2 = reg.get("flux2").expect("flux2 registered");
        let mut flux2_payload = json!({
            "prompt": "a matte black titanium espresso carafe",
            "lora_mode": "bake",
            "face_identity": "off",
            "edit_frame": {"x": 0.1, "y": 0.2, "w": 0.7, "h": 0.6},
        });
        crate::server::ExecutorSession::apply_attention_kernel_pin(&mut flux2_payload, "profile=fast");
        let prep = flux2
            .parse_prepared("generate", &flux2_payload, &staged, &meta)
            .expect("flux2 must accept lora_mode, face_identity, edit_frame, and profile pin");
        let typed = prep
            .request
            .downcast_ref::<crate::flux2_app::Flux2AppRequest>()
            .expect("Flux2AppRequest");
        assert!(
            typed.extras.edit_frame.is_some(),
            "edit_frame must NOT be stripped from flux2"
        );
        let err = flux2
            .parse_prepared(
                "generate",
                &json!({"prompt": "hi", "bogus_param": 1}),
                &staged,
                &meta,
            )
            .err()
            .expect("arbitrary unknown field on flux2 must be refused");
        assert!(err.contains("bogus_param") || err.contains("unknown field"), "{err}");
    }

    #[test]
    fn flux2_manifest_fields_align_with_upscale_and_generate_turbo_accepted_keys() {
        let reg = AppRegistry::default_builtin();
        let pkg = json!({
            "format": "cozy.package/1",
            "family": "flux2",
            "functions": [
                {
                    "name": "generate_turbo",
                    "request": {
                        "fields": [
                            {"name": "prompt"},
                            {"name": "steps"},
                            {"name": "guidance"},
                            {"name": "turbo"},
                            {"name": "edit_frame"},
                            {"name": "prompt_upsampling"}
                        ]
                    }
                },
                {
                    "name": "upscale",
                    "request": {
                        "fields": [
                            {"name": "image"},
                            {"name": "prompt"},
                            {"name": "denoise"},
                            {"name": "megapixels"},
                            {"name": "edit_frame"},
                            {"name": "prompt_upsampling"}
                        ]
                    }
                }
            ]
        });
        reg.validate_load_manifest("flux2", &pkg)
            .expect("flux2 generate_turbo and upscale manifests must accept aligned wire fields");
    }

    #[test]
    fn app_binding_select_dit_and_vae_matches_legacy_model_full_and_unbound_vae_fallback() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("store")).unwrap();
        let make_ckpt = |tag: &[u8], with_vae: bool| -> Arc<Checkpoint> {
            let obj = store.put_bytes(tag).unwrap();
            let mut comps = vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("test", "1", "DiT"),
                config: Config::default(),
                tensors: vec![TfsTensor {
                    key: "w".into(),
                    dtype: Dtype::BF16,
                    shape: vec![1],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 2,
                    }),
                }],
                assets: BTreeMap::new(),
                ..Default::default()
            }];
            if with_vae {
                comps.push(Component {
                    name: "vae".into(),
                    class: ClassRef::new("test", "1", "VAE"),
                    config: Config::default(),
                    tensors: vec![],
                    assets: BTreeMap::new(),
                    ..Default::default()
                });
            }
            let header = Header::new(vec![obj], None, comps, Metadata::new()).unwrap();
            let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
        };

        let full_ck = make_ckpt(b"full-dit-bytes", true);
        let model_ck = make_ckpt(b"turbo-model-bytes", true);
        let explicit_vae_ck = make_ckpt(b"explicit-vae-bytes", true);
        let dit_no_vae_ck = make_ckpt(b"dit-no-vae-bytes", false);
        let fallback_vae_ck = make_ckpt(b"fallback-vae-bytes", true);

        let resolved = ResolvedModel::BiRefNet {
            component_name: "model".into(),
            config: birefnet::BiRefNetConfig::tiny_test(),
            variant: "test".into(),
            key_prefix: String::new(),
        };

        // 1. Both `full` and `model` bound: `turbo=true` picks `model`, `turbo=false` picks `full`.
        let empty_face = FaceIdentityBindings::default();
        let empty_sources = BTreeMap::new();
        let empty_unbound = BTreeMap::new();
        let slots = vec![
            ("image.models.full", Arc::clone(&full_ck)),
            ("image.models.model", Arc::clone(&model_ck)),
        ];
        let binding = AppBinding {
            variant_name: "test",
            model: &resolved,
            primary_checkpoint: Arc::clone(&full_ck),
            vae_checkpoint: Some(Arc::clone(&full_ck)),
            vae_explicit: false,
            text_connector_checkpoint: None,
            audio_vae_checkpoint: None,
            vocoder_checkpoint: None,
            connectors_checkpoint: None,
            latent_upsampler_checkpoint: None,
            pdd8_checkpoint: None,
            regenerate_lora_checkpoint: None,
            flash_vsr_checkpoint: None,
            slots: slots.clone(),
            slot_store_paths: BTreeMap::new(),
            slot_snapshot_paths: BTreeMap::new(),
            unbound_slots: BTreeSet::new(),
            invoke_unbound: &empty_unbound,
            tokenizer: None,
            tokenizer_2: None,
            face_identity_bindings: &empty_face,
            upsampler_binding: None,
            edit_upsampler_binding: None,
            expander_binding: None,
            magic_prompt_lora_binding: None,
            store_root: None,
            invoke_sources: &empty_sources,
            invoke_store: None,
            object_fetcher: None,
        };
        let (dit_t, vae_t) = binding.select_dit_and_vae(true);
        assert_eq!(dit_t.id().sha256, model_ck.id().sha256);
        assert_eq!(vae_t.unwrap().id().sha256, model_ck.id().sha256);

        let (dit_f, vae_f) = binding.select_dit_and_vae(false);
        assert_eq!(dit_f.id().sha256, full_ck.id().sha256);
        assert_eq!(vae_f.unwrap().id().sha256, full_ck.id().sha256);

        // 2. Unbinding `image.models.full` forces `turbo=false` to fall back to `model`.
        let binding_unbound_full = AppBinding {
            unbound_slots: BTreeSet::from(["image.models.full".to_owned()]),
            ..binding
        };
        let (dit_fb, vae_fb) = binding_unbound_full.select_dit_and_vae(false);
        assert_eq!(dit_fb.id().sha256, model_ck.id().sha256);
        assert_eq!(vae_fb.unwrap().id().sha256, model_ck.id().sha256);

        // 3. `vae_explicit=true`: bound `image.models.vae` wins; when unbound (either full path
        //    or leaf `"vae"`), falls back to `active_dit`'s bundled `"vae"` component!
        let slots_with_vae = vec![
            ("image.models.model", Arc::clone(&model_ck)),
            ("image.models.vae", Arc::clone(&explicit_vae_ck)),
        ];
        let binding_explicit_vae = AppBinding {
            primary_checkpoint: Arc::clone(&model_ck),
            vae_checkpoint: Some(Arc::clone(&explicit_vae_ck)),
            vae_explicit: true,
            slots: slots_with_vae.clone(),
            unbound_slots: BTreeSet::new(),
            ..binding_unbound_full
        };
        let (_, vae_exp) = binding_explicit_vae.select_dit_and_vae(true);
        assert_eq!(vae_exp.unwrap().id().sha256, explicit_vae_ck.id().sha256);

        for unbound_key in ["image.models.vae", "vae"] {
            let binding_unbound_vae = AppBinding {
                variant_name: "test",
                model: &resolved,
                primary_checkpoint: Arc::clone(&model_ck),
                vae_checkpoint: Some(Arc::clone(&explicit_vae_ck)),
                vae_explicit: true,
                text_connector_checkpoint: None,
                audio_vae_checkpoint: None,
                vocoder_checkpoint: None,
                connectors_checkpoint: None,
                latent_upsampler_checkpoint: None,
                pdd8_checkpoint: None,
                regenerate_lora_checkpoint: None,
                flash_vsr_checkpoint: None,
                slots: slots_with_vae.clone(),
                slot_store_paths: BTreeMap::new(),
                slot_snapshot_paths: BTreeMap::new(),
                unbound_slots: BTreeSet::from([unbound_key.to_owned()]),
                invoke_unbound: &empty_unbound,
                tokenizer: None,
                tokenizer_2: None,
                face_identity_bindings: &empty_face,
                upsampler_binding: None,
                edit_upsampler_binding: None,
                expander_binding: None,
                magic_prompt_lora_binding: None,
                store_root: None,
                invoke_sources: &empty_sources,
                invoke_store: None,
                object_fetcher: None,
            };
            let (dit_u, vae_u) = binding_unbound_vae.select_dit_and_vae(true);
            assert_eq!(dit_u.id().sha256, model_ck.id().sha256);
            assert_eq!(
                vae_u.unwrap().id().sha256,
                model_ck.id().sha256,
                "unbound {unbound_key} must fall back to active_dit's bundled vae"
            );
        }

        // 4. `vae_explicit=true` + unbound VAE + `active_dit` with NO bundled `"vae"` falls back
        //    to `self.vae_checkpoint`.
        let binding_no_bundled_vae = AppBinding {
            primary_checkpoint: Arc::clone(&dit_no_vae_ck),
            vae_checkpoint: Some(Arc::clone(&fallback_vae_ck)),
            vae_explicit: true,
            slots: vec![
                ("image.models.model", Arc::clone(&dit_no_vae_ck)),
                ("image.models.vae", Arc::clone(&explicit_vae_ck)),
            ],
            unbound_slots: BTreeSet::from(["vae".to_owned()]),
            ..binding_explicit_vae
        };
        let (_, vae_fallback) = binding_no_bundled_vae.select_dit_and_vae(true);
        assert_eq!(vae_fallback.unwrap().id().sha256, fallback_vae_ck.id().sha256);

        // 5. `is_slot_leaf_unbound` matches both qualified unbound paths (like
        //    `"image.models.upsampler"`, `"generate.models.edit_upsampler"`,
        //    `"image.models.expander"`) and bare leaf names, without false positives.
        let binding_qualified_unbound = AppBinding {
            primary_checkpoint: Arc::clone(&model_ck),
            vae_checkpoint: None,
            vae_explicit: false,
            slots: Vec::new(),
            unbound_slots: BTreeSet::from([
                "image.models.upsampler".to_owned(),
                "generate.models.edit_upsampler".to_owned(),
                "image.models.expander".to_owned(),
            ]),
            ..binding_no_bundled_vae
        };
        assert!(binding_qualified_unbound.is_slot_leaf_unbound("upsampler"));
        assert!(binding_qualified_unbound.is_slot_leaf_unbound("edit_upsampler"));
        assert!(binding_qualified_unbound.is_slot_leaf_unbound("expander"));
        assert!(!binding_qualified_unbound.is_slot_leaf_unbound("vae"));
        assert!(!binding_qualified_unbound.is_slot_leaf_unbound("model"));
        // Sanity check: bare `is_slot_unbound("upsampler")` does NOT match qualified-only entries;
        // callers checking a bare leaf name MUST use `is_slot_leaf_unbound`.
        assert!(!binding_qualified_unbound.is_slot_unbound("upsampler"));
    }

    #[test]
    fn flux2_parse_prepared_populates_denoise_geometry_with_text_and_reference_tokens() {
        let reg = AppRegistry::default_builtin();
        let flux2 = reg.get("flux2").expect("flux2 registered");
        let meta = PrepareMeta {
            application: "",
            variant_name: "flux-2-klein-9b",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let staged = StagedInputs::empty();

        // Text-to-image (0 references).
        let prep_t2i = flux2
            .parse_prepared(
                "generate",
                &json!({"prompt": "a glass teapot", "width": 1024, "height": 1024}),
                &staged,
                &meta,
            )
            .expect("t2i parse_prepared");
        let expected_t2i = DenoiseGeometry::image(1024, 1024)
            .with_text_tokens(flux_2::FLUX2_MAX_TEXT_TOKENS)
            .with_reference_tokens(0);
        assert_eq!(prep_t2i.geometry, Some(expected_t2i));

        // Multi-reference edit (2 references).
        let prep_edit = flux2
            .parse_prepared(
                "generate",
                &json!({
                    "prompt": {
                        "text": "combine <a:img1> and <b:img2>",
                        "references": [
                            {"kind": "image", "ref": "r1", "label": "img1"},
                            {"kind": "image", "ref": "r2", "label": "img2"}
                        ]
                    },
                    "width": 1024,
                    "height": 1024
                }),
                &staged,
                &meta,
            )
            .expect("edit parse_prepared");
        let expected_edit = DenoiseGeometry::image(1024, 1024)
            .with_text_tokens(flux_2::FLUX2_MAX_TEXT_TOKENS)
            .with_reference_tokens(crate::server::estimate_reference_tokens(1024, 1024, 2));
        assert_eq!(prep_edit.geometry, Some(expected_edit));
    }

    #[test]
    fn default_builtin_registry_validates_every_builtin_manifest_file_for_registered_families() {
        let reg = AppRegistry::default_builtin();
        let expected_families = [
            "bi-ref-net",
            "upscale-dat2",
            "flux2",
            "face-identity",
            "sdxl",
            "anima",
            "fibo-2",
            "flux3-klein",
            "hidream-o1",
            "qwen-image-2",
            "hunyuan-image-3",
            "ideogram-4-6",
            "krea2",
            "moss-image",
            "p-h3-image",
            "minimax-h3-image",
            "ltx25",
            "hy-nomas",
            "kandinsky-6",
            "minimax-h3",
            "relay-vsr",
        ];
        assert_eq!(reg.families().len(), expected_families.len());
        for fam in expected_families {
            assert!(reg.contains(fam), "expected family `{fam}` registered in AppRegistry");
        }

        // Load EVERY real built-in manifest file directly from `crates/api/builtins/*.json`
        // (including `rmbg-3.json` which shares `family: "fibo-2"` and `orbit.json` which shares
        // `family: "minimax-h3"`!) and prove `validate_package_interface` succeeds on 100% of
        // non-LLM manifests (only pure LLM packages served by `cozy-llama` have `family: "llm"`).
        let builtins_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/")
            .join("api")
            .join("builtins");
        let mut validated_files: Vec<String> = Vec::new();
        let mut skipped_llm_files: Vec<String> = Vec::new();
        for entry in std::fs::read_dir(&builtins_dir).expect("read crates/api/builtins") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_owned();
            let raw = std::fs::read_to_string(&path).expect("read builtin manifest json");
            let doc: Value = serde_json::from_str(&raw).expect("parse builtin manifest json");
            let Some(family) = doc.get("family").and_then(Value::as_str) else {
                panic!("builtin manifest {file_name} is missing a top-level `family` string");
            };
            if family == "llm" {
                skipped_llm_files.push(file_name);
                continue;
            }
            let app = reg.get(family).unwrap_or_else(|| {
                panic!(
                    "builtin manifest {file_name} declares non-LLM family `{family}` which is NOT registered in AppRegistry::default_builtin()"
                )
            });
            app.validate_package_interface(&doc).unwrap_or_else(|e| {
                panic!(
                    "builtin manifest {} (family `{family}`) failed Load-time validation: {e}",
                    path.display()
                )
            });
            validated_files.push(file_name);
        }
        validated_files.sort();
        skipped_llm_files.sort();
        assert!(
            !skipped_llm_files.is_empty(),
            "expected pure LLM builtin manifests (`family: \"llm\"`) to be present"
        );
        for required in [
            "anima.json",
            "birefnet.json",
            "face-identity.json",
            "fibo-2.json",
            "flux-2.json",
            "flux.3-klein.json",
            "hidream-o1.json",
            "hunyuan-image-3.json",
            "hy-nomas.json",
            "ideogram-4-6.json",
            "kandinsky-6.json",
            "krea-2.json",
            "ltx-2.5.json",
            "minimax-h3-image.json",
            "minimax-h3.json",
            "moss-image.json",
            "orbit.json",
            "p-h3-image.json",
            "qwen-image-2.json",
            "relayvsr.json",
            "rmbg-3.json",
            "sdxl.json",
            "upscale-models.json",
        ] {
            assert!(
                validated_files.iter().any(|f| f == required),
                "expected builtin manifest {required} to be validated; saw {validated_files:?}"
            );
        }
    }

    #[test]
    fn wave2a_apps_enforce_host_envelope_deny_unknown_fields_and_denoise_geometry() {
        let reg = AppRegistry::default_builtin();
        let staged = StagedInputs::empty();

        // 1. face-identity: non-VMM utility, no DenoiseGeometry, accepts host envelope, refuses unknown.
        let face = reg.get("face-identity").expect("face-identity registered");
        assert!(!face.info().supports_host_ram_demotion);
        let face_meta = PrepareMeta {
            application: "face_identity:app",
            variant_name: "face-identity",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let mut face_payload = json!({
            "image": {"asset": "img-0"},
            "references": [{"asset": "ref-0"}],
            "strength": 0.5,
            "lora_mode": "bake",
            "edit_frame": null,
            "face_identity": "off",
        });
        crate::server::ExecutorSession::apply_attention_kernel_pin(&mut face_payload, "profile=fast");
        let face_prep = face
            .parse_prepared("refine_faces", &face_payload, &staged, &face_meta)
            .expect("face-identity must accept host envelope");
        assert!(face_prep.geometry.is_none());
        assert!(
            face.parse_prepared(
                "refine_faces",
                &json!({"image": {"asset": "img-0"}, "bogus_knob": 1}),
                &staged,
                &face_meta,
            )
            .is_err()
        );

        // 2. Diffusion Wave 2A families: verify host envelope accepted, unknown refused,
        //    and DenoiseGeometry populated cleanly.
        let cases: &[(&str, &str, &str, &str, u32)] = &[
            ("sdxl", "sdxl:app", "sdxl-base-1.0", "generate", sdxl::SDXL_DEFAULT_TEXT_TOKENS),
            ("anima", "anima:app", "anima-base-28l-2048d", "generate", flux_2::FLUX2_MAX_TEXT_TOKENS),
            ("fibo-2", "fibo_2:app", "fibo-2-dev", "generate", flux_2::FLUX2_MAX_TEXT_TOKENS),
            ("flux3-klein", "flux_3_klein:app", "flux-3-klein-4b", "generate", flux_2::FLUX2_MAX_TEXT_TOKENS),
            ("hidream-o1", "hidream_o1:app", "hidream-o1", "generate", flux_2::FLUX2_MAX_TEXT_TOKENS),
            ("qwen-image-2", "qwen_image_2:app", "qwen-image-2.1", "generate", flux_2::FLUX2_MAX_TEXT_TOKENS),
        ];
        for &(family, app_name, variant, ep, expected_txt_tokens) in cases {
            let app = reg.get(family).unwrap_or_else(|| panic!("{family} registered"));
            let meta = PrepareMeta {
                application: app_name,
                variant_name: variant,
                block_count: 1,
                residency_mode: None,
                output_schema: None,
            };
            let mut payload = json!({
                "prompt": "a ceramic teapot on a wooden desk",
                "width": 1024,
                "height": 1024,
                "lora_mode": "bake",
                "face_identity": "off",
            });
            crate::server::ExecutorSession::apply_attention_kernel_pin(&mut payload, "profile=fast");
            let prep = app
                .parse_prepared(ep, &payload, &staged, &meta)
                .unwrap_or_else(|e| panic!("{family} rejected valid payload + host envelope: {e}"));
            assert_eq!(
                prep.geometry,
                Some(DenoiseGeometry::image(1024, 1024).with_text_tokens(expected_txt_tokens)),
                "{family} DenoiseGeometry mismatch"
            );

            let err = app
                .parse_prepared(ep, &json!({"prompt": "hi", "rogue_field": 123}), &staged, &meta)
                .err()
                .unwrap_or_else(|| panic!("{family} must reject unknown field"));
            assert!(
                err.contains("rogue_field") || err.contains("unknown field"),
                "{family} unexpected unknown-field error: {err}"
            );
        }

        // 3. rmbg-3 via `fibo-2` family sets RMBG-3 defaults and enforces deny_unknown_fields.
        let fibo2 = reg.get("fibo-2").expect("fibo-2 registered");
        let rmbg_meta = PrepareMeta {
            application: "rmbg_3:app",
            variant_name: "rmbg-3.0",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let rmbg_prep = fibo2
            .parse_prepared(
                "remove_background",
                &json!({"image": {"asset": "img-0"}, "output_mode": "rgba", "lora_mode": "bake"}),
                &staged,
                &rmbg_meta,
            )
            .expect("rmbg-3 remove_background must succeed");
        assert_eq!(rmbg_prep.features.get("output_mode"), Some(&json!("rgba")));
        let rmbg_req = rmbg_prep
            .request
            .downcast_ref::<crate::fibo2_app::Fibo2AppRequest>()
            .expect("Fibo2AppRequest");
        assert!(rmbg_req.params.turbo);
        assert_eq!(rmbg_req.params.steps, crate::fibo2_app::RMBG3_STEPS);
        assert_eq!(rmbg_req.params.seed, 0);
        assert!(
            fibo2
                .parse_prepared(
                    "remove_background",
                    &json!({"image": {"asset": "img-0"}, "rogue_rmbg_field": true}),
                    &staged,
                    &rmbg_meta,
                )
                .is_err()
        );

        // 4. Rule #2 retired-key messages preserved on SDXL (`face_id`) and Qwen-Image 2.1 (`keep_unchanged`).
        let sdxl_meta = PrepareMeta {
            application: "sdxl:app",
            variant_name: "sdxl-base-1.0",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let sdxl_err = reg
            .get("sdxl")
            .unwrap()
            .parse_prepared("generate", &json!({"prompt": "hi", "face_id": true}), &staged, &sdxl_meta)
            .err()
            .expect("sdxl face_id refused");
        assert!(
            sdxl_err.to_ascii_lowercase().contains("face"),
            "expected SDXL retired FaceID message, got: {sdxl_err}"
        );

        let qwen_meta = PrepareMeta {
            application: "qwen_image_2:app",
            variant_name: "qwen-image-2.1",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let qwen_err = reg
            .get("qwen-image-2")
            .unwrap()
            .parse_prepared(
                "generate",
                &json!({"prompt": "hi", "keep_unchanged": true}),
                &staged,
                &qwen_meta,
            )
            .err()
            .expect("qwen-image-2 keep_unchanged refused");
        assert!(
            qwen_err.contains("<edit:name>"),
            "expected Qwen-Image 2.1 retired keep_unchanged message, got: {qwen_err}"
        );
    }

    #[test]
    fn wave2b_apps_enforce_host_envelope_deny_unknown_fields_denoise_geometry_and_pre_encode() {
        let reg = AppRegistry::default_builtin();
        let staged = StagedInputs::empty();

        // 1. All 6 Wave 2B image families accept HOST_ENVELOPE_FIELDS + attention_kernel_pin,
        //    refuse arbitrary unknown fields (`deny_unknown_fields`), refuse Rule #2 retired
        //    `keep_unchanged`, populate exact DenoiseGeometry, and match legacy pre_encode_query.
        let cases: &[(&str, &str, &str, &str, u32, bool)] = &[
            (
                "hunyuan-image-3",
                "hunyuan_image_3:app",
                "hunyuan-image-3.0",
                "generate",
                flux_2::FLUX2_MAX_TEXT_TOKENS,
                false,
            ),
            (
                "ideogram-4-6",
                "ideogram_4_6:app",
                "ideogram-4.6",
                "generate",
                flux_2::FLUX2_MAX_TEXT_TOKENS,
                true,
            ),
            (
                "krea2",
                "krea_2:app",
                "krea-2-dev",
                "generate",
                flux_2::FLUX2_MAX_TEXT_TOKENS,
                true,
            ),
            (
                "moss-image",
                "moss_image:app",
                "moss-image",
                "generate",
                flux_2::FLUX2_MAX_TEXT_TOKENS,
                false,
            ),
            (
                "p-h3-image",
                "p_h3_image:app",
                "p-h3-image",
                "generate",
                128,
                true,
            ),
            (
                "minimax-h3-image",
                "minimax_h3_image:app",
                "minimax-h3-image",
                "generate",
                128,
                true,
            ),
        ];

        for &(family, app_name, variant, ep, expected_txt_tokens, expects_t2i_pre_encode) in cases {
            let app = reg.get(family).unwrap_or_else(|| panic!("{family} registered"));
            let meta = PrepareMeta {
                application: app_name,
                variant_name: variant,
                block_count: 1,
                residency_mode: None,
                output_schema: None,
            };
            let mut payload = json!({
                "prompt": "a handmade stoneware mug on a sunlit counter",
                "width": 1024,
                "height": 1024,
                "lora_mode": "bake",
                "face_identity": "off",
            });
            crate::server::ExecutorSession::apply_attention_kernel_pin(&mut payload, "profile=fast");
            let prep = app
                .parse_prepared(ep, &payload, &staged, &meta)
                .unwrap_or_else(|e| panic!("{family} rejected valid payload + host envelope: {e}"));
            assert_eq!(
                prep.geometry,
                Some(DenoiseGeometry::image(1024, 1024).with_text_tokens(expected_txt_tokens)),
                "{family} DenoiseGeometry mismatch"
            );
            assert_eq!(
                prep.pre_encode_query.is_some(),
                expects_t2i_pre_encode,
                "{family} T2I pre_encode_query mismatch"
            );

            // Arbitrary unknown field is refused loudly.
            let err = app
                .parse_prepared(ep, &json!({"prompt": "hi", "rogue_field": 123}), &staged, &meta)
                .err()
                .unwrap_or_else(|| panic!("{family} must reject unknown field"));
            assert!(
                err.contains("rogue_field") || err.contains("unknown field"),
                "{family} unexpected unknown-field error: {err}"
            );

            // Rule #2 retired `keep_unchanged` refusal preserved across all 6 families.
            let ku_err = app
                .parse_prepared(
                    ep,
                    &json!({"prompt": "hi", "keep_unchanged": true}),
                    &staged,
                    &meta,
                )
                .err()
                .unwrap_or_else(|| panic!("{family} must refuse retired keep_unchanged"));
            assert!(
                ku_err.contains("<edit:name>"),
                "{family} expected retired keep_unchanged message, got: {ku_err}"
            );
        }

        // 2. Ideogram 4.6: preserves `edit_frame`, disables `pre_encode_query` when
        //    `magic_prompt=true`, and refuses retired `snapback` / `diff_snapback` (Rule #2).
        let ideo = reg.get("ideogram-4-6").expect("ideogram-4-6 registered");
        let ideo_meta = PrepareMeta {
            application: "ideogram_4_6:app",
            variant_name: "ideogram-4.6",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let ideo_prep = ideo
            .parse_prepared(
                "generate",
                &json!({
                    "prompt": "editorial portrait",
                    "magic_prompt": true,
                    "edit_frame": {"x": 0.1, "y": 0.2, "w": 0.5, "h": 0.5}
                }),
                &staged,
                &ideo_meta,
            )
            .expect("ideogram-4-6 edit_frame + magic_prompt");
        assert!(
            ideo_prep.pre_encode_query.is_none(),
            "ideogram-4-6 must skip pre-encode when magic_prompt=true"
        );
        let ideo_req = ideo_prep
            .request
            .downcast_ref::<crate::ideogram_4_6_app::Ideogram46AppRequest>()
            .expect("Ideogram46AppRequest");
        assert!(
            ideo_req.extras.edit_frame.is_some(),
            "edit_frame must NOT be stripped from ideogram-4-6"
        );
        for retired in ["snapback", "diff_snapback"] {
            let err = ideo
                .parse_prepared(
                    "generate",
                    &json!({"prompt": "hi", retired: 0.25}),
                    &staged,
                    &ideo_meta,
                )
                .err()
                .unwrap_or_else(|| panic!("ideogram-4-6 must refuse retired {retired}"));
            assert!(
                err.contains("retired") || err.contains(retired),
                "unexpected ideogram-4-6 retired error for {retired}: {err}"
            );
        }

        // 3. Krea-2: skips pre_encode_query when references are supplied, and estimates reference
        //    tokens in DenoiseGeometry.
        let krea2 = reg.get("krea2").expect("krea2 registered");
        let krea_meta = PrepareMeta {
            application: "krea_2:app",
            variant_name: "krea-2-dev",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let krea_ref_prep = krea2
            .parse_prepared(
                "generate",
                &json!({
                    "prompt": "restyle this subject",
                    "width": 1024,
                    "height": 1024,
                    "references": [{"asset": "r1"}]
                }),
                &staged,
                &krea_meta,
            )
            .expect("krea2 reference parse_prepared");
        assert!(
            krea_ref_prep.pre_encode_query.is_none(),
            "krea2 must skip pre-encode when references are present"
        );
        assert_eq!(
            krea_ref_prep.geometry,
            Some(
                DenoiseGeometry::image(1024, 1024)
                    .with_text_tokens(flux_2::FLUX2_MAX_TEXT_TOKENS)
                    .with_reference_tokens(crate::server::estimate_reference_tokens(1024, 1024, 1))
            )
        );

        // 4. MOSS-Image: applies edit defaults (steps=30, guidance=4.0) when references are given
        //    without explicit steps/guidance.
        let moss = reg.get("moss-image").expect("moss-image registered");
        let moss_meta = PrepareMeta {
            application: "moss_image:app",
            variant_name: "moss-image",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let moss_edit_prep = moss
            .parse_prepared(
                "edit",
                &json!({
                    "prompt": "turn into oil painting",
                    "references": [{"asset": "r1"}]
                }),
                &staged,
                &moss_meta,
            )
            .expect("moss-image edit parse_prepared");
        let moss_req = moss_edit_prep
            .request
            .downcast_ref::<crate::moss_image_app::MossImageAppRequest>()
            .expect("MossImageAppRequest");
        assert_eq!(moss_req.params.steps, 30);
        assert!((moss_req.params.guidance_scale - 4.0).abs() < 1e-6);

        // 5. P-H3-Image & Minimax-H3-Image: preserve `edit_frame`, skip pre-encode when
        //    `prompt_upsampling=true`, and report `parallel_degrees` accurately.
        let ph3 = reg.get("p-h3-image").expect("p-h3-image registered");
        let ph3_meta = PrepareMeta {
            application: "p_h3_image:app",
            variant_name: "p-h3-image",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let ph3_prep = ph3
            .parse_prepared(
                "generate",
                &json!({
                    "prompt": "sunlit botanical garden",
                    "prompt_upsampling": true,
                    "edit_frame": {"x": 0.0, "y": 0.0, "w": 0.8, "h": 0.8}
                }),
                &staged,
                &ph3_meta,
            )
            .expect("p-h3-image prompt_upsampling + edit_frame");
        assert!(ph3_prep.pre_encode_query.is_none());
        let ph3_req = ph3_prep
            .request
            .downcast_ref::<crate::p_h3_image_app::PH3ImageRequest>()
            .expect("PH3ImageRequest");
        assert!(ph3_req.edit_frame.is_some());

        let mh3 = reg.get("minimax-h3-image").expect("minimax-h3-image registered");
        assert_eq!(mh3.info().parallel_degrees, &[1, 2, 4, 8]);
        let mh3_meta = PrepareMeta {
            application: "minimax_h3_image:app",
            variant_name: "minimax-h3-image",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let mh3_prep = mh3
            .parse_prepared(
                "generate",
                &json!({
                    "prompt": "editorial fashion studio shot",
                    "prompt_upsampling": true,
                    "edit_frame": {"x": 0.1, "y": 0.1, "w": 0.6, "h": 0.6}
                }),
                &staged,
                &mh3_meta,
            )
            .expect("minimax-h3-image prompt_upsampling + edit_frame");
        assert!(mh3_prep.pre_encode_query.is_none());
        let mh3_req = mh3_prep
            .request
            .downcast_ref::<crate::minimax_h3_image_app::MinimaxH3ImageRequest>()
            .expect("MinimaxH3ImageRequest");
        assert!(mh3_req.edit_frame.is_some());
    }

    #[test]
    fn wave2c_apps_enforce_host_envelope_deny_unknown_fields_denoise_geometry_and_pre_encode() {
        let reg = AppRegistry::default_builtin();
        let staged = StagedInputs::empty();

        // 1. RelayVSR (`relay-vsr`): accepts HOST_ENVELOPE_FIELDS, refuses unknown fields,
        //    returns DenoiseGeometry::image_1024(), no pre_encode_query.
        let rvsr = reg.get("relay-vsr").expect("relay-vsr registered");
        let rvsr_meta = PrepareMeta {
            application: "relayvsr:app",
            variant_name: "relay-vsr",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let mut rvsr_payload = json!({
            "video": {"asset": "vid-0"},
            "seed": 42,
        });
        for field in HOST_ENVELOPE_FIELDS {
            rvsr_payload
                .as_object_mut()
                .unwrap()
                .insert((*field).into(), json!(null));
        }
        crate::server::ExecutorSession::apply_attention_kernel_pin(
            &mut rvsr_payload,
            "profile=fast",
        );
        let rvsr_prep = rvsr
            .parse_prepared("upscale", &rvsr_payload, &staged, &rvsr_meta)
            .expect("relay-vsr host envelope parse_prepared");
        assert_eq!(rvsr_prep.geometry, Some(DenoiseGeometry::image_1024()));
        assert!(rvsr_prep.pre_encode_query.is_none());
        let rvsr_err = rvsr
            .parse_prepared(
                "upscale",
                &json!({"video": {"asset": "vid-0"}, "rogue_field": 1}),
                &staged,
                &rvsr_meta,
            )
            .err()
            .expect("relay-vsr must reject unknown field");
        assert!(rvsr_err.contains("rogue_field") || rvsr_err.contains("unknown field"));

        // 2. Hy-Nomas (`hy-nomas`): accepts HOST_ENVELOPE_FIELDS, refuses unknown fields,
        //    computes DenoiseGeometry::video, and clamps oversized width/height (`cl-1384`).
        let hn = reg.get("hy-nomas").expect("hy-nomas registered");
        let hn_meta = PrepareMeta {
            application: "hy_nomas:app",
            variant_name: "hy-nomas",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let mut hn_payload = json!({
            "prompt": "camera panning through a misty cedar forest",
            "width": 6000,
            "height": 1080,
            "duration_s": 4.0,
        });
        for field in HOST_ENVELOPE_FIELDS {
            hn_payload
                .as_object_mut()
                .unwrap()
                .insert((*field).into(), json!(null));
        }
        let hn_prep = hn
            .parse_prepared("generate", &hn_payload, &staged, &hn_meta)
            .expect("hy-nomas oversized width clamp parse_prepared");
        let hn_req = hn_prep
            .request
            .downcast_ref::<crate::hy_nomas_app::HyNomasRequest>()
            .expect("HyNomasRequest");
        assert!(
            hn_req.width <= 4096 && hn_req.height <= 4096 && !hn_req.warnings.is_empty(),
            "hy-nomas must clamp oversized 6000x1080 dimensions to <=4096 with warning; got {}x{} warnings={:?}",
            hn_req.width,
            hn_req.height,
            hn_req.warnings
        );
        assert_eq!(
            hn_prep.geometry,
            Some(DenoiseGeometry::video(hn_req.width, hn_req.height, hn_req.num_frames))
        );
        let hn_err = hn
            .parse_prepared(
                "generate",
                &json!({"prompt": "hi", "rogue_field": true}),
                &staged,
                &hn_meta,
            )
            .err()
            .expect("hy-nomas must reject unknown field");
        assert!(hn_err.contains("rogue_field") || hn_err.contains("unknown field"));

        // 3. Kandinsky 6 (`kandinsky-6`): supports `generate` & `upscale`, exposes multi-GPU
        //    Ulysses `parallel_degrees`, enforces HOST_ENVELOPE_FIELDS & deny_unknown_fields.
        let k6 = reg.get("kandinsky-6").expect("kandinsky-6 registered");
        assert_eq!(k6.info().parallel_degrees, &[1, 2, 3, 4, 7, 8]);
        let k6_meta = PrepareMeta {
            application: "kandinsky_6:app",
            variant_name: "kandinsky-6",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let mut k6_payload = json!({
            "prompt": "ocean waves crashing at dusk",
            "duration": 5,
        });
        for field in HOST_ENVELOPE_FIELDS {
            k6_payload
                .as_object_mut()
                .unwrap()
                .insert((*field).into(), json!(null));
        }
        let k6_prep = k6
            .parse_prepared("generate", &k6_payload, &staged, &k6_meta)
            .expect("kandinsky-6 generate parse_prepared");
        let k6_req = k6_prep
            .request
            .downcast_ref::<crate::kandinsky_6_app::Kandinsky6Request>()
            .expect("Kandinsky6Request");
        assert!(!k6_req.upscale);
        assert_eq!(
            k6_prep.geometry,
            Some(DenoiseGeometry::video(k6_req.width, k6_req.height, k6_req.num_frames))
        );
        let k6_up_prep = k6
            .parse_prepared("upscale", &json!({"video": {"asset": "v0"}}), &staged, &k6_meta)
            .expect("kandinsky-6 upscale parse_prepared");
        let k6_up_req = k6_up_prep
            .request
            .downcast_ref::<crate::kandinsky_6_app::Kandinsky6Request>()
            .expect("Kandinsky6Request upscale");
        assert!(k6_up_req.upscale);
        let k6_err = k6
            .parse_prepared(
                "generate",
                &json!({"prompt": "hi", "rogue_field": 9}),
                &staged,
                &k6_meta,
            )
            .err()
            .expect("kandinsky-6 must reject unknown field");
        assert!(k6_err.contains("rogue_field") || k6_err.contains("unknown field"));

        // 4. LTX-2.5 (`ltx25`): preserves 1080p default (`cl-1384`), multi-GPU Ulysses
        //    `parallel_degrees`, Rule #2 retired `negative_prompt` refusal, and deny_unknown_fields.
        let ltx = reg.get("ltx25").expect("ltx25 registered");
        assert_eq!(ltx.info().parallel_degrees, &[1, 2, 3, 4, 7, 8]);
        let ltx_meta = PrepareMeta {
            application: "ltx_2_5:app",
            variant_name: "ltx-2.5",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let mut ltx_payload = json!({
            "prompt": "slow dolly shot through a neon alley in rain",
            "duration_s": 5,
        });
        for field in HOST_ENVELOPE_FIELDS {
            ltx_payload
                .as_object_mut()
                .unwrap()
                .insert((*field).into(), json!(null));
        }
        let ltx_prep = ltx
            .parse_prepared("generate", &ltx_payload, &staged, &ltx_meta)
            .expect("ltx25 default 1080p parse_prepared");
        let ltx_req = ltx_prep
            .request
            .downcast_ref::<crate::ltx25_app::Ltx25Request>()
            .expect("Ltx25Request");
        assert_eq!(
            (ltx_req.width, ltx_req.height),
            (1920, 1088),
            "ltx25 default resolution must remain 1080p (1920x1088, cl-1384)"
        );
        assert_eq!(
            ltx_prep.geometry,
            Some(DenoiseGeometry::video(ltx_req.width, ltx_req.height, ltx_req.num_frames))
        );
        let ltx_ret_err = ltx
            .parse_prepared(
                "generate",
                &json!({"prompt": "hi", "negative_prompt": "blurry"}),
                &staged,
                &ltx_meta,
            )
            .err()
            .expect("ltx25 must refuse retired negative_prompt");
        assert!(ltx_ret_err.contains("negative_prompt"));
        let ltx_err = ltx
            .parse_prepared(
                "generate",
                &json!({"prompt": "hi", "rogue_field": "x"}),
                &staged,
                &ltx_meta,
            )
            .err()
            .expect("ltx25 must reject unknown field");
        assert!(ltx_err.contains("rogue_field") || ltx_err.contains("unknown field"));

        // 5. MiniMax-H3 (`minimax-h3`) + Orbit (`orbit:app` sharing `minimax-h3`):
        //    - T2VA populates `pre_encode_query` and reports `minimax-h3-fl2va`
        //    - Ref2VA skips `pre_encode_query` and overrides `variant_name` to `minimax-h3-ref2va`
        //    - Upscale skips `pre_encode_query`
        //    - Orbit routes via `application: "orbit:app"` / `entrypoint: "orbit"`, skips
        //      `pre_encode_query`, overrides `variant_name` to `minimax-h3-ref2va`, and populates
        //      ORBIT_GENERATED_FRAMES geometry
        //    - Legacy Python diagnostic helpers (`latent_upscale`, etc.) are refused explicitly.
        let h3 = reg.get("minimax-h3").expect("minimax-h3 registered");
        assert_eq!(h3.info().parallel_degrees, &[1, 2, 3, 4, 7, 8]);
        let h3_meta = PrepareMeta {
            application: "minimax_h3:app",
            variant_name: "minimax-h3-fl2va",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let mut h3_t2va_payload = json!({
            "prompt": "cinematic aerial over snow-covered pines",
            "duration_s": 5,
        });
        for field in HOST_ENVELOPE_FIELDS {
            h3_t2va_payload
                .as_object_mut()
                .unwrap()
                .insert((*field).into(), json!(null));
        }
        let h3_t2va_prep = h3
            .parse_prepared("generate", &h3_t2va_payload, &staged, &h3_meta)
            .expect("minimax-h3 T2VA parse_prepared");
        assert!(
            h3_t2va_prep.pre_encode_query.is_some(),
            "minimax-h3 pure T2VA must populate pre_encode_query"
        );
        assert_eq!(
            h3_t2va_prep.variant_name.as_deref(),
            Some("minimax-h3-fl2va")
        );

        let h3_ref_prep = h3
            .parse_prepared(
                "generate",
                &json!({
                    "prompt": {
                        "text": "subject <r:hero> walking down a street",
                        "references": [{"kind": "image", "file": {"asset": "r1"}, "label": "hero"}]
                    }
                }),
                &staged,
                &h3_meta,
            )
            .expect("minimax-h3 Ref2VA parse_prepared");
        assert!(
            h3_ref_prep.pre_encode_query.is_none(),
            "minimax-h3 Ref2VA with references must skip opportunistic pre_encode_query"
        );
        assert_eq!(
            h3_ref_prep.variant_name.as_deref(),
            Some("minimax-h3-ref2va")
        );

        let h3_up_prep = h3
            .parse_prepared(
                "upscale",
                &json!({"video": {"asset": "v0"}, "resolution": "2k"}),
                &staged,
                &h3_meta,
            )
            .expect("minimax-h3 upscale parse_prepared");
        assert!(h3_up_prep.pre_encode_query.is_none());

        let h3_diag_err = h3
            .parse_prepared("latent_upscale", &json!({}), &staged, &h3_meta)
            .err()
            .expect("minimax-h3 must explicitly refuse legacy latent_upscale helper");
        assert!(h3_diag_err.contains("latent_upscale"));

        let h3_err = h3
            .parse_prepared(
                "generate",
                &json!({"prompt": "hi", "rogue_field": 7}),
                &staged,
                &h3_meta,
            )
            .err()
            .expect("minimax-h3 must reject unknown field");
        assert!(h3_err.contains("rogue_field") || h3_err.contains("unknown field"));

        let orbit_meta = PrepareMeta {
            application: "orbit:app",
            variant_name: "minimax-h3-fl2va",
            block_count: 1,
            residency_mode: None,
            output_schema: None,
        };
        let mut orbit_payload = json!({
            "image": {"asset": "img-0"},
            "instructions": "slow clockwise 360 degree orbit",
        });
        for field in HOST_ENVELOPE_FIELDS {
            orbit_payload
                .as_object_mut()
                .unwrap()
                .insert((*field).into(), json!(null));
        }
        let orbit_prep = h3
            .parse_prepared("orbit", &orbit_payload, &staged, &orbit_meta)
            .expect("orbit parse_prepared via minimax-h3");
        assert!(orbit_prep.pre_encode_query.is_none());
        assert_eq!(
            orbit_prep.variant_name.as_deref(),
            Some("minimax-h3-ref2va")
        );
        assert!(matches!(
            orbit_prep.geometry,
            Some(ref g) if g.frames == minimax_h3::ORBIT_GENERATED_FRAMES && g.reference_tokens == 1
        ));
        let orbit_err = h3
            .parse_prepared(
                "orbit",
                &json!({"image": {"asset": "img-0"}, "rogue_field": 3}),
                &staged,
                &orbit_meta,
            )
            .err()
            .expect("orbit must reject unknown field");
        assert!(orbit_err.contains("rogue_field") || orbit_err.contains("unknown field"));
    }
}
