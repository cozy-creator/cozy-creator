//! Declarative `#[entrypoint]` package contract (`EntrypointPackage`) replacing legacy
//! `ModelPlugin` / `ModelSession` (`Owner decision 2026-12-22`, `GEMINI-NEXT-9` §3.1,
//! `GEMINI-NEXT-10` §4).
//!
//! Model crates export pure `#[entrypoint]` functions + one static/constructed [`EntrypointPackage`]
//! carrying catalog [`ModelSpec`], declarative slot mount instructions, and a pure preparation
//! hook — ZERO `ModelPlugin`, ZERO `ModelSession`, ZERO store/OOM/scheduler boilerplate.

#![forbid(unsafe_code)]

use std::any::Any;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use cozy_plugin_spec::{InputFieldSpec, ModelSpec, StagedInputs};
use serde_json::Value;
use strassen::DenoiseGeometry;
use strassen::Engine;
use strassen::adapter::{InferenceProfile, LoraSet, ModelWorkload};
use strassen::author::CheckpointWeightStore;
use strassen::author::registry::{OperationRegistration, OperationRegistry};

use crate::ctx::RunArtifactMeta;
use crate::error::{ModelError, Result};
use crate::text_encoder::TextEncodeRequest;
use crate::weights::WeightSlots;

/// Host construction metadata supplied during `PrepareRequest` and `Invoke`.
#[derive(Debug, Clone, Default)]
pub struct PrepareMeta {
    pub application: String,
    pub variant_name: String,
    pub block_count: usize,
    pub residency_mode: Option<Value>,
    pub single_image_output: bool,
    pub encode_only: bool,
}

/// Optional warm session cache key overrides for a package invocation.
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
    pub slot_name: &'static str,
    pub component_name: &'static str,
    pub fallback_slots: &'static [&'static str],
    pub unbound_leaves: &'static [&'static str],
    pub include_in_warm_key: bool,
}

/// Host-side custom slot mount closure executed once per warm [`crate::HostAuthorSession`].
pub type CustomSlotMountFn = Arc<
    dyn Fn(
            &Arc<Engine>,
            &CheckpointWeightStore,
            &WeightSlots,
            &mut BTreeMap<String, Value>,
            &mut BTreeMap<String, Arc<dyn Any + Send + Sync>>,
        ) -> Result<()>
        + Send
        + Sync,
>;

/// Declarative slot mount kind executed by the host inside [`crate::HostAuthorSession`].
#[derive(Clone)]
pub enum SlotMountKind {
    /// Mount a TensorFS `.cozytensors` checkpoint component into `CheckpointWeightStore`.
    CheckpointComponent {
        /// Ordered candidate component names (e.g. `["transformer", "model"]`).
        preferred_components: Vec<String>,
        /// Allow falling back to the `WeightSlots` component hint or first checkpoint component.
        allow_fallback_component: bool,
        /// Optional pure config-JSON validator run at mount time.
        validate_config_json: Option<fn(&Value) -> Result<()>>,
        /// Optional pure config-JSON transform producing the JSON stored for `req.config(slot)`.
        extract_slot_config: Option<fn(&tensorfs::store::Checkpoint, &str) -> Result<Value>>,
    },
    /// Mount an `AutoencoderKL` / `AutoencoderKLFlux2` checkpoint via `strassen-components`
    /// `mount_autoencoder_kl_checkpoint`, storing its `AutoencoderKlNetConfig` for `req.config`.
    Flux2Vae {
        preferred_components: Vec<String>,
        fallback_from_primary: bool,
    },
    /// Mount a Qwen-Image VAE (`AutoencoderKLQwenImage21` / `AutoencoderKLQwenImage`) via
    /// `strassen-components::vae::mount_qwen_image_vae_bf16`, storing its `QwenImage21VaeConfig`
    /// JSON for `req.config(slot_name)`.
    QwenImageVae {
        preferred_components: Vec<String>,
        fallback_from_primary: bool,
    },
    /// Mount a qualified native `strassen-llm` text encoder (`Qwen3` / `Qwen3-VL` / `Qwen3.5`)
    /// from either TensorFS `.cozytensors` or standalone `.gguf` (+ sibling `mmproj*.gguf`).
    /// When `max_layers` is set, clamps the mounted slot config depth (`config_json_with_depth`).
    /// When no native TE is present and `fallback_template` is set, configures the fallback
    /// `RunCtx::text_encoder()` bridge template cleanly.
    NativeTextEncoder {
        max_layers: Option<usize>,
        fallback_template: Option<fn() -> TextEncodeRequest>,
    },
    /// Model-specific declarative mount executed once when opening a warm session.
    /// Mounts checkpoint weights into the single unified [`CheckpointWeightStore`], records
    /// immutable slot configs for `req.config(slot)`, and optionally populates typed host
    /// resources accessible via `req.host_resource::<T>(key)`.
    Custom { mount: CustomSlotMountFn },
    /// Mount a full generative native `strassen-llm` chat / VLM checkpoint (`Qwen3`, `Qwen3-VL`,
    /// `Qwen3.5`) with LM head, vision tower, tokenizer, optional checkpoint `system_prompt.txt`,
    /// and metadata config stored under `"llm_meta"`. Refuses unsupported architectures cleanly
    /// with `ModelError::LlmUnavailable` and encode-only checkpoints with a clear validation error.
    NativeLlm,
}

/// One declarative weight slot to mount onto a [`crate::HostAuthorSession`].
#[derive(Clone)]
pub struct EntrypointSlotMount {
    /// Target slot name inside `CheckpointWeightStore` & `req.config(slot_name)`.
    pub slot_name: String,
    /// Source slot name inside [`WeightSlots`] (e.g. `"model"`, `"full"`, `"vae"`, `"text_encoder"`).
    pub weight_slot: String,
    /// Optional fallback source slot names inside [`WeightSlots`].
    pub fallback_weight_slots: Vec<String>,
    /// Whether missing this slot is fatal (`true`) or cleanly skipped (`false`).
    pub required: bool,
    pub kind: SlotMountKind,
}

/// Declarative mount plan executed once per warm [`crate::HostAuthorSession`] by the host.
#[derive(Clone, Default)]
pub struct EntrypointMountPlan {
    pub default_slot: String,
    pub slots: Vec<EntrypointSlotMount>,
    pub extra_slot_configs: BTreeMap<String, Value>,
    pub extra_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    pub declared_roles: Vec<String>,
    pub warm_key: Option<WarmSessionKeySpec>,
    /// Optional `(weight_slot, preferred_component)` checked for quant policy validation (`S4`).
    pub primary_quant_slot: Option<(String, Option<String>)>,
    /// Optional `TextEncodeRequest` template applied to `RunCtx::text_encoder()` bridge calls
    /// (for models using host-managed `NativeTeAdapter` with VRAM-hygienic eviction).
    pub text_encode_template: Option<TextEncodeRequest>,
    /// When `true`, host this package on a cooperative single-worker multi-request
    /// [`crate::WorkerLlmHost`] sharing ONE pinned weight set, ONE shared VRAM budget, and ONE
    /// project-scoped prefix cache across concurrent interleaved generations (no request-wide lock).
    pub concurrent_llm_worker: bool,
}

/// Request-scoped custom adapter bundle resolved by [`EntrypointPackage::resolve_request_adapters`]
/// (e.g. MiniMax-H3 PDD-8 Turbo, Plate, ORB360, or Regenerate-2K overlays + companion tables).
pub struct ResolvedRequestAdapters {
    /// Deterministic fingerprint of this adapter configuration (reused across warm requests so
    /// identical PDD-8/Plate stacks skip re-parsing and re-baking!).
    pub fingerprint: Vec<String>,
    /// Combined [`LoraSet`] synced atomically onto the warm session's single weight store.
    pub loras: Arc<LoraSet>,
    /// Companion immutable resources (e.g. `PddOutputHeads`, `AdalnPrunedHostTables`, receipts)
    /// exposed to the `#[entrypoint]` via `req.host_resource::<T>(key)`.
    pub resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
}

/// Optional per-request custom adapter resolver hook on [`EntrypointPackage`].
///
/// Receives `prev_fingerprint`: when the requested adapter stack matches `prev_fingerprint`,
/// returns `Ok(None)` so warm sessions skip re-parsing safetensors and reuse already-baked GPU
/// weights + cached resources with zero overhead!
pub type ResolveRequestAdaptersFn = fn(
    hints: &EntrypointPrepareHints,
    weights: &WeightSlots,
    prev_fingerprint: Option<&[String]>,
) -> Result<Option<ResolvedRequestAdapters>>;

/// Staged input media file to register into `ArtifactStore` before invoking `#[entrypoint]`.
#[derive(Debug, Clone)]
pub struct StagedMediaRegistration {
    pub artifact_id: String,
    pub path: PathBuf,
    pub media_type: String,
}

/// Staged input video file + sampling parameters to decode with real source FPS and per-frame
/// timestamps into `ArtifactStore` before invoking `#[entrypoint]`.
#[derive(Debug, Clone)]
pub struct StagedVideoRegistration {
    pub artifact_id: String,
    pub path: PathBuf,
    pub fps: Option<f64>,
    pub min_frames: Option<usize>,
    pub max_frames: Option<usize>,
    pub max_edge: Option<u32>,
    pub video_end: Option<f64>,
}

/// Pure prepared hints returned by [`EntrypointPackage::prepare`] (both during `PrepareRequest`
/// with `staged = None` and once staged files arrive on `Invoke` with `staged = Some(...)`).
#[derive(Debug, Clone)]
pub struct EntrypointPrepareHints {
    /// Optional target package ID when one `EntrypointPackage` serves companion specs (e.g.
    /// `_/qwen3.5` + `_/qwen3`). Defaults to `pkg.spec().id` when `None`.
    pub target_package: Option<&'static str>,
    /// Canonical `#[entrypoint]` name to dispatch via [`OperationRegistry`].
    pub canonical_entrypoint: String,
    /// Normalized JSON wire payload ready to pass directly into [`OperationRegistry::dispatch`].
    pub payload: Value,
    pub features: BTreeMap<String, Value>,
    pub geometry: Option<DenoiseGeometry>,
    pub adjustments: Vec<Value>,
    /// Hint selecting the turbo/distilled slot (`model`) vs full/base slot (`full`).
    pub turbo: bool,
    pub variant_override: Option<String>,
    /// Explicit companion LoRA slot activations `(slot_name -> strength)`.
    pub lora_activations: BTreeMap<String, f32>,
    /// Optional warm-session cache discriminator tags.
    pub session_key_tags: BTreeMap<String, String>,
    pub steps_hint: usize,
    pub default_profile: InferenceProfile,
    /// Staged input image files to bind into `ArtifactStore` for this invocation (cleaned up via
    /// RAII guard on completion/error/cancel).
    pub staged_media: Vec<StagedMediaRegistration>,
    /// Optional Lanczos3 max-edge resize applied to `staged_media` images when staging (e.g. VLM `max_edge`).
    pub staged_image_max_edge: Option<u32>,
    /// Staged input video files to decode with exact `frame_times` into `ArtifactStore` (cleaned up
    /// via RAII guard on completion/error/cancel).
    pub staged_videos: Vec<StagedVideoRegistration>,
    /// Per-request immutable resolved configs injected into `req.config::<T>(key)` (e.g. Klein's
    /// resolved staged layout geometry used for BOTH admission and execution!).
    pub resolved_slot_configs: BTreeMap<String, Value>,
    /// Initial structured output metadata (prompt, seed, format, single_image_result, etc.).
    pub output_meta: RunArtifactMeta,
}

impl EntrypointPrepareHints {
    pub fn new(canonical_entrypoint: impl Into<String>, payload: Value) -> Self {
        Self {
            target_package: None,
            canonical_entrypoint: canonical_entrypoint.into(),
            payload,
            features: BTreeMap::new(),
            geometry: None,
            adjustments: Vec::new(),
            turbo: false,
            variant_override: None,
            lora_activations: BTreeMap::new(),
            session_key_tags: BTreeMap::new(),
            steps_hint: 1,
            default_profile: InferenceProfile::Quality,
            staged_media: Vec::new(),
            staged_image_max_edge: None,
            staged_videos: Vec::new(),
            resolved_slot_configs: BTreeMap::new(),
            output_meta: RunArtifactMeta::default(),
        }
    }
}

/// Declarative Strassen `#[entrypoint]` package descriptor registered directly with `cozy-runtime`.
pub struct EntrypointPackage {
    pub spec: &'static ModelSpec,
    pub companion_specs: &'static [&'static ModelSpec],
    pub companion_slots: &'static [CompanionSlotSpec],
    pub entrypoints: &'static [&'static OperationRegistration],
    pub workload: Option<ModelWorkload>,
    pub resolve_alias:
        Option<fn(application: &str, entrypoint: &str, payload: &Value) -> Option<&'static str>>,
    pub wire_fields: Option<fn(entrypoint: &str) -> Option<&'static [InputFieldSpec]>>,
    pub prepare: fn(
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
        staged: Option<&StagedInputs>,
    ) -> Result<EntrypointPrepareHints>,
    pub mount_plan: Option<fn(&WeightSlots, &EntrypointPrepareHints) -> Result<EntrypointMountPlan>>,
    pub validate_before_load: Option<fn(&EntrypointPrepareHints, &WeightSlots) -> Result<()>>,
    pub is_excluded_adapter_slot: Option<fn(&str) -> bool>,
    pub resolve_request_adapters: Option<ResolveRequestAdaptersFn>,
}

impl EntrypointPackage {
    #[inline]
    pub fn spec(&self) -> &'static ModelSpec {
        self.spec
    }

    #[inline]
    pub fn parallel_degrees(&self) -> &'static [usize] {
        self.spec.parallel_degrees
    }

    pub fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        if let Some(f) = self.wire_fields {
            return f(entrypoint);
        }
        self.spec.entrypoint(entrypoint).map(|ep| ep.fields)
    }

    pub fn resolve_entrypoint_alias(
        &self,
        application: &str,
        entrypoint: &str,
        payload: &Value,
    ) -> Option<&'static str> {
        self.resolve_alias.and_then(|f| f(application, entrypoint, payload))
    }

    pub fn is_excluded_adapter_slot(&self, slot_name: &str) -> bool {
        self.is_excluded_adapter_slot
            .is_some_and(|f| f(slot_name))
    }

    pub fn find_registration(&self, entrypoint: &str) -> Option<&'static OperationRegistration> {
        self.entrypoints
            .iter()
            .copied()
            .find(|reg| reg.name == entrypoint)
    }

    pub fn build_registry(&self) -> Result<OperationRegistry> {
        let mut reg = OperationRegistry::new();
        for &entry in self.entrypoints {
            reg.register(entry)
                .map_err(|e| ModelError::Execution(format!("register {}: {e}", entry.name)))?;
        }
        Ok(reg)
    }

    pub fn prepare_invocation(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
        staged: Option<&StagedInputs>,
    ) -> Result<EntrypointPrepareHints> {
        (self.prepare)(entrypoint, payload, meta, staged)
    }

    pub fn build_mount_plan(
        &self,
        weights: &WeightSlots,
        hints: &EntrypointPrepareHints,
    ) -> Result<Option<EntrypointMountPlan>> {
        match self.mount_plan {
            Some(f) => f(weights, hints).map(Some),
            None => Ok(None),
        }
    }

    pub fn validate_before_load(
        &self,
        hints: &EntrypointPrepareHints,
        weights: &WeightSlots,
    ) -> Result<()> {
        if let Some(f) = self.validate_before_load {
            f(hints, weights)?;
        }
        Ok(())
    }
}
