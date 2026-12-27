//! Declarative `#[entrypoint]` package contract, `EntrypointPackage` (`Owner decision 2026-12-22`,
//! `GEMINI-NEXT-9` §3.1, `GEMINI-NEXT-10` §4).
//!
//! Model crates export pure `#[entrypoint]` functions + one static/constructed [`EntrypointPackage`]
//! carrying catalog [`ModelSpec`], declarative slot mount instructions, and a pure preparation
//! hook — ZERO store/OOM/scheduler boilerplate.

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

use crate::boundary::{
    BoundaryWirePolicy, PreparedBoundaryState, PreparedInput, TypedInput, TypedPrepareCtx,
    decode_boundary_request, resolve_boundary_staged,
};
use crate::ctx::{BoundReferenceRecord, RunArtifactMeta};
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
    /// The profile the request pins. Without one it runs in the model's own ([`EntrypointPrepareHints::default_profile`]).
    pub profile: Option<InferenceProfile>,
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

    /// Derive a standard warm-session cache key from `(primary, vae, text_encoder)` checkpoint
    /// SHA-256 digests bound in `weights` (`cr-455`).
    pub fn from_image_dit_weights(weights: &WeightSlots) -> Option<Self> {
        let primary = weights
            .checkpoint("transformer")
            .or_else(|| weights.checkpoint("model"))
            .or_else(|| weights.checkpoint("primary"))?;
        let vae = weights
            .checkpoint("vae")
            .filter(|ck| ck.header().component("vae").is_some())
            .or_else(|| {
                primary
                    .header()
                    .component("vae")
                    .is_some()
                    .then_some(primary)
            })
            .or_else(|| weights.checkpoint("vae"));
        let mut spec = Self::new().with_primary_sha(primary.id().sha256.clone());
        if let Some(v) = vae {
            spec = spec.with_vae_tag(v.id().sha256.clone());
        }
        if let Some(te) = weights
            .checkpoint("text_encoder")
            .or_else(|| weights.checkpoint_by_leaf("text_encoder"))
        {
            spec = spec.with_flag("text_encoder", te.id().sha256.clone());
        }
        Some(spec)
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

/// Pure checkpoint-component config extractor executed once per warm session (`cr-455`).
pub type SlotConfigExtractFn =
    Arc<dyn Fn(&tensorfs::store::Checkpoint, &str) -> Result<Value> + Send + Sync>;

/// Build a [`SlotConfigExtractFn`] that enforces `cozytensors/2`, parses a typed config from
/// the resolved component's canonical `config` map via `extract`, and serializes it for
/// `req.config(slot)`.
pub fn slot_config_extractor<C, E>(
    extract: fn(&tensorfs::format::Component) -> std::result::Result<C, E>,
) -> SlotConfigExtractFn
where
    C: serde::Serialize + 'static,
    E: std::fmt::Display + 'static,
{
    Arc::new(move |ckpt, comp_name| {
        if !ckpt.header().is_v2() {
            return Err(ModelError::Weights(
                tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
            ));
        }
        let comp = ckpt
            .component(comp_name)
            .map_err(|e| ModelError::Weights(format!("missing `{comp_name}` component: {e}")))?;
        let cfg = extract(comp).map_err(|e| ModelError::Weights(e.to_string()))?;
        serde_json::to_value(&cfg).map_err(|e| ModelError::Weights(e.to_string()))
    })
}

/// Resolve `(checkpoint, component_name)` for a VAE slot (`vae_slot`, `"transformer"`, `dit_slot`,
/// trying exact then leaf match in order) and enforce `cozytensors/2`.
pub fn resolve_vae_checkpoint_component<'a>(
    weights: &'a WeightSlots, vae_slot: &'a str, dit_slot: &str,
) -> Result<(&'a Arc<tensorfs::store::Checkpoint>, &'a str)> {
    let ckpt = [vae_slot, "transformer", dit_slot]
        .into_iter()
        .find_map(|s| weights.checkpoint(s).or_else(|| weights.checkpoint_by_leaf(s)))
        .ok_or_else(|| ModelError::Weights(format!("missing required VAE checkpoint slot `{vae_slot}`")))?;
    if !ckpt.header().is_v2() {
        return Err(ModelError::Weights(tensorfs::format::V2_REQUIRED_ERROR.to_owned()));
    }
    let comp_name = if ckpt.header().component(vae_slot).is_some() {
        vae_slot
    } else {
        weights.component_name(vae_slot).filter(|c| ckpt.header().component(c).is_some()).unwrap_or(vae_slot)
    };
    Ok((ckpt, comp_name))
}

/// Build a [`CustomSlotMountFn`] that resolves the VAE via [`resolve_vae_checkpoint_component`],
/// mounts it with `mount`, and stores the serialized config JSON in `slot_configs[vae_slot]`.
pub fn vae_slot_mount<C: serde::Serialize + 'static, F>(
    vae_slot: &'static str, dit_slot: &'static str, mount: F,
) -> CustomSlotMountFn
where
    F: Fn(&CheckpointWeightStore, &str, Arc<tensorfs::store::Checkpoint>, &str) -> Result<C> + Send + Sync + 'static,
{
    Arc::new(move |_engine, store, weights, slot_configs, _resources| {
        let (ckpt, comp_name) = resolve_vae_checkpoint_component(weights, vae_slot, dit_slot)?;
        let cfg = mount(store, vae_slot, Arc::clone(ckpt), comp_name)?;
        let json = serde_json::to_value(&cfg).map_err(|e| ModelError::Weights(format!("serialize VAE config: {e}")))?;
        slot_configs.insert(vae_slot.into(), json);
        Ok(())
    })
}

/// Declarative slot mount kind executed by the host inside [`crate::HostAuthorSession`].
#[derive(Clone)]
pub enum SlotMountKind {
    /// Mount a TensorFS `cozytensors/2` checkpoint component into `CheckpointWeightStore`.
    CheckpointComponent {
        /// Ordered candidate component names (e.g. `["transformer", "model"]`).
        preferred_components: Vec<String>,
        /// Optional canonical `cozytensors/2` component `arch` tag (e.g. `COZY_ARCH_RELAYVSR_WAN`).
        /// When set, resolution searches the declared slot, fallback slots, and companion bound
        /// checkpoints for a component matching `arch` and refuses mismatched checkpoints loudly.
        expected_arch: Option<&'static str>,
        /// Allow falling back to the `WeightSlots` component hint or first checkpoint component
        /// when `expected_arch` is `None`.
        allow_fallback_component: bool,
        /// Optional per-key dense-float (`F32`/`F16`/`BF16`) alignment rule run once at mount
        /// time (preserving quantized/encoded weights untouched and skipping already-matching
        /// dtypes). Must return `DType::Bf16`, `DType::Fp16`, or `DType::F32`.
        align_dense_float_to: Option<fn(&str) -> strassen::prelude::DType>,
        /// Optional tensor key filter applied when mounting into `CheckpointWeightStore`
        /// (e.g. skipping training-only heads at eval time).
        key_filter: Option<fn(&str) -> bool>,
        /// Optional pure config-JSON validator run at mount time.
        validate_config_json: Option<fn(&Value) -> Result<()>>,
        /// Optional pure config-JSON transform producing the JSON stored for `req.config(slot)`.
        extract_slot_config: Option<SlotConfigExtractFn>,
    },
    /// Mount a qualified native LLM text encoder (resolved through [`crate::LlmArchRegistry`])
    /// from a TensorFS `cozytensors/2` checkpoint.
    /// When `max_layers` is set, clamps the mounted slot config depth (`config_json_for_depth`).
    /// When no native TE is present and `fallback_template` is set, configures the fallback
    /// `InvocationEnv::text_encoder()` bridge template cleanly.
    NativeTextEncoder {
        max_layers: Option<usize>,
        fallback_template: Option<fn() -> TextEncodeRequest>,
    },
    /// Model-specific declarative mount executed once when opening a warm session.
    /// Mounts checkpoint weights into the single unified [`CheckpointWeightStore`], records
    /// immutable slot configs for `req.config(slot)`, and optionally populates typed host
    /// resources accessible via `req.host_resource::<T>(key)`.
    Custom { mount: CustomSlotMountFn },
    /// Mount a full generative native LLM / VLM checkpoint (resolved through
    /// [`crate::LlmArchRegistry`]) with LM head, vision tower, tokenizer, optional checkpoint
    /// `system_prompt.txt`, optional prompt formatter, and runtime metadata stored under
    /// [`crate::LLM_RUNTIME_RESOURCE_KEY`]. Refuses unsupported architectures
    /// cleanly with `ModelError::LlmUnavailable` and encode-only checkpoints with a clear
    /// validation error.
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
    /// Optional `TextEncodeRequest` template applied to `InvocationEnv::text_encoder()` bridge calls
    /// (for models using host-managed `NativeTeAdapter` with VRAM-hygienic eviction).
    pub text_encode_template: Option<TextEncodeRequest>,
    /// When `true`, host this package on a cooperative single-worker multi-request
    /// [`crate::WorkerLlmHost`] sharing ONE pinned weight set, ONE shared VRAM budget, and ONE
    /// project-scoped prefix cache across concurrent interleaved generations (no request-wide lock).
    pub concurrent_llm_worker: bool,
}

impl EntrypointMountPlan {
    /// Declarative builder for a standard Image DiT + caller-mounted VAE + optional native
    /// Qwen3/Qwen3-VL text encoder package (`flux-3-klein`, `qwen-image-2`, etc.) — keeping
    /// `strassen-model` decoupled from concrete VAE implementations (`cl-1498`, `cr-455`).
    pub fn image_dit<C, E>(
        vae_mount: CustomSlotMountFn,
        extract_dit_config: fn(&tensorfs::format::Component) -> std::result::Result<C, E>,
        te_max_layers: Option<usize>,
        te_fallback_template: Option<fn() -> TextEncodeRequest>,
    ) -> Self
    where
        C: serde::Serialize + 'static,
        E: std::fmt::Display + 'static,
    {
        let extract_slot_config = slot_config_extractor(extract_dit_config);
        Self {
            default_slot: "model".into(),
            slots: vec![
                EntrypointSlotMount {
                    slot_name: "model".into(),
                    weight_slot: "transformer".into(),
                    fallback_weight_slots: vec!["model".into()],
                    required: true,
                    kind: SlotMountKind::CheckpointComponent {
                        preferred_components: vec!["transformer".into(), "model".into()],
                        expected_arch: None,
                        allow_fallback_component: false,
                        align_dense_float_to: None,
                        key_filter: None,
                        validate_config_json: None,
                        extract_slot_config: Some(extract_slot_config),
                    },
                },
                EntrypointSlotMount {
                    slot_name: "vae".into(),
                    weight_slot: "vae".into(),
                    fallback_weight_slots: vec!["transformer".into(), "model".into()],
                    required: true,
                    kind: SlotMountKind::Custom { mount: vae_mount },
                },
                EntrypointSlotMount {
                    slot_name: "text_encoder".into(),
                    weight_slot: "text_encoder".into(),
                    fallback_weight_slots: Vec::new(),
                    required: false,
                    kind: SlotMountKind::NativeTextEncoder {
                        max_layers: te_max_layers,
                        fallback_template: te_fallback_template,
                    },
                },
            ],
            extra_slot_configs: BTreeMap::new(),
            extra_resources: BTreeMap::new(),
            declared_roles: vec!["model".into(), "vae".into(), "text_encoder".into()],
            warm_key: None,
            primary_quant_slot: Some(("transformer".into(), Some("transformer".into()))),
            text_encode_template: None,
            concurrent_llm_worker: false,
        }
    }

    /// Attach a warm-session key derived automatically from `(primary, vae, text_encoder)` SHAs.
    pub fn with_image_dit_warm_key(mut self, weights: &WeightSlots) -> Self {
        self.warm_key = WarmSessionKeySpec::from_image_dit_weights(weights);
        self
    }

    /// Route the `"text_encoder"` role through the host-managed `NativeTeAdapter` bridge using
    /// `template` instead of mounting an in-session [`SlotMountKind::NativeTextEncoder`]
    /// (preserving host-side large-TE streaming, post-encode VRAM hygiene under tight VRAM caps,
    /// and `StageMemoHandle` reuse).
    pub fn with_host_text_encoder_template(mut self, template: TextEncodeRequest) -> Self {
        self.slots
            .retain(|s| !matches!(s.kind, SlotMountKind::NativeTextEncoder { .. }));
        self.text_encode_template = Some(template);
        if !self.declared_roles.iter().any(|r| r == "text_encoder") {
            self.declared_roles.push("text_encoder".into());
        }
        self
    }

    /// Populate [`Self::warm_key`] automatically from every resolved
    /// [`SlotMountKind::CheckpointComponent`] slot (`default_slot` -> `primary_sha`, `"vae"` ->
    /// `vae_tag`, any other slot -> `extra_flags[slot_name]`).
    pub fn with_warm_key_from_slots(mut self, weights: &WeightSlots) -> Self {
        let mut spec = WarmSessionKeySpec::new();
        let mut first_sha: Option<String> = None;
        for slot in &self.slots {
            if let Ok(Some((ck, comp_name))) = resolve_checkpoint_component_slot(weights, slot) {
                let sha = ck.id().sha256.clone();
                if first_sha.is_none() {
                    first_sha = Some(sha.clone());
                }
                if slot.slot_name == self.default_slot {
                    spec = spec.with_primary_sha(sha);
                } else if slot.slot_name == "vae" {
                    spec = spec.with_vae_tag(format!("{sha}:{comp_name}"));
                } else {
                    spec = spec.with_flag(&slot.slot_name, format!("{sha}:{comp_name}"));
                }
            }
        }
        if spec.primary_sha.is_none()
            && let Some(sha) = first_sha
        {
            spec = spec.with_primary_sha(sha);
        }
        if spec.primary_sha.is_some() {
            self.warm_key = Some(spec);
        }
        self
    }
}

/// Resolve the `(checkpoint, component_name)` pair for a declarative
/// [`SlotMountKind::CheckpointComponent`] slot against `weights`, strictly enforcing
/// `cozytensors/2` (`V2_REQUIRED_ERROR`) and matching `expected_arch` across primary, fallback,
/// and companion checkpoints when requested.
pub(crate) fn resolve_checkpoint_component_slot(
    weights: &WeightSlots,
    slot: &EntrypointSlotMount,
) -> Result<Option<(Arc<tensorfs::store::Checkpoint>, String)>> {
    let SlotMountKind::CheckpointComponent {
        preferred_components,
        expected_arch,
        allow_fallback_component,
        ..
    } = &slot.kind
    else {
        return Ok(None);
    };

    let mut candidates: Vec<(Arc<tensorfs::store::Checkpoint>, Option<String>)> = Vec::new();
    let mut seen_shas = std::collections::BTreeSet::new();
    let mut push_candidate =
        |ck: &Arc<tensorfs::store::Checkpoint>, hint: Option<&str>| {
            if seen_shas.insert(ck.id().sha256.clone()) {
                candidates.push((Arc::clone(ck), hint.map(str::to_owned)));
            }
        };

    if let Some((ck, hint)) = weights.checkpoint_and_component_by_leaf(&slot.weight_slot) {
        push_candidate(ck, hint);
    }
    for fb in &slot.fallback_weight_slots {
        if let Some((ck, hint)) = weights.checkpoint_and_component_by_leaf(fb) {
            push_candidate(ck, hint);
        }
    }
    if expected_arch.is_some() {
        for ck in weights.all_checkpoints() {
            push_candidate(&ck, None);
        }
    }

    if candidates.is_empty() {
        return if slot.required {
            Err(ModelError::Weights(format!(
                "missing required checkpoint slot `{}` (mapped to `{}`)",
                slot.weight_slot, slot.slot_name
            )))
        } else {
            Ok(None)
        };
    }

    for (ck, _) in &candidates {
        if !ck.header().is_v2() {
            return Err(ModelError::Weights(
                tensorfs::format::V2_REQUIRED_ERROR.to_owned(),
            ));
        }
    }

    if let Some(arch) = expected_arch {
        for (ck, hint_comp) in &candidates {
            let hdr = ck.header();
            if let Some(name) = preferred_components
                .iter()
                .find(|c| hdr.component(c).is_some() && hdr.component_arch(c) == Some(*arch))
            {
                return Ok(Some((Arc::clone(ck), name.clone())));
            }
            if let Some(hc) = hint_comp.as_deref()
                && hdr.component(hc).is_some()
                && hdr.component_arch(hc) == Some(*arch)
            {
                return Ok(Some((Arc::clone(ck), hc.to_owned())));
            }
            if let Some(comp) = hdr
                .components()
                .iter()
                .find(|c| hdr.component_arch(&c.name) == Some(*arch))
            {
                return Ok(Some((Arc::clone(ck), comp.name.clone())));
            }
        }
        return if slot.required {
            Err(ModelError::Weights(format!(
                "slot `{}` requires a `{arch}` component in bound checkpoints",
                slot.slot_name
            )))
        } else {
            Ok(None)
        };
    }

    let (ck, hint_comp) = &candidates[0];
    let hdr = ck.header();
    let comp_name = preferred_components
        .iter()
        .find(|c| hdr.component(c).is_some())
        .cloned()
        .or_else(|| {
            hint_comp
                .as_deref()
                .filter(|c| hdr.component(c).is_some())
                .map(str::to_owned)
        })
        .or_else(|| {
            (*allow_fallback_component)
                .then(|| ck.components().first().map(|c| c.name.clone()))
                .flatten()
        })
        .ok_or_else(|| {
            ModelError::Weights(format!(
                "slot `{}` checkpoint has none of expected components {:?}",
                slot.slot_name, preferred_components
            ))
        })?;
    Ok(Some((Arc::clone(ck), comp_name)))
}

/// Request-scoped custom adapter bundle resolved by [`EntrypointPackage::resolve_request_adapters`]
/// (e.g. MiniMax-H3 PDD-8 Turbo, Plate, ORB360, or Regenerate-2K overlays + companion tables).
pub struct ResolvedRequestAdapters {
    /// Deterministic fingerprint of this adapter configuration (reused across warm requests so
    /// identical PDD-8/Plate stacks skip re-parsing and re-baking!).
    pub fingerprint: Vec<String>,
    /// Combined [`LoraSet`] synced atomically onto the warm session's single weight store.
    pub loras: Arc<LoraSet>,
    /// Companion immutable resources (e.g. model-specific adapter heads, baked tables, receipts)
    /// exposed to the `#[entrypoint]` via `req.host_resource::<T>(key)`.
    pub resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
}

/// Optional per-request custom adapter resolver hook on [`EntrypointPackage`].
///
/// Asks [`HeldAdapters::serve`] with its fingerprint before it reads anything, and returns `Ok(None)` if they do: the warm
/// session keeps them, merged as they are.
pub type ResolveRequestAdaptersFn = fn(
    hints: &EntrypointPrepareHints,
    weights: &WeightSlots,
    held: &mut HeldAdapters<'_>,
) -> Result<Option<ResolvedRequestAdapters>>;

/// The adapters a warm session holds from its last request.
pub struct HeldAdapters<'a> {
    fingerprint: Option<Vec<String>>,
    drop: &'a mut dyn FnMut(),
}

impl<'a> HeldAdapters<'a> {
    pub fn new(fingerprint: Option<Vec<String>>, drop: &'a mut dyn FnMut()) -> Self {
        Self { fingerprint, drop }
    }

    /// Whether they are what `fingerprint` asks for. If not, they go now, so that the next ones aren't read into RAM beside them.
    pub fn serve(&mut self, fingerprint: &[String]) -> bool {
        let same = self.fingerprint.as_deref() == Some(fingerprint);
        if !same {
            self.let_go();
        }
        same
    }

    pub fn let_go(&mut self) {
        if self.fingerprint.take().is_some() {
            (self.drop)();
        }
    }
}

/// Staged input media file to register into `ArtifactStore` before invoking `#[entrypoint]`.
#[derive(Debug, Clone)]
pub struct StagedMediaRegistration {
    pub artifact_id: String,
    pub path: PathBuf,
    pub media_type: String,
}

impl StagedMediaRegistration {
    /// Build a [`StagedMediaRegistration`] and canonical `"sha256:..."` digest from an
    /// already-resolved staged image, reusing Engine's precomputed `sha256` with zero disk I/O.
    pub fn from_staged_image(
        artifact_id: impl Into<String>,
        media: &cozy_plugin_spec::StagedMedia,
    ) -> Result<(Self, String)> {
        let path = crate::staged_media::staged_image_path(media)?.to_path_buf();
        let digest = crate::staged_media::staged_media_digest(media);
        let media_type = media
            .resolved()
            .map(|r| r.media_type.as_str())
            .filter(|m| m.starts_with("image/"))
            .unwrap_or("image/png")
            .to_owned();
        Ok((
            Self {
                artifact_id: artifact_id.into(),
                path,
                media_type,
            },
            digest,
        ))
    }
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
    /// Optional precomputed `"sha256:<hex>"` digests (`artifact_id -> digest`) from Engine's
    /// `ResolvedStagedMedia` so staging never re-reads or re-hashes files on disk (`cr-455`).
    pub staged_media_digests: BTreeMap<String, String>,
    /// Optional Lanczos3 max-edge resize applied to `staged_media` images when staging (e.g. VLM `max_edge`).
    pub staged_image_max_edge: Option<u32>,
    /// Staged input video files to decode with exact `frame_times` into `ArtifactStore` (cleaned up
    /// via RAII guard on completion/error/cancel).
    pub staged_videos: Vec<StagedVideoRegistration>,
    /// Per-request immutable resolved configs injected into `req.config::<T>(key)` (legacy JSON
    /// path retained ONLY for `minimax-h3` until Track C migrates it to `prepared_resources`).
    pub resolved_slot_configs: BTreeMap<String, Value>,
    /// Typed per-request immutable state objects injected directly into `req.host_resource::<T>`
    /// / `req.prepared::<T>()` with ZERO JSON round-trip (`cr-455`).
    pub prepared_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    /// Already-decoded, staged-resolved concrete `#[entrypoint]` input passed straight into
    /// `OperationRegistry::dispatch_decoded` with ZERO JSON re-parsing (`cr-455`).
    pub decoded_input: PreparedInput,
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
            staged_media_digests: BTreeMap::new(),
            staged_image_max_edge: None,
            staged_videos: Vec::new(),
            resolved_slot_configs: BTreeMap::new(),
            prepared_resources: BTreeMap::new(),
            decoded_input: PreparedInput::default(),
            output_meta: RunArtifactMeta::default(),
        }
    }

    /// Construct hints inside a pure-Rust typed prepare callback — ZERO raw `serde_json::Value`!
    pub fn typed(canonical_entrypoint: impl Into<String>) -> Self {
        Self::new(canonical_entrypoint, Value::Null)
    }

    /// Make an already-resolved input available to `Request::staged_image(id)`.
    /// Call only during the staged pass. Duplicate names would alias another input.
    pub fn stage_image(&mut self, id: &str, media: &cozy_plugin_spec::StagedMedia) -> Result<()> {
        if self.staged_media.iter().any(|item| item.artifact_id == id) {
            return Err(ModelError::InvalidInput(format!("duplicate staged image {id:?}")));
        }
        let (registration, digest) = StagedMediaRegistration::from_staged_image(id, media)?;
        if !digest.is_empty() {
            self.staged_media_digests.insert(id.to_owned(), digest);
        }
        self.staged_media.push(registration);
        Ok(())
    }

    /// Attach a typed prepared state object retrieved inside `#[entrypoint]` via
    /// `req.prepared::<T>()` with ZERO JSON serialization or deserialization (`cr-455`).
    pub fn with_prepared_state<T: Any + Send + Sync + 'static>(mut self, state: T) -> Self {
        self.set_prepared_state(state);
        self
    }

    /// Set the typed per-request prepared state retrieved via `req.prepared::<T>()`.
    pub fn set_prepared_state<T: Any + Send + Sync + 'static>(&mut self, state: T) {
        self.prepared_resources.insert(
            strassen::author::PREPARED_STATE_RESOURCE_KEY.to_owned(),
            Arc::new(state),
        );
    }

    /// Inspect the attached typed prepared state (for tests and mount-plan inspection).
    pub fn prepared_state<T: Any + Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.prepared_resources
            .get(strassen::author::PREPARED_STATE_RESOURCE_KEY)
            .and_then(|res| Arc::clone(res).downcast::<T>().ok())
    }

    /// Set a scheduling feature without requiring model crates to import `serde_json::Value`.
    pub fn set_feature(&mut self, key: impl Into<String>, value: impl Into<Value>) {
        self.features.insert(key.into(), value.into());
    }

    /// Probe and register one staged image under `artifact_id` when `is_staged` is true,
    /// recording its precomputed SHA-256 digest and returning `(probed_dims, digest)`.
    pub fn stage_single_image(
        &mut self,
        is_staged: bool,
        artifact_id: &str,
        media: &cozy_plugin_spec::StagedMedia,
    ) -> Result<(Option<(u32, u32)>, String)> {
        if !is_staged {
            return Ok((None, String::new()));
        }
        let dims = crate::staged_media::probe_staged_image_dims(media);
        let (reg, digest) = StagedMediaRegistration::from_staged_image(artifact_id, media)?;
        if !digest.is_empty() {
            self.staged_media_digests
                .insert(artifact_id.to_owned(), digest.clone());
        }
        self.staged_media.push(reg);
        Ok((dims, digest))
    }

    /// Move out the already-decoded, staged-resolved concrete `#[entrypoint]` input for
    /// zero-reparse dispatch through `OperationRegistry::dispatch_decoded`.
    pub fn take_decoded_input(&self) -> Option<Box<dyn Any + Send + Sync>> {
        self.decoded_input.take()
    }

    /// Construct complete Image DiT [`EntrypointPrepareHints`] (features, [`DenoiseGeometry`],
    /// `staged_media`, `output_meta`, and typed `prepared_state`) from a declarative
    /// [`ImageDitPrepareSummary`] — eliminating copy-pasted feature maps and JSON round-trips
    /// across Image DiT crates (`GEMINI-NEXT-11` §6 / `cr-455`).
    pub fn from_image_dit_summary<S: Any + Send + Sync + 'static>(
        ctx: &TypedPrepareCtx<'_>,
        summary: ImageDitPrepareSummary,
        prepared_state: S,
    ) -> Self {
        let mut hints = Self::typed(ctx.entrypoint).with_prepared_state(prepared_state);
        hints.set_feature("width", summary.width);
        hints.set_feature("height", summary.height);
        hints.set_feature("steps", summary.steps);
        if let Some(g) = summary.guidance_scale {
            hints.set_feature("guidance_scale", g);
        }
        hints.set_feature("seed", summary.seed);
        hints.set_feature("num_images", 1u32);
        hints.set_feature("turbo", summary.turbo);
        hints.set_feature("block_count", ctx.meta.block_count);
        hints.set_feature("output_format", cozy_plugin_spec::ImageFormat::Webp.as_str());
        hints.set_feature("reference_count", summary.reference_count);
        if let Some(ref ar) = summary.aspect_ratio {
            hints.set_feature("aspect_ratio", ar.as_str());
        }
        if let Some(ref mode) = ctx.meta.residency_mode {
            hints.set_feature("residency_mode", mode.clone());
        }
        if let Some(denoise) = summary.upscale_denoise {
            hints.set_feature("upscale", true);
            hints.set_feature("denoise", denoise);
        }
        if summary.edit_preserve {
            hints.set_feature("edit_preserve", true);
        }
        if summary.transparent {
            hints.set_feature("transparent", true);
        }

        hints.geometry = Some(
            DenoiseGeometry::image(summary.width, summary.height)
                .with_text_tokens(summary.text_tokens)
                .with_reference_tokens(summary.reference_tokens),
        );
        hints.adjustments = summary.adjustments.clone();
        hints.turbo = summary.turbo;
        hints.steps_hint = summary.steps.max(1);
        hints.staged_media = summary.staged_media;
        hints.staged_media_digests = summary.staged_media_digests;
        hints.output_meta.prompt = summary.prompt;
        hints.output_meta.width = summary.width;
        hints.output_meta.height = summary.height;
        hints.output_meta.seed = summary.seed;
        hints.output_meta.format = cozy_plugin_spec::ImageFormat::Webp;
        hints.output_meta.has_alpha = summary.transparent;
        hints.output_meta.single_image_result = true;
        hints.output_meta.references = summary.bound_references;
        hints.output_meta.adjustments = summary.adjustments;
        hints.output_meta.echo_input("steps", summary.steps);
        if let Some(g) = summary.guidance_scale {
            hints.output_meta.echo_input("guidance", g);
        }
        hints
    }
}

/// Declarative Image DiT prepare summary converted directly into [`EntrypointPrepareHints`]
/// via [`EntrypointPrepareHints::from_image_dit_summary`] (`GEMINI-NEXT-11` §6 / `cr-455`).
pub struct ImageDitPrepareSummary {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    pub seed: u64,
    pub turbo: bool,
    pub text_tokens: u32,
    pub reference_tokens: u32,
    pub reference_count: usize,
    pub aspect_ratio: Option<String>,
    pub guidance_scale: Option<f32>,
    pub upscale_denoise: Option<f64>,
    pub edit_preserve: bool,
    pub transparent: bool,
    pub adjustments: Vec<Value>,
    pub staged_media: Vec<StagedMediaRegistration>,
    pub staged_media_digests: BTreeMap<String, String>,
    pub bound_references: Vec<BoundReferenceRecord>,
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

/// Type-erased pure-Rust prepare callback bound to one `#[entrypoint]` operation (`cr-455`).
pub type TypedPrepareFn = Arc<
    dyn Fn(&TypedInput<'_>, &TypedPrepareCtx<'_>) -> Result<EntrypointPrepareHints> + Send + Sync,
>;

/// Declarative mount plan callback on [`TypedEntrypointPackage`].
pub type MountPlanFn =
    Arc<dyn Fn(&WeightSlots, &EntrypointPrepareHints) -> Result<EntrypointMountPlan> + Send + Sync>;

/// Canonical typed `#[entrypoint]` package contract (`Owner decision 2026-12-22`, `cr-455`).
///
/// `cozy-runtime` / `strassen-model` owns 100% of request JSON parsing, normalization,
/// `BoundaryOverrides` extraction, single-pass `ModelInputs` decoding, and in-place `StagedInputs`
/// resolution. Model crates provide ONLY pure typed Rust callbacks
/// `fn(&Input, &TypedPrepareCtx<'_>) -> Result<EntrypointPrepareHints>` and declarative mount plans.
pub struct TypedEntrypointPackage {
    pub spec: &'static ModelSpec,
    pub companion_specs: &'static [&'static ModelSpec],
    pub companion_slots: &'static [CompanionSlotSpec],
    pub entrypoints: Vec<&'static OperationRegistration>,
    pub prepare_hooks: BTreeMap<(&'static str, &'static str), TypedPrepareFn>,
    pub workload: Option<ModelWorkload>,
    pub wire_policy: BoundaryWirePolicy,
    pub select_spec: Option<fn(&PrepareMeta) -> &'static ModelSpec>,
    pub resolve_alias:
        Option<fn(application: &str, entrypoint: &str, payload: &Value) -> Option<&'static str>>,
    pub wire_fields: Option<fn(entrypoint: &str) -> Option<&'static [InputFieldSpec]>>,
    pub mount_plan: Option<MountPlanFn>,
    pub validate_before_load: Option<fn(&EntrypointPrepareHints, &WeightSlots) -> Result<()>>,
    pub is_excluded_adapter_slot: Option<fn(&str) -> bool>,
    pub resolve_request_adapters: Option<ResolveRequestAdaptersFn>,
}

impl TypedEntrypointPackage {
    pub fn new(spec: &'static ModelSpec) -> Self {
        Self {
            spec,
            companion_specs: &[],
            companion_slots: &[],
            entrypoints: Vec::new(),
            prepare_hooks: BTreeMap::new(),
            workload: None,
            wire_policy: BoundaryWirePolicy::strict(),
            select_spec: None,
            resolve_alias: None,
            wire_fields: None,
            mount_plan: None,
            validate_before_load: None,
            is_excluded_adapter_slot: None,
            resolve_request_adapters: None,
        }
    }

    pub fn with_companion_specs(mut self, specs: &'static [&'static ModelSpec]) -> Self {
        self.companion_specs = specs;
        self
    }

    pub fn with_companion_slots(mut self, slots: &'static [CompanionSlotSpec]) -> Self {
        self.companion_slots = slots;
        self
    }

    /// Register one `#[entrypoint]` operation paired with its pure-Rust typed prepare callback
    /// `fn(&I, &TypedPrepareCtx<'_>) -> Result<EntrypointPrepareHints>` (zero raw JSON!).
    pub fn with_entrypoint<I: 'static>(
        mut self,
        reg: &'static OperationRegistration,
        prepare: fn(&I, &TypedPrepareCtx<'_>) -> Result<EntrypointPrepareHints>,
    ) -> Self {
        self.entrypoints.push(reg);
        let hook: TypedPrepareFn = Arc::new(move |input, ctx| prepare(input.downcast_ref::<I>()?, ctx));
        self.prepare_hooks.insert((reg.package, reg.name), hook);
        self
    }

    /// Register one `#[entrypoint]` operation using runtime default preparation hints.
    pub fn with_default_entrypoint(mut self, reg: &'static OperationRegistration) -> Self {
        self.entrypoints.push(reg);
        self
    }

    pub fn with_workload(mut self, workload: ModelWorkload) -> Self {
        self.workload = Some(workload);
        self
    }

    pub fn with_wire_policy(mut self, policy: BoundaryWirePolicy) -> Self {
        self.wire_policy = policy;
        self
    }

    pub fn with_select_spec(mut self, f: fn(&PrepareMeta) -> &'static ModelSpec) -> Self {
        self.select_spec = Some(f);
        self
    }

    pub fn with_resolve_alias(
        mut self,
        f: fn(application: &str, entrypoint: &str, payload: &Value) -> Option<&'static str>,
    ) -> Self {
        self.resolve_alias = Some(f);
        self
    }

    pub fn with_wire_fields(
        mut self,
        f: fn(entrypoint: &str) -> Option<&'static [InputFieldSpec]>,
    ) -> Self {
        self.wire_fields = Some(f);
        self
    }

    pub fn with_mount_plan<F>(mut self, f: F) -> Self
    where
        F: Fn(&WeightSlots, &EntrypointPrepareHints) -> Result<EntrypointMountPlan>
            + Send
            + Sync
            + 'static,
    {
        self.mount_plan = Some(Arc::new(f));
        self
    }

    /// Transform the already-configured [`EntrypointMountPlan`] (e.g. adding extra declared roles
    /// or companion-aware warm keys onto [`crate::image_dit_package`]).
    pub fn map_mount_plan<F>(mut self, f: F) -> Self
    where
        F: Fn(&WeightSlots, &EntrypointPrepareHints, EntrypointMountPlan) -> Result<EntrypointMountPlan>
            + Send
            + Sync
            + 'static,
    {
        let prev = self.mount_plan.take();
        self.mount_plan = Some(Arc::new(move |weights, hints| {
            let base = match prev.as_ref() {
                Some(p) => p(weights, hints)?,
                None => EntrypointMountPlan::default(),
            };
            f(weights, hints, base)
        }));
        self
    }

    pub fn with_validate_before_load(
        mut self,
        f: fn(&EntrypointPrepareHints, &WeightSlots) -> Result<()>,
    ) -> Self {
        self.validate_before_load = Some(f);
        self
    }

    pub fn with_is_excluded_adapter_slot(mut self, f: fn(&str) -> bool) -> Self {
        self.is_excluded_adapter_slot = Some(f);
        self
    }

    pub fn with_resolve_request_adapters(mut self, f: ResolveRequestAdaptersFn) -> Self {
        self.resolve_request_adapters = Some(f);
        self
    }

    #[inline]
    pub fn spec(&self) -> &'static ModelSpec {
        self.spec
    }

    #[inline]
    pub fn parallel_degrees(&self) -> &'static [usize] {
        self.spec.parallel_degrees
    }

    #[inline]
    pub fn is_weightless(&self) -> bool {
        self.mount_plan.is_none()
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
        self.resolve_alias
            .and_then(|f| f(application, entrypoint, payload))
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

    pub fn find_registration_for(
        &self,
        package: &str,
        entrypoint: &str,
    ) -> Option<&'static OperationRegistration> {
        self.entrypoints
            .iter()
            .copied()
            .find(|reg| reg.package == package && reg.name == entrypoint)
    }

    pub fn build_registry(&self) -> Result<OperationRegistry> {
        let mut reg = OperationRegistry::new();
        for &entry in &self.entrypoints {
            reg.register(entry)
                .map_err(|e| ModelError::Execution(format!("register {}: {e}", entry.name)))?;
        }
        Ok(reg)
    }

    fn resolve_target_spec_and_registration(
        &self,
        entrypoint: &str,
        meta: &PrepareMeta,
    ) -> Result<(&'static ModelSpec, &'static OperationRegistration)> {
        let mut spec = self.select_spec.map_or(self.spec, |f| f(meta));
        let trimmed = entrypoint.trim();
        let reg = if trimmed.is_empty() {
            spec.entrypoints
                .iter()
                .find_map(|ep| self.find_registration_for(spec.id, ep.name))
                .or_else(|| {
                    self.entrypoints
                        .iter()
                        .copied()
                        .find(|r| r.package == spec.id)
                })
                .ok_or_else(|| {
                    ModelError::InvalidInput(format!(
                        "package `{}` has no default entrypoint registered",
                        spec.id
                    ))
                })?
        } else if let Some(found) = self.find_registration_for(spec.id, trimmed) {
            found
        } else if let Some((comp_spec, found)) = self
            .companion_specs
            .iter()
            .find_map(|&cs| self.find_registration_for(cs.id, trimmed).map(|r| (cs, r)))
        {
            spec = comp_spec;
            found
        } else {
            return Err(ModelError::InvalidInput(format!(
                "package `{}` does not support entrypoint `{trimmed}`",
                spec.id
            )));
        };
        Ok((spec, reg))
    }

    fn run_typed_prepare(
        &self,
        state: &PreparedBoundaryState,
        staged: Option<&StagedInputs>,
    ) -> Result<EntrypointPrepareHints> {
        let ctx = TypedPrepareCtx {
            target_package: state.spec.id,
            entrypoint: &state.canonical_entrypoint,
            meta: &state.meta,
            overrides: &state.overrides,
            is_staged: staged.is_some(),
            staged,
        };
        let mut hints = match self
            .prepare_hooks
            .get(&(state.registration.package, state.registration.name))
        {
            Some(hook) => state
                .decoded_input
                .with_ref(|any| hook(&TypedInput::new(any), &ctx))?,
            None => EntrypointPrepareHints::typed(state.registration.name),
        };
        if hints.target_package.is_none() {
            hints.target_package = Some(state.spec.id);
        }
        hints.decoded_input = state.decoded_input.clone();
        Ok(hints)
    }

    /// Stage 1 (`PrepareRequest`): decode wire JSON ONCE into typed `ModelInputs` and run the
    /// pure-Rust typed prepare callback with `ctx.is_staged = false` (`cr-455`).
    pub fn begin_prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<(PreparedBoundaryState, EntrypointPrepareHints)> {
        let effective = self
            .resolve_entrypoint_alias(&meta.application, entrypoint, &payload)
            .unwrap_or(entrypoint);
        let (spec, reg) = self.resolve_target_spec_and_registration(effective, meta)?;
        let state = decode_boundary_request(spec, reg, self.wire_policy, payload, meta)?;
        let hints = self.run_typed_prepare(&state, None)?;
        Ok((state, hints))
    }

    /// Stage 2 (`Invoke`): resolve staged media IN PLACE on the already-decoded `ModelInputs`
    /// (**zero JSON re-parsing!**) and re-run the pure-Rust typed prepare callback with
    /// `ctx.is_staged = true` (`cr-455`).
    pub fn resolve_staged_prepare(
        &self,
        state: &mut PreparedBoundaryState,
        staged: &StagedInputs,
    ) -> Result<EntrypointPrepareHints> {
        resolve_boundary_staged(state, staged)?;
        self.run_typed_prepare(state, Some(staged))
    }

    /// One-shot convenience wrapper (used by tests and standalone `invoke_entrypoint`) decoding
    /// ONCE and optionally resolving staged inputs in-place.
    pub fn prepare_invocation(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
        staged: Option<&StagedInputs>,
    ) -> Result<EntrypointPrepareHints> {
        let (mut state, hints) = self.begin_prepare(entrypoint, payload, meta)?;
        match staged {
            Some(staged_in) => self.resolve_staged_prepare(&mut state, staged_in),
            None => Ok(hints),
        }
    }

    pub fn build_mount_plan(
        &self,
        weights: &WeightSlots,
        hints: &EntrypointPrepareHints,
    ) -> Result<Option<EntrypointMountPlan>> {
        match &self.mount_plan {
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

/// Unified runtime registration handle bridging [`TypedEntrypointPackage`] (canonical `cr-455`
/// zero-JSON path) and legacy raw [`EntrypointPackage`] (retained temporarily ONLY for
/// `minimax-h3` until Track C converts it).
pub enum RegisteredPackage {
    Typed(TypedEntrypointPackage),
    LegacyRaw(EntrypointPackage),
}

impl From<TypedEntrypointPackage> for RegisteredPackage {
    fn from(pkg: TypedEntrypointPackage) -> Self {
        Self::Typed(pkg)
    }
}

impl From<EntrypointPackage> for RegisteredPackage {
    fn from(pkg: EntrypointPackage) -> Self {
        Self::LegacyRaw(pkg)
    }
}

impl RegisteredPackage {
    #[inline]
    pub fn spec(&self) -> &'static ModelSpec {
        match self {
            Self::Typed(p) => p.spec(),
            Self::LegacyRaw(p) => p.spec(),
        }
    }

    #[inline]
    pub fn companion_specs(&self) -> &'static [&'static ModelSpec] {
        match self {
            Self::Typed(p) => p.companion_specs,
            Self::LegacyRaw(p) => p.companion_specs,
        }
    }

    #[inline]
    pub fn companion_slots(&self) -> &'static [CompanionSlotSpec] {
        match self {
            Self::Typed(p) => p.companion_slots,
            Self::LegacyRaw(p) => p.companion_slots,
        }
    }

    #[inline]
    pub fn entrypoints(&self) -> &[&'static OperationRegistration] {
        match self {
            Self::Typed(p) => &p.entrypoints,
            Self::LegacyRaw(p) => p.entrypoints,
        }
    }

    #[inline]
    pub fn workload(&self) -> Option<ModelWorkload> {
        match self {
            Self::Typed(p) => p.workload,
            Self::LegacyRaw(p) => p.workload,
        }
    }

    #[inline]
    pub fn parallel_degrees(&self) -> &'static [usize] {
        self.spec().parallel_degrees
    }

    #[inline]
    pub fn is_weightless(&self) -> bool {
        match self {
            Self::Typed(p) => p.is_weightless(),
            Self::LegacyRaw(p) => p.mount_plan.is_none(),
        }
    }

    pub fn wire_fields_for_entrypoint(&self, entrypoint: &str) -> Option<&'static [InputFieldSpec]> {
        match self {
            Self::Typed(p) => p.wire_fields_for_entrypoint(entrypoint),
            Self::LegacyRaw(p) => p.wire_fields_for_entrypoint(entrypoint),
        }
    }

    pub fn resolve_entrypoint_alias(
        &self,
        application: &str,
        entrypoint: &str,
        payload: &Value,
    ) -> Option<&'static str> {
        match self {
            Self::Typed(p) => p.resolve_entrypoint_alias(application, entrypoint, payload),
            Self::LegacyRaw(p) => p.resolve_entrypoint_alias(application, entrypoint, payload),
        }
    }

    pub fn is_excluded_adapter_slot(&self, slot_name: &str) -> bool {
        match self {
            Self::Typed(p) => p.is_excluded_adapter_slot(slot_name),
            Self::LegacyRaw(p) => p.is_excluded_adapter_slot(slot_name),
        }
    }

    pub fn find_registration(&self, entrypoint: &str) -> Option<&'static OperationRegistration> {
        match self {
            Self::Typed(p) => p.find_registration(entrypoint),
            Self::LegacyRaw(p) => p.find_registration(entrypoint),
        }
    }

    pub fn resolve_request_adapters(&self) -> Option<ResolveRequestAdaptersFn> {
        match self {
            Self::Typed(p) => p.resolve_request_adapters,
            Self::LegacyRaw(p) => p.resolve_request_adapters,
        }
    }

    pub fn begin_prepare(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
    ) -> Result<(Option<PreparedBoundaryState>, EntrypointPrepareHints)> {
        match self {
            Self::Typed(p) => {
                let (state, hints) = p.begin_prepare(entrypoint, payload, meta)?;
                Ok((Some(state), hints))
            }
            Self::LegacyRaw(p) => {
                let hints = p.prepare_invocation(entrypoint, payload, meta, None)?;
                Ok((None, hints))
            }
        }
    }

    pub fn resolve_staged_prepare(
        &self,
        state: &mut PreparedBoundaryState,
        staged: &StagedInputs,
    ) -> Result<EntrypointPrepareHints> {
        match self {
            Self::Typed(p) => p.resolve_staged_prepare(state, staged),
            Self::LegacyRaw(_) => Err(ModelError::Execution(
                "resolve_staged_prepare called on legacy raw package".into(),
            )),
        }
    }

    pub fn prepare_invocation(
        &self,
        entrypoint: &str,
        payload: Value,
        meta: &PrepareMeta,
        staged: Option<&StagedInputs>,
    ) -> Result<EntrypointPrepareHints> {
        match self {
            Self::Typed(p) => p.prepare_invocation(entrypoint, payload, meta, staged),
            Self::LegacyRaw(p) => p.prepare_invocation(entrypoint, payload, meta, staged),
        }
    }

    pub fn build_mount_plan(
        &self,
        weights: &WeightSlots,
        hints: &EntrypointPrepareHints,
    ) -> Result<Option<EntrypointMountPlan>> {
        match self {
            Self::Typed(p) => p.build_mount_plan(weights, hints),
            Self::LegacyRaw(p) => p.build_mount_plan(weights, hints),
        }
    }

    pub fn validate_before_load(
        &self,
        hints: &EntrypointPrepareHints,
        weights: &WeightSlots,
    ) -> Result<()> {
        match self {
            Self::Typed(p) => p.validate_before_load(hints, weights),
            Self::LegacyRaw(p) => p.validate_before_load(hints, weights),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ckpt(store: &tensorfs::store::Store, tag: u8, comp_name: &str, v2: bool) -> Arc<tensorfs::store::Checkpoint> {
        use tensorfs::format::*;
        let obj = store.put_bytes(&vec![tag; SLAB_ALIGN as usize]).unwrap();
        let aligned_bytes = obj.length;
        let comp = Component {
            name: comp_name.into(),
            class: ClassRef::new("test", "1", comp_name),
            tensors: vec![Tensor { key: "w".into(), dtype: Dtype::BF16, shape: vec![1], body: Body::Data(Location { chunk: 0, offset: 0, length: 2 }) }],
            ..Default::default()
        };
        let header = if v2 {
            Header::new_v2(vec![obj], None, vec![ComponentV2 {
                component: comp,
                arch: "cozy.test.vae/1".into(),
                groups: BTreeMap::from([(GROUP_PINNED_SHARED, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes })]),
                tensor_groups: vec![GROUP_PINNED_SHARED],
            }], Metadata::new()).unwrap()
        } else {
            Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap()
        };
        let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
    }

    #[test]
    fn resolve_vae_checkpoint_component_preserves_fallback_order_and_refuses_v1() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path().join("store")).unwrap();
        assert!(resolve_vae_checkpoint_component(&WeightSlots::new(), "vae", "model").is_err());

        let mut w_v1 = WeightSlots::new();
        w_v1.insert_checkpoint("vae", make_ckpt(&store, 1, "vae", false), None);
        assert!(resolve_vae_checkpoint_component(&w_v1, "vae", "model").unwrap_err().to_string().contains(tensorfs::format::V2_REQUIRED_ERROR));

        let mut w = WeightSlots::new();
        for (idx, (slot, comp, hint)) in [
            ("gen.models.model", "vae", None),
            ("model", "vae", None),
            ("gen.models.transformer", "vae", None),
            ("transformer", "vae", None),
            ("gen.models.vae", "vae", None),
            ("vae", "custom_vae", Some("custom_vae")),
        ].into_iter().enumerate() {
            let ck = make_ckpt(&store, idx as u8 + 2, comp, true);
            w.insert_checkpoint(slot, Arc::clone(&ck), hint.map(str::to_owned));
            let (got_ck, got_comp) = resolve_vae_checkpoint_component(&w, "vae", "model").unwrap();
            assert_eq!((got_ck.id().sha256.as_str(), got_comp), (ck.id().sha256.as_str(), comp));
        }

        let mount_fn = vae_slot_mount("vae", "model", |_st, slot, _ck, comp| Ok(serde_json::json!({ "slot": slot, "comp": comp })));
        let (mut slot_configs, mut resources) = (BTreeMap::new(), BTreeMap::new());
        mount_fn(&Engine::cpu(strassen::SmArch::Sm89), &CheckpointWeightStore::new(), &w, &mut slot_configs, &mut resources).unwrap();
        assert_eq!(slot_configs["vae"], serde_json::json!({ "slot": "vae", "comp": "custom_vae" }));
    }
}
