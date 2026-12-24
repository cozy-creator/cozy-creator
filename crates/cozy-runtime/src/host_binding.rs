//! Minimal runtime host binding, policy, execution context, and output types shared between
//! `server.rs` and `plugin_host.rs` (`cr-410` Wave 5).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use serde_json::Value;
use strassen::adapter::{AttentionBackend, InferenceProfile, QuantPolicy};
use strassen::author::{ChildDispatcher, ChildWaitPermit};
use strassen::internal::tokenizer::Tokenizer;
use strassen::{Error, Result};
use tensorfs::store::{Checkpoint, ObjectFetcher};

use crate::media_io::{ImageFormat, StagedInputError};
use crate::plugin_host::TeBinding;
use crate::server::{GeneratedImage, OutputSchema};

// ============================================================================
// Host Envelope & Engine System Fields
// ============================================================================

/// Genuine host-consumed envelope fields (`ExecutorSession::apply_attention_kernel_pin` and
/// `lora_mode`) that the host or Engine may forward alongside any callable's request payload.
///
/// Owner decision (2026-12-22 / `cr-455` / `cl-1453`): retired options (such as `face_identity`),
/// model-specific fields not declared by an entrypoint (such as non-null `edit_frame` on a
/// non-edit entrypoint), and arbitrary unknown keys are NEVER silently stripped here — they must
/// fail fast with explicit refusals.
pub const HOST_ENVELOPE_FIELDS: &[&str] = &[
    "profile",
    "attention_backend",
    "attention_kernel",
    "lora_mode",
];

/// Return a shallow copy of `payload` with unconsumed [`HOST_ENVELOPE_FIELDS`] stripped while
/// keeping every field listed in `consumed_fields` AND every non-host field intact so
/// `#[derive(ModelInputs)]` strict wire parsing still refuses arbitrary unknown keys loudly.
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
/// keeping every field listed in `consumed_fields` AND every non-host field intact.
pub fn strip_unconsumed_host_fields(payload: &Value, consumed_fields: &[&str]) -> Value {
    strip_unconsumed_host_fields_with_adjustments(payload, consumed_fields, "", "").0
}

// ============================================================================
// Binding, LoadCtx, RunCtx, Policies, and Outputs
// ============================================================================

/// Read-only view of a loaded construction's bound checkpoints and resolved metadata passed into
/// [`crate::plugin_host::PluginHost::execute_prepared`].
pub struct AppBinding<'a> {
    pub family: &'static str,
    pub variant_name: &'a str,
    pub primary_checkpoint: Arc<Checkpoint>,
    /// Primary resolved component name for `primary_checkpoint` (e.g. `"prompt_upsampler"` when
    /// binding `prunaai/p-h3-image@0.2.1:prompt_upsampler` into `qwen3.5/ask`, or `"transformer"`).
    pub primary_component: Option<&'a str>,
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
    /// Optional explicit per-slot component names matching `LoadedSlot.component`.
    pub slot_components: BTreeMap<&'a str, Option<&'a str>>,
    /// Optional per-slot TensorFS store paths matching `LoadedSlot.store_path`.
    pub slot_store_paths: BTreeMap<&'a str, Option<&'a Path>>,
    /// Slot names explicitly unbound on this `Invoke` (`invoke.sources.get(k) == Some("")`).
    pub unbound_slots: BTreeSet<String>,
    /// Structured `(code, reason)` map from `Invoke.unbound` for rich per-invoke refusal messages.
    pub invoke_unbound: &'a BTreeMap<String, (String, String)>,
    pub tokenizer: Option<Arc<Tokenizer>>,
    pub tokenizer_2: Option<Arc<Tokenizer>>,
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

    /// Return the explicit component name bound to `slot_name`, if any.
    pub fn slot_component(&self, slot_name: &str) -> Option<&str> {
        self.slot_components.get(slot_name).copied().flatten()
    }

    /// Select the explicit component name corresponding to the active DiT/LLM primary checkpoint.
    pub fn active_primary_component(&self, active_dit: &Arc<Checkpoint>, turbo: bool) -> Option<&str> {
        let find_comp = |leaf: &str| -> Option<&str> {
            self.active_slots()
                .find(|(k, _)| slot_leaf_name(k) == leaf)
                .and_then(|(k, _)| self.slot_component(k))
        };
        let slot_comp = if turbo {
            find_comp("model").or_else(|| find_comp("full"))
        } else {
            find_comp("full").or_else(|| find_comp("model"))
        };
        slot_comp.or_else(|| {
            Arc::ptr_eq(active_dit, &self.primary_checkpoint)
                .then_some(self.primary_component)
                .flatten()
        })
    }

    /// Select active `(dit, vae)` checkpoints (`"model"` when `turbo == true`, `"full"` when
    /// `turbo == false`, plus unbound explicit-VAE fallback to `active_dit`'s bundled `"vae"` /
    /// `"vae_decoder"`).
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

        let active_dit_has_bundled_vae = active_dit.header().component("vae").is_some()
            || active_dit.header().component("vae_decoder").is_some();

        let active_vae = if self.vae_explicit {
            let explicit_bound = self
                .active_slots()
                .find(|(k, _)| {
                    let leaf = slot_leaf_name(k).to_ascii_lowercase();
                    matches!(leaf.as_str(), "vae" | "video_vae" | "vae_decoder")
                })
                .map(|(_, ck)| Arc::clone(ck));
            explicit_bound
                .or_else(|| active_dit_has_bundled_vae.then(|| Arc::clone(&active_dit)))
                .or_else(|| self.vae_checkpoint.clone())
        } else if active_dit_has_bundled_vae {
            Some(Arc::clone(&active_dit))
        } else {
            self.vae_checkpoint.clone()
        };

        (active_dit, active_vae)
    }

    /// Lazily open any bound per-invoke `weights: true` checkpoints delivered in `invoke_sources`,
    /// skipping slots already bound or marked unbound.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal", test)), allow(dead_code))]
    pub fn open_invoke_source_checkpoints(&self) -> Result<Vec<(String, Arc<Checkpoint>)>> {
        crate::server::open_invoke_source_checkpoints_from_binding(self)
    }
}

/// Metadata available during `PrepareRequest` before device execution.
#[derive(Default)]
pub struct PrepareMeta<'a> {
    pub application: &'a str,
    pub variant_name: &'a str,
    pub block_count: usize,
    pub residency_mode: Option<Value>,
    pub output_schema: Option<&'a OutputSchema>,
    pub encode_only: bool,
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

/// Device & budget context passed into warm session loading.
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

/// Host runtime context passed into [`crate::plugin_host::PluginHost::execute_prepared`].
pub struct RunCtx<'a> {
    request_id: &'a str,
    cancel: Arc<AtomicBool>,
    writer: &'a mut (dyn Write + Send),
    warnings: Vec<Value>,
    policies: RunPolicies,
    target_devices: &'a [i32],
    process_group: Option<Arc<strassen::engine::ProcessGroup>>,
    te_binding: Option<&'a TeBinding>,
    scratch_base: Option<&'a Path>,
    authority_scope: Option<String>,
    child_dispatcher: Option<Arc<dyn ChildDispatcher>>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    resume_checkpoint: Option<Arc<[u8]>>,
    pause_checkpoint_path: Option<PathBuf>,
}

impl<'a> RunCtx<'a> {
    pub fn new(
        request_id: &'a str,
        cancel: Arc<AtomicBool>,
        writer: &'a mut (dyn Write + Send),
        policies: RunPolicies,
    ) -> Self {
        Self {
            request_id,
            cancel,
            writer,
            warnings: Vec::new(),
            policies,
            target_devices: &[],
            process_group: None,
            te_binding: None,
            scratch_base: None,
            authority_scope: None,
            child_dispatcher: None,
            wait_permit: None,
            resume_checkpoint: None,
            pause_checkpoint_path: None,
        }
    }

    pub fn with_authority_scope(mut self, scope: Option<String>) -> Self {
        self.authority_scope = scope.filter(|s| !s.trim().is_empty());
        self
    }

    pub fn with_resume_checkpoint(mut self, bytes: Option<Arc<[u8]>>) -> Self {
        self.resume_checkpoint = bytes;
        self
    }

    pub fn with_pause_checkpoint_path(mut self, path: Option<PathBuf>) -> Self {
        self.pause_checkpoint_path = path;
        self
    }

    pub fn with_child_dispatcher(mut self, d: Arc<dyn ChildDispatcher>) -> Self { self.child_dispatcher = Some(d); self }
    pub fn with_wait_permit(mut self, p: Arc<dyn ChildWaitPermit>) -> Self { self.wait_permit = Some(p); self }

    pub fn with_scratch_base(mut self, base: &'a Path) -> Self {
        self.scratch_base = Some(base);
        self
    }

    pub fn with_target_devices(mut self, target_devices: &'a [i32]) -> Self {
        self.target_devices = target_devices;
        self
    }

    pub fn with_process_group(
        mut self,
        pg: Arc<strassen::engine::ProcessGroup>,
    ) -> Self {
        self.process_group = Some(pg);
        self
    }

    /// Bind the construction's LLM text encoder (served only by [`crate::plugin_host::NativeTeAdapter`]).
    pub fn with_te_binding(mut self, binding: Option<&'a TeBinding>) -> Self {
        self.te_binding = binding;
        self
    }

    #[inline]
    pub fn request_id(&self) -> &'a str {
        self.request_id
    }

    #[inline]
    pub fn policies(&self) -> &RunPolicies {
        &self.policies
    }

    #[inline]
    pub fn target_devices(&self) -> &'a [i32] {
        self.target_devices
    }

    #[inline]
    pub fn process_group(&self) -> Option<&Arc<strassen::engine::ProcessGroup>> {
        self.process_group.as_ref()
    }

    #[inline]
    pub fn te_binding(&self) -> Option<&'a TeBinding> {
        self.te_binding
    }

    #[inline]
    pub fn authority_scope(&self) -> Option<&str> {
        self.authority_scope.as_deref()
    }

    #[inline] pub fn child_dispatcher(&self) -> Option<&Arc<dyn ChildDispatcher>> { self.child_dispatcher.as_ref() }
    #[inline] pub fn wait_permit(&self) -> Option<&Arc<dyn ChildWaitPermit>> { self.wait_permit.as_ref() }
    #[inline] pub fn resume_checkpoint(&self) -> Option<&Arc<[u8]>> { self.resume_checkpoint.as_ref() }
    #[inline] pub fn pause_checkpoint_path(&self) -> Option<&Path> { self.pause_checkpoint_path.as_deref() }

    /// Allocate an exclusively-owned, non-predictable RAII working directory under the invoke's
    /// scratch/spool root (automatically removed on drop).
    #[cfg_attr(not(any(feature = "cuda", feature = "metal", test)), allow(dead_code))]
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

    /// Record a structured adjustment/warning to be attached to the run record.
    pub fn warn(&mut self, adjustment: Value) {
        self.warnings.push(adjustment);
    }

    /// Drain all warnings accumulated during this run.
    pub fn take_warnings(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.warnings)
    }

    /// Mutable reference to the underlying IPC writer.
    pub fn writer_mut(&mut self) -> &mut (dyn Write + Send) {
        self.writer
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

/// Typed outputs produced by [`crate::plugin_host::PluginHost::execute_prepared`] for unified host
/// spool serialization.
#[derive(Debug, Clone)]
pub enum AppOutputs {
    /// Run was cooperatively cancelled before completion.
    Cancelled { peak_vram_bytes: u64 },
    /// Run paused cleanly at a natural step boundary (`cr-497`).
    Paused {
        checkpoint_path: Option<PathBuf>,
        next_step: u32,
        total_steps: u32,
        peak_vram_bytes: u64,
    },
    /// Single image artifact.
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
    /// fields.
    ImageCollection {
        images: Vec<AppImageItem>,
        media_type: &'static str,
        extra_doc_fields: BTreeMap<String, Value>,
        peak_vram_bytes: u64,
    },
    /// One or more generated images with generation metadata.
    GeneratedImages {
        images: Vec<GeneratedImage>,
        format: ImageFormat,
        prompt: String,
        width: u32,
        height: u32,
        seed: u64,
        /// Each picture the model read, in its order (`result.references`).
        references: Vec<crate::media_io::BoundReference>,
        /// The model's own request fields as the run used them (`steps`, `guidance`), and what else it says of the run.
        extra_doc_fields: BTreeMap<String, Value>,
        peak_vram_bytes: u64,
    },
    /// Encoded video artifact (`<spool>/video-0`) with optional sidecar artifacts and metadata.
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
    /// Plain text result document (`{"text": ...}`) with optional extra top-level metadata fields.
    Text {
        text: String,
        extra_doc_fields: BTreeMap<String, Value>,
        peak_vram_bytes: u64,
    },
    /// Multi-turn / batch text result document (`{"texts": [...]}`) with optional extra top-level
    /// metadata fields (`cr-401`).
    TextBatch {
        texts: Vec<String>,
        extra_doc_fields: BTreeMap<String, Value>,
        peak_vram_bytes: u64,
    },
    /// Arbitrary structured JSON document returned by a pure `#[entrypoint]` operation (such as a
    /// CPU-only multi-child workflow orchestrator).
    Json {
        document: Value,
        peak_vram_bytes: u64,
    },
    /// Option B Ulysses follower rank (`rank > 0`) completed distributed denoising cleanly without
    /// emitting spool artifacts (`cl-1444`).
    FollowerCompleted { peak_vram_bytes: u64 },
}

impl AppOutputs {
    pub fn peak_vram_bytes(&self) -> u64 {
        match self {
            Self::Cancelled { peak_vram_bytes }
            | Self::Paused { peak_vram_bytes, .. }
            | Self::FollowerCompleted { peak_vram_bytes }
            | Self::SingleImage { peak_vram_bytes, .. }
            | Self::ImageCollection { peak_vram_bytes, .. }
            | Self::GeneratedImages { peak_vram_bytes, .. }
            | Self::Video { peak_vram_bytes, .. }
            | Self::Text { peak_vram_bytes, .. }
            | Self::TextBatch { peak_vram_bytes, .. }
            | Self::Json { peak_vram_bytes, .. } => *peak_vram_bytes,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled { .. })
    }

    pub fn is_paused(&self) -> bool {
        matches!(self, Self::Paused { .. })
    }
}

/// Error returned when resolving staged inputs for a prepared plugin call (`cr-378` RT-6).
#[derive(Debug)]
pub enum ResolvePreparedError {
    /// A staged input reference could not be resolved from `Invoke.inputs`.
    NotStaged(StagedInputError),
    /// The prepared request could not be validated or did not match the plugin.
    TypeMismatch(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_binding_select_dit_and_vae_matches_model_full_and_unbound_vae_fallback() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path().join("store")).unwrap();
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

        let empty_sources = BTreeMap::new();
        let empty_unbound = BTreeMap::new();
        let slots = vec![
            ("image.models.full", Arc::clone(&full_ck)),
            ("image.models.model", Arc::clone(&model_ck)),
        ];
        let binding = AppBinding {
            family: "bi-ref-net",
            variant_name: "test",
            primary_checkpoint: Arc::clone(&full_ck),
            primary_component: None,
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
            slot_components: BTreeMap::new(),
            slot_store_paths: BTreeMap::new(),
            unbound_slots: BTreeSet::new(),
            invoke_unbound: &empty_unbound,
            tokenizer: None,
            tokenizer_2: None,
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

        let binding_unbound_full = AppBinding {
            unbound_slots: BTreeSet::from(["image.models.full".to_owned()]),
            ..binding
        };
        let (dit_fb, vae_fb) = binding_unbound_full.select_dit_and_vae(false);
        assert_eq!(dit_fb.id().sha256, model_ck.id().sha256);
        assert_eq!(vae_fb.unwrap().id().sha256, model_ck.id().sha256);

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
                family: "bi-ref-net",
                variant_name: "test",
                primary_checkpoint: Arc::clone(&model_ck),
                primary_component: None,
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
                slot_components: BTreeMap::new(),
                slot_store_paths: BTreeMap::new(),
                unbound_slots: BTreeSet::from([unbound_key.to_owned()]),
                invoke_unbound: &empty_unbound,
                tokenizer: None,
                tokenizer_2: None,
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
        assert!(!binding_qualified_unbound.is_slot_unbound("upsampler"));
    }

    #[test]
    fn app_binding_select_dit_and_vae_recognizes_bundled_vae_decoder() {
        use tensorfs::format::{
            Body, ClassRef, Component, Config, Dtype, Header, Location, Metadata,
            Tensor as TfsTensor,
        };
        use tensorfs::store::Store;

        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path().join("store")).unwrap();
        let make_ckpt = |tag: &[u8], comps: &[&str]| -> Arc<Checkpoint> {
            let obj = store.put_bytes(tag).unwrap();
            let comp_list = comps
                .iter()
                .map(|&name| Component {
                    name: name.into(),
                    class: ClassRef::new("test", "1", name),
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
                })
                .collect();
            let header = Header::new(vec![obj], None, comp_list, Metadata::new()).unwrap();
            let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
        };

        let dit_bundled_dec =
            make_ckpt(b"dit-with-vae-decoder-only", &["transformer", "vae_decoder"]);
        let stale_fallback_vae = make_ckpt(b"stale-fallback-vae", &["vae_decoder"]);
        let companion_vae = make_ckpt(b"companion-bf16-vae", &["vae"]);
        let companion_vae_dec = make_ckpt(b"companion-bf16-vae-decoder", &["vae_decoder"]);

        let empty_sources = BTreeMap::new();
        let empty_unbound = BTreeMap::new();
        let make_binding = |vae_explicit: bool,
                            slots: Vec<(&'static str, Arc<Checkpoint>)>,
                            unbound: BTreeSet<String>| AppBinding {
            family: "minimax-h3-image",
            variant_name: "test",
            primary_checkpoint: Arc::clone(&dit_bundled_dec),
            primary_component: None,
            vae_checkpoint: Some(Arc::clone(&stale_fallback_vae)),
            vae_explicit,
            text_connector_checkpoint: None,
            audio_vae_checkpoint: None,
            vocoder_checkpoint: None,
            connectors_checkpoint: None,
            latent_upsampler_checkpoint: None,
            pdd8_checkpoint: None,
            regenerate_lora_checkpoint: None,
            flash_vsr_checkpoint: None,
            slots,
            slot_components: BTreeMap::new(),
            slot_store_paths: BTreeMap::new(),
            unbound_slots: unbound,
            invoke_unbound: &empty_unbound,
            tokenizer: None,
            tokenizer_2: None,
            store_root: None,
            invoke_sources: &empty_sources,
            invoke_store: None,
            object_fetcher: None,
        };

        // 1. Non-explicit branch: bundled `vae_decoder` on `active_dit` is selected over `self.vae_checkpoint`.
        let non_explicit = make_binding(
            false,
            vec![("image.models.model", Arc::clone(&dit_bundled_dec))],
            BTreeSet::new(),
        );
        let (dit, vae) = non_explicit.select_dit_and_vae(true);
        assert_eq!(dit.id().sha256, dit_bundled_dec.id().sha256);
        assert_eq!(
            vae.unwrap().id().sha256,
            dit_bundled_dec.id().sha256,
            "vae_explicit == false must pick active_dit's bundled vae_decoder"
        );

        // 2. Explicit branch with unbound VAE slot falls back to `active_dit`'s bundled `vae_decoder`.
        for (slot_key, unbound_key) in [
            ("image.models.vae", "image.models.vae"),
            ("image.models.vae", "vae"),
            ("image.models.vae_decoder", "image.models.vae_decoder"),
            ("image.models.vae_decoder", "vae_decoder"),
        ] {
            let binding_unbound = make_binding(
                true,
                vec![
                    ("image.models.model", Arc::clone(&dit_bundled_dec)),
                    (slot_key, Arc::clone(&companion_vae)),
                ],
                BTreeSet::from([unbound_key.to_owned()]),
            );
            let (dit, vae) = binding_unbound.select_dit_and_vae(true);
            assert_eq!(dit.id().sha256, dit_bundled_dec.id().sha256);
            assert_eq!(
                vae.unwrap().id().sha256,
                dit_bundled_dec.id().sha256,
                "unbound {unbound_key} must fall back to active_dit's bundled vae_decoder"
            );
        }

        // 3. Active bound companion `vae` or `vae_decoder` still overrides `active_dit`.
        for (slot_key, companion) in [
            ("image.models.vae", &companion_vae),
            ("image.models.vae_decoder", &companion_vae_dec),
        ] {
            let binding_bound = make_binding(
                true,
                vec![
                    ("image.models.model", Arc::clone(&dit_bundled_dec)),
                    (slot_key, Arc::clone(companion)),
                ],
                BTreeSet::new(),
            );
            let (dit, vae) = binding_bound.select_dit_and_vae(true);
            assert_eq!(dit.id().sha256, dit_bundled_dec.id().sha256);
            assert_eq!(
                vae.unwrap().id().sha256,
                companion.id().sha256,
                "active bound {slot_key} companion must override active_dit's bundled vae_decoder"
            );
        }
    }
}
