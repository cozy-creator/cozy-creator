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
use strassen::internal::tokenizer::Tokenizer;
use strassen::{Error, Result};
use tensorfs::store::{Checkpoint, ObjectFetcher};

use crate::llm_client::{LlmClientConfig, SharedLlmClientCache};
use crate::media_io::{ImageFormat, StagedInputError};
use crate::server::{GeneratedImage, OutputSchema};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::warm_cache::SharedFlux2VaeCache;

// ============================================================================
// Host Envelope & Engine System Fields
// ============================================================================

/// Host-injected attention-kernel pin fields (`ExecutorSession::apply_attention_kernel_pin`) and
/// Engine `SYSTEM_FIELDS` (`crates/engine/src/runs/inputs.rs`) that the host or Engine may forward
/// alongside any callable's request payload.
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

    /// Select active `(dit, vae)` checkpoints (`"model"` when `turbo == true`, `"full"` when
    /// `turbo == false`, plus unbound explicit-VAE fallback to `active_dit`'s bundled `"vae"`).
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

        let has_bundled_vae = |ck: &Checkpoint| {
            ck.header().component("vae").is_some() || ck.header().component("vae_decoder").is_some()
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
                .or_else(|| has_bundled_vae(&active_dit).then(|| Arc::clone(&active_dit)))
                .or_else(|| self.vae_checkpoint.clone())
        } else if has_bundled_vae(&active_dit) {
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
    pub step_verification_mode: strassen::plan::StepVerificationMode,
    pub planned_sdpa: Option<Arc<strassen::plan::PlannedSdpaBindings>>,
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
    #[cfg(any(feature = "cuda", feature = "metal"))]
    shared_flux2_vae: Option<&'a SharedFlux2VaeCache>,
    target_devices: &'a [i32],
    process_group: Option<Arc<strassen::engine::ProcessGroup>>,
    llm_cfg: Option<&'a LlmClientConfig>,
    llm_cache: Option<&'a SharedLlmClientCache>,
    precomputed_override: Option<&'a Path>,
    scratch_base: Option<&'a Path>,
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
            #[cfg(any(feature = "cuda", feature = "metal"))]
            shared_flux2_vae: None,
            target_devices: &[],
            process_group: None,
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
    pub(crate) fn with_shared_flux2_vae(mut self, cache: &'a SharedFlux2VaeCache) -> Self {
        self.shared_flux2_vae = Some(cache);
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
    pub fn policies(&self) -> &RunPolicies {
        &self.policies
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    #[inline]
    pub(crate) fn shared_flux2_vae(&self) -> Option<&'a SharedFlux2VaeCache> {
        self.shared_flux2_vae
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
        steps: usize,
        guidance_scale: f32,
        seed: u64,
        /// Each picture the model read, in its order (`result.references`).
        references: Vec<crate::media_io::BoundReference>,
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
    /// Option B Ulysses follower rank (`rank > 0`) completed distributed denoising cleanly without
    /// emitting spool artifacts (`cl-1444`).
    FollowerCompleted { peak_vram_bytes: u64 },
}

impl AppOutputs {
    pub fn peak_vram_bytes(&self) -> u64 {
        match self {
            Self::Cancelled { peak_vram_bytes }
            | Self::FollowerCompleted { peak_vram_bytes }
            | Self::SingleImage { peak_vram_bytes, .. }
            | Self::ImageCollection { peak_vram_bytes, .. }
            | Self::GeneratedImages { peak_vram_bytes, .. }
            | Self::Video { peak_vram_bytes, .. }
            | Self::Text { peak_vram_bytes, .. }
            | Self::TextBatch { peak_vram_bytes, .. } => *peak_vram_bytes,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled { .. })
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

        // `tfs-321`: bundled `vae_decoder` (e.g. `minimax-h3-image@0.1.1`) must be recognized
        // identically to `vae` so binding only `vae_encoder` never falls through to `vae_checkpoint`.
        let make_decoder_ckpt = |tag: &[u8], comp_name: &str| -> Arc<Checkpoint> {
            let obj = store.put_bytes(tag).unwrap();
            let comp = Component {
                name: comp_name.into(),
                class: ClassRef::named("Stub"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "dummy".into(),
                    dtype: Dtype::U8,
                    shape: vec![tag.len() as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: tag.len() as u64,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            };
            let header = Header::new(vec![obj], None, vec![comp], Metadata::new()).unwrap();
            let href = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            Arc::new(store.checkpoint_by_digest(&href.sha256).unwrap())
        };
        let dit_with_vae_decoder = make_decoder_ckpt(b"h3-img-dit-and-vae-decoder", "vae_decoder");
        let vae_encoder_only = make_decoder_ckpt(b"h3-img-vae-encoder-only", "vae_encoder");
        let binding_h3_img_enc_only = AppBinding {
            primary_checkpoint: Arc::clone(&dit_with_vae_decoder),
            vae_checkpoint: Some(Arc::clone(&vae_encoder_only)),
            vae_explicit: true,
            slots: vec![
                ("generate.models.model", Arc::clone(&dit_with_vae_decoder)),
                ("generate.models.vae_encoder", Arc::clone(&vae_encoder_only)),
            ],
            unbound_slots: BTreeSet::new(),
            ..binding_qualified_unbound
        };
        let (_, vae_from_dit) = binding_h3_img_enc_only.select_dit_and_vae(true);
        assert_eq!(
            vae_from_dit.unwrap().id().sha256,
            dit_with_vae_decoder.id().sha256,
            "bundled vae_decoder must be preferred over fallback vae_encoder slot"
        );
    }
}
