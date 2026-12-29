use std::any::Any;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::Ordering;
#[cfg(any(test, feature = "test-hooks"))]
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use serde::Serialize;

use crate::Memory;
use crate::author::child::{
    CancelToken, ChildDispatcher, ChildWaitPermit, SharedChildWaitPermit,
};
use crate::author::host_tensor::HostTensor;
use crate::author::llm::{
    CachedPrefixEntry, Drafted, FastGraphInput, LlmPrefixQuery, LlmRuntimeStats, LlmStatEvent,
    ModelState, TextDelta,
};
use crate::author::media::{Artifact, ArtifactStore, SidecarArtifactSpec};
use crate::author::net::{
    AuthorError, AuthorResult, MemoryWeightResolver, WeightResolver, WeightSlot,
};
use crate::author::noise::{NoiseSpec, generate_noise_bytes};
use crate::author::ops::DenseAttention;
use crate::author::pipeline::ComputeHost;
use crate::author::registry::DispatchToken;
use crate::author::session::{AuthorSession, ReusableCachedOutputs, ReusableResultKey};
use crate::author::text::{EncodedHostOutput, TextEncode, TextEncoderRole};
use crate::exec::GraphFingerprint;
use crate::exec::TapSink;
use crate::exec::executor::ExecError;
use crate::exec::expert_slots::{ExpertFitted, Reads, SlotLayers};
use crate::exec::graph::{DType, OpGraph, TensorDesc, ValId};
use crate::exec::kv_cache::{
    KvCacheConfig, KvCacheStats, KvExecContext, KvLayerInfo, KvTier, TieredKvStore,
};
use crate::exec::tensor_store::{
    BoundOutputValue, DeviceTensorId, ExecInput, ExecOutputBinding, SliceUndoRegion, StateSlotId,
};
use crate::exec::ulysses::UlyssesRankConfig;
use crate::tokenizer::Tokenizer;
use crate::yield_gate::StepYieldGate;

use super::{
    AttentionPolicyRequest, HandleRecord, LaneState, LlmLogitFilter, MemoryPhase, MemorySnapshot,
    NEXT_REQUEST_NONCE, RequestHost, RequestTransferTotals, UlyssesTransport,
};

// ============================================================================
// SessionRequestHost
// ============================================================================

type StageFn<'a> = Box<dyn FnMut(&str) + 'a>;
type ProgressFn<'a> = Box<dyn FnMut(usize, usize, &str) + 'a>;
type PreviewSinkFn<'a> = Box<dyn FnMut(&dyn Artifact, &ArtifactStore) -> AuthorResult<()> + 'a>;
type TextDeltaFn<'a> = Box<dyn FnMut(&TextDelta) + 'a>;
type RelieveVramFn<'a> = Box<dyn FnMut(u64, bool) + 'a>;
type ReleaseEphemeraFn<'a> = Box<dyn FnMut() + 'a>;
#[cfg(any(test, feature = "test-hooks"))]
type MemoryPhaseObserverFn<'a> = Box<dyn FnMut(MemoryPhase) + 'a>;


enum TextRoleSlot<'a> {
    Shared(Arc<dyn TextEncoderRole>),
    Scoped(Box<dyn TextEncoderRole + 'a>),
}

impl TextRoleSlot<'_> {
    fn as_role(&self) -> &dyn TextEncoderRole {
        match self {
            Self::Shared(arc) => arc.as_ref(),
            Self::Scoped(boxed) => boxed.as_ref(),
        }
    }
}

struct StateBinding {
    slot_id: StateSlotId,
    handle_id: u64,
    desc: TensorDesc,
}

/// Host-side execution seam backed directly by one worker-owned [`AuthorSession`],
/// [`crate::exec::DeviceTensorStore`] (`#5389`), [`ArtifactStore`] (`API-REVISION.md` A11),
/// role-bound [`TextEncoderRole`]s (`A10`), and [`ChildDispatcher`] (`#5390`).
pub struct SessionRequestHost<'a> {
    session: &'a mut AuthorSession,
    encoder_parent: Option<&'a mut AuthorSession>,
    resolver: Option<&'a dyn WeightResolver>,
    empty_resolver: MemoryWeightResolver,
    default_slot: String,
    lane: LaneState,
    child_dispatcher: Option<Arc<dyn ChildDispatcher>>,
    wait_permit: Option<Arc<dyn ChildWaitPermit>>,
    yield_gate: Option<Arc<StepYieldGate>>,
    /// Weights copied to the card in all, as of the last step of a sampler.
    weights_copied: u64,
    resume_checkpoint: Option<Arc<[u8]>>,
    text_roles: BTreeMap<String, TextRoleSlot<'a>>,
    slot_configs: BTreeMap<String, serde_json::Value>,
    tokenizers: BTreeMap<String, Tokenizer>,
    declared_roles: BTreeSet<String>,
    role_adapters: BTreeMap<String, Vec<String>>,
    next_id: u64,
    /// Tells its handles from other requests'.
    nonce: u64,
    handles: HashMap<u64, DeviceTensorId>,
    states: HashMap<u64, StateBinding>,
    kv_caches: HashMap<u64, TieredKvStore>,
    drop_queue: Arc<Mutex<Vec<u64>>>,
    state_drop_queue: Arc<Mutex<Vec<u64>>>,
    kv_drop_queue: Arc<Mutex<Vec<u64>>>,
    reusable_commit_queue: Arc<Mutex<Vec<(ReusableResultKey, Vec<u64>)>>>,
    run_io_history: Vec<(u64, u64)>,
    last_graph_output_backings: Vec<(u64, DeviceTensorId)>,
    transfer_totals: RequestTransferTotals,
    #[cfg(any(test, feature = "test-hooks"))]
    capture_prefill_logits: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    last_prefill_logits: Option<Vec<f32>>,
    #[cfg(any(test, feature = "test-hooks"))]
    capture_draft_proposals: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    draft_proposals_log: Vec<(usize, Vec<u32>, Option<Vec<f32>>)>,
    #[cfg(any(test, feature = "test-hooks"))]
    simulate_kv_host_spilled: bool,
    #[cfg(test)]
    saved_in_ram: bool,
    #[cfg(test)]
    card_bytes: Option<u64>,
    #[cfg(test)]
    free_gpu_override: Option<u64>,
    /// If set, all tensors count as on a GPU, but for the second run's: they went to host memory before it. How many inputs
    /// each run reads where they lie, and how many outputs leave the working memory early.
    #[cfg(test)]
    pub(super) as_on_card: Option<Vec<(usize, usize)>>,
    #[cfg(any(test, feature = "test-hooks"))]
    speculative_repair_fault: Arc<Mutex<Option<&'static str>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    fail_commit_slot: Arc<Mutex<Option<usize>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    fail_in_place_write: Arc<Mutex<Option<(usize, bool)>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    in_place_write_calls: usize,
    #[cfg(any(test, feature = "test-hooks"))]
    fail_restore_undo: Arc<Mutex<Option<usize>>>,
    #[cfg(any(test, feature = "test-hooks"))]
    restore_undo_calls: Arc<AtomicUsize>,
    #[cfg(test)]
    pub(super) sync_compute_calls: Arc<AtomicUsize>,
    #[cfg(any(test, feature = "test-hooks"))]
    cancel_reusable_snapshot_after_readback: Option<usize>,
    stage_cb: Option<StageFn<'a>>,
    progress_cb: Option<ProgressFn<'a>>,
    step_cb: Option<ProgressFn<'a>>,
    count_cb: Option<ProgressFn<'a>>,
    preview_sink: Option<PreviewSinkFn<'a>>,
    text_delta_cb: Option<TextDeltaFn<'a>>,
    logit_filter: Option<Box<dyn LlmLogitFilter + 'a>>,
    tap_sink: Option<TapSink>,
    dense_attention: DenseAttention,
    inference_profile: crate::adapter::InferenceProfile,
    attention_backend: Option<crate::adapter::AttentionBackend>,
    host_resources: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    relieve_vram_cb: Option<RelieveVramFn<'a>>,
    release_ephemera_cb: Option<ReleaseEphemeraFn<'a>>,
    ulysses_transport: Option<Box<dyn UlyssesTransport + 'a>>,
    #[cfg(any(test, feature = "test-hooks"))]
    memory_phase_observer: Option<MemoryPhaseObserverFn<'a>>,
    _pg_invoke_guard: Option<crate::engine::ProcessGroupInvokeGuard>,
}

impl<'a> SessionRequestHost<'a> {
    pub fn new(session: &'a mut AuthorSession) -> Self {
        let cancel_token = session.request_spec().cancel_token();
        let pg_invoke_guard = session
            .backend()
            .process_group()
            .map(|pg| pg.enter_invoke());
        let weights_copied = session.backend().stats().weights_copied();
        Self {
            session,
            encoder_parent: None,
            resolver: None,
            empty_resolver: MemoryWeightResolver::new(),
            default_slot: WeightSlot::DEFAULT.to_owned(),
            lane: LaneState::new(cancel_token),
            child_dispatcher: None,
            wait_permit: None,
            yield_gate: None,
            weights_copied,
            resume_checkpoint: None,
            text_roles: BTreeMap::new(),
            slot_configs: BTreeMap::new(),
            tokenizers: BTreeMap::new(),
            declared_roles: BTreeSet::new(),
            role_adapters: BTreeMap::new(),
            next_id: 1,
            nonce: NEXT_REQUEST_NONCE.fetch_add(1, Ordering::Relaxed),
            handles: HashMap::new(),
            states: HashMap::new(),
            kv_caches: HashMap::new(),
            drop_queue: Arc::new(Mutex::new(Vec::new())),
            state_drop_queue: Arc::new(Mutex::new(Vec::new())),
            kv_drop_queue: Arc::new(Mutex::new(Vec::new())),
            reusable_commit_queue: Arc::new(Mutex::new(Vec::new())),
            run_io_history: Vec::new(),
            last_graph_output_backings: Vec::new(),
            transfer_totals: RequestTransferTotals::default(),
            #[cfg(any(test, feature = "test-hooks"))]
            capture_prefill_logits: false,
            #[cfg(any(test, feature = "test-hooks"))]
            last_prefill_logits: None,
            #[cfg(any(test, feature = "test-hooks"))]
            capture_draft_proposals: false,
            #[cfg(any(test, feature = "test-hooks"))]
            draft_proposals_log: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            simulate_kv_host_spilled: false,
            #[cfg(test)]
            saved_in_ram: false,
            #[cfg(test)]
            card_bytes: None,
            #[cfg(test)]
            free_gpu_override: None,
            #[cfg(test)]
            as_on_card: None,
            #[cfg(any(test, feature = "test-hooks"))]
            speculative_repair_fault: Arc::new(Mutex::new(None)),
            #[cfg(any(test, feature = "test-hooks"))]
            fail_commit_slot: Arc::new(Mutex::new(None)),
            #[cfg(any(test, feature = "test-hooks"))]
            fail_in_place_write: Arc::new(Mutex::new(None)),
            #[cfg(any(test, feature = "test-hooks"))]
            in_place_write_calls: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            fail_restore_undo: Arc::new(Mutex::new(None)),
            #[cfg(any(test, feature = "test-hooks"))]
            restore_undo_calls: Arc::new(AtomicUsize::new(0)),
            #[cfg(test)]
            sync_compute_calls: Arc::new(AtomicUsize::new(0)),
            #[cfg(any(test, feature = "test-hooks"))]
            cancel_reusable_snapshot_after_readback: None,
            stage_cb: None,
            progress_cb: None,
            step_cb: None,
            count_cb: None,
            preview_sink: None,
            text_delta_cb: None,
            logit_filter: None,
            tap_sink: None,
            dense_attention: DenseAttention::default(),
            inference_profile: crate::adapter::InferenceProfile::Quality,
            attention_backend: None,
            host_resources: BTreeMap::new(),
            relieve_vram_cb: None,
            release_ephemera_cb: None,
            ulysses_transport: None,
            #[cfg(any(test, feature = "test-hooks"))]
            memory_phase_observer: None,
            _pg_invoke_guard: pg_invoke_guard,
        }
    }

    pub fn with_resolver(mut self, resolver: &'a dyn WeightResolver) -> Self {
        self.resolver = Some(resolver);
        self
    }

    pub fn with_default_slot(mut self, slot: impl Into<String>) -> Self {
        self.default_slot = slot.into();
        self
    }

    pub fn with_artifact_store(mut self, store: Arc<Mutex<ArtifactStore>>) -> Self {
        self.lane.artifacts = store;
        self
    }

    pub fn with_text_role<E: TextEncoderRole + 'static>(
        mut self,
        role: impl Into<String>,
        encoder: E,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.text_roles
            .insert(role, TextRoleSlot::Shared(Arc::new(encoder)));
        self
    }

    pub fn with_text_role_arc(
        mut self,
        role: impl Into<String>,
        encoder: Arc<dyn TextEncoderRole>,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.text_roles.insert(role, TextRoleSlot::Shared(encoder));
        self
    }

    pub fn with_text_role_scoped<E: TextEncoderRole + 'a>(
        mut self,
        role: impl Into<String>,
        encoder: E,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.text_roles
            .insert(role, TextRoleSlot::Scoped(Box::new(encoder)));
        self
    }

    pub fn with_slot_config<T: Serialize>(
        mut self,
        role: impl Into<String>,
        cfg: &T,
    ) -> AuthorResult<Self> {
        let val = serde_json::to_value(cfg).map_err(|e| AuthorError::InvalidOp {
            op: "SessionRequestHost::with_slot_config".into(),
            detail: e.to_string(),
        })?;
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.slot_configs.insert(role, val);
        Ok(self)
    }

    pub fn with_slot_config_json(
        mut self,
        role: impl Into<String>,
        cfg: serde_json::Value,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.slot_configs.insert(role, cfg);
        self
    }

    pub fn with_tokenizer(mut self, role: impl Into<String>, tokenizer: Tokenizer) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.tokenizers.insert(role, tokenizer);
        self
    }

    /// Opt into capturing the F32 prefill next-token logits produced by `Request::generate` for
    /// offline parity/qualification dumps (disabled by default; `test-hooks` feature only).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn with_capture_prefill_logits(mut self, capture: bool) -> Self {
        self.capture_prefill_logits = capture;
        self
    }

    /// Inspect the most recently captured prefill next-token logits (`[vocab_size]` F32).
    #[cfg(any(test, feature = "test-hooks"))]
    #[inline]
    pub fn last_prefill_logits(&self) -> Option<&[f32]> {
        self.last_prefill_logits.as_deref()
    }

    /// Clear any previously captured prefill next-token logits.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn clear_last_prefill_logits(&mut self) {
        self.last_prefill_logits = None;
    }

    pub fn with_declared_role(mut self, role: impl Into<String>) -> Self {
        self.declared_roles.insert(role.into());
        self
    }

    pub fn with_role_adapters(
        mut self,
        role: impl Into<String>,
        adapter_names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        let role = role.into();
        self.declared_roles.insert(role.clone());
        self.role_adapters
            .insert(role, adapter_names.into_iter().map(Into::into).collect());
        self
    }

    pub fn with_child_dispatcher(mut self, dispatcher: Arc<dyn ChildDispatcher>) -> Self {
        self.child_dispatcher = Some(dispatcher);
        self
    }

    pub fn with_wait_permit(mut self, permit: Arc<dyn ChildWaitPermit>) -> Self {
        // Wrap in `SharedChildWaitPermit` so concurrent `join(c1, c2)` shares ONE underlying
        // release/reacquire cycle instead of failing with "already suspended" (`review-5400-delta` A2).
        self.wait_permit = Some(Arc::new(SharedChildWaitPermit::new(permit)));
        self
    }

    /// Install the validated dense attention selection for this request.
    pub fn with_dense_attention(mut self, selection: DenseAttention) -> Self {
        self.dense_attention = selection;
        self
    }

    /// Take structured output metadata recorded by the entrypoint via [`Request::set_output_meta`].
    pub fn take_output_meta(&mut self) -> BTreeMap<String, serde_json::Value> {
        std::mem::take(&mut self.lane.output_meta)
    }

    pub fn take_video_meta(&mut self) -> BTreeMap<String, serde_json::Value> {
        std::mem::take(&mut self.lane.video_meta)
    }

    pub fn take_model_override(&mut self) -> Option<String> {
        self.lane.model_override.take()
    }

    pub fn take_warnings(&mut self) -> Vec<serde_json::Value> {
        std::mem::take(&mut self.lane.warnings)
    }

    pub fn take_sidecars(&mut self) -> Vec<SidecarArtifactSpec> {
        std::mem::take(&mut self.lane.sidecars)
    }

    pub fn with_inference_profile(mut self, profile: crate::adapter::InferenceProfile) -> Self {
        self.inference_profile = profile;
        self
    }

    pub fn with_attention_backend(
        mut self,
        backend: Option<crate::adapter::AttentionBackend>,
    ) -> Self {
        self.attention_backend = backend;
        self
    }

    pub fn with_host_resource_any(
        mut self,
        key: impl Into<String>,
        res: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        self.host_resources.insert(key.into(), res);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_speculative_vram_headroom_bytes(mut self, bytes: Option<u64>) -> Self {
        self.free_gpu_override = bytes;
        self
    }

    /// What a [`KvCache`](crate::exec::kv_cache) may still take of the card.
    fn speculative_vram_headroom_bytes(&self) -> Option<u64> {
        #[cfg(test)]
        if self.free_gpu_override.is_some() {
            return self.free_gpu_override;
        }
        self.session.free_gpu_bytes()
    }
    pub fn with_relieve_vram_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(u64, bool) + 'a,
    {
        self.relieve_vram_cb = Some(Box::new(f));
        self
    }

    pub fn with_release_ephemera_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut() + 'a,
    {
        self.release_ephemera_cb = Some(Box::new(f));
        self
    }

    /// Attach a custom [`UlyssesTransport`] for distributed rank and host-byte collectives
    /// (overrides the underlying `AuthorSession`'s `ProcessGroup` when set).
    pub fn with_ulysses_transport<T: UlyssesTransport + 'a>(mut self, transport: T) -> Self {
        self.ulysses_transport = Some(Box::new(transport));
        self
    }

    /// Observe every [`MemoryPhase`] passed to `Request::memory_phase` before execution
    /// (`test-hooks` feature only).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn with_memory_phase_observer<F>(mut self, f: F) -> Self
    where
        F: FnMut(MemoryPhase) + 'a,
    {
        self.memory_phase_observer = Some(Box::new(f));
        self
    }

    /// Enable opt-in activation tapping for both in-graph [`Ops::tap`] and between-graph
    /// [`Request::tap`] (`review-5400-delta` §4 #10). When unset, neither performs host readback.
    pub fn with_tap_sink(mut self, sink: TapSink) -> Self {
        self.session.backend_mut().set_tap_sink(Some(Arc::clone(&sink)));
        self.tap_sink = Some(sink);
        self
    }

    /// Mint a host-only [`DispatchToken`] for sealed `OperationRegistry::dispatch` invocation.
    #[doc(hidden)]
    #[inline]
    pub fn dispatch_token(&self) -> DispatchToken {
        self.session.dispatch_token()
    }

    pub fn with_stage_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(&str) + 'a,
    {
        self.stage_cb = Some(Box::new(f));
        self
    }

    pub fn with_progress_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(usize, usize, &str) + 'a,
    {
        self.progress_cb = Some(Box::new(f));
        self
    }

    /// Hears a pausable loop's steps in place of the progress callback.
    pub fn with_step_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(usize, usize, &str) + 'a,
    {
        self.step_cb = Some(Box::new(f));
        self
    }

    pub fn with_count_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(usize, usize, &str) + 'a,
    {
        self.count_cb = Some(Box::new(f));
        self
    }

    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        if let Some(ctrl) = gate.vram_cap_controller() {
            self.session.set_vram_cap_controller(Some(ctrl));
        }
        self.yield_gate = Some(gate);
        self
    }

    pub fn with_resume_checkpoint(mut self, bytes: impl Into<Arc<[u8]>>) -> Self {
        self.resume_checkpoint = Some(bytes.into());
        self
    }

    /// Enable previews on this host by attaching an explicit preview consumer callback.
    /// Without a preview sink, `req.preview_available()` returns `false` and `req.preview(&a)`
    /// refuses with [`AuthorError::Unsupported`].
    pub fn with_preview_sink<F>(mut self, f: F) -> Self
    where
        F: FnMut(&dyn Artifact, &ArtifactStore) -> AuthorResult<()> + 'a,
    {
        self.preview_sink = Some(Box::new(f));
        self
    }

    /// Attach an explicit project / authority scope isolating cross-request reusable LLM KV prefixes.
    pub fn with_authority_scope(mut self, scope: Option<String>) -> Self {
        self.lane.authority_scope = LaneState::normalize_authority_scope(scope);
        self
    }

    /// Attach a live streaming callback fired on every committed [`TextDelta`] during
    /// `Request::generate` (`Stream::Parts`).
    pub fn with_text_delta_cb<F>(mut self, f: F) -> Self
    where
        F: FnMut(&TextDelta) + 'a,
    {
        self.text_delta_cb = Some(Box::new(f));
        self
    }

    /// Attach a per-step constrained-decoding [`LlmLogitFilter`] (e.g. `llguidance` JSON Schema).
    pub fn with_logit_filter<F: LlmLogitFilter + 'a>(mut self, filter: F) -> Self {
        self.logit_filter = Some(Box::new(filter));
        self
    }

    /// Enable recording of speculative draft proposal rounds & first-proposal logits for direct
    /// shifted-target oracle conformance verification (`cr-445` / P4.4).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn with_capture_draft_proposals(mut self) -> Self {
        self.capture_draft_proposals = true;
        self
    }

    /// Inspect recorded `(round_index, proposals, first_proposal_logits)` entries.
    #[cfg(any(test, feature = "test-hooks"))]
    #[inline]
    pub fn draft_proposals_log(&self) -> &[(usize, Vec<u32>, Option<Vec<f32>>)] {
        &self.draft_proposals_log
    }

    /// Clear recorded draft proposals log.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn clear_draft_proposals_log(&mut self) {
        self.draft_proposals_log.clear();
    }

    /// Inject a one-shot speculative failure at `stage` (`"recurrent_rollback"`, `"draft_repair"`,
    /// ...; any of them out of memory with `_oom` after it) to prove atomic rollback before publication/callbacks (`cr-445` / P4.3).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn with_speculative_repair_fault(self, stage: &'static str) -> Self {
        if let Ok(mut guard) = self.speculative_repair_fault.lock() {
            *guard = Some(stage);
        }
        self
    }

    /// Shared handle for arming a one-shot speculative repair fault while `Request` borrows host.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn speculative_repair_fault_injector(&self) -> Arc<Mutex<Option<&'static str>>> {
        Arc::clone(&self.speculative_repair_fault)
    }

    /// Simulate host-spilled KV/recurrent handles on CPU hosts for deterministic
    /// `DraftPolicy::Auto` gating tests.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn with_simulated_kv_host_spill(mut self, spilled: bool) -> Self {
        self.simulate_kv_host_spilled = spilled;
        self
    }

    /// What saved chats keep, and a running one still shares, has left the card.
    #[cfg(test)]
    pub(crate) fn with_saved_in_ram(mut self, left: bool) -> Self {
        self.saved_in_ram = left;
        self
    }

    /// A card of `bytes`, on a host without one.
    #[cfg(test)]
    pub(crate) fn with_card_bytes(mut self, bytes: u64) -> Self {
        self.card_bytes = Some(bytes);
        self
    }

    /// Access the host-owned [`ArtifactStore`].
    #[inline]
    pub fn artifact_store(&self) -> &Arc<Mutex<ArtifactStore>> {
        &self.lane.artifacts
    }

    /// Inject a one-shot commit failure on member `slot_index` of the next coupled
    /// `commit_state_group` call to prove atomic rollback of earlier slots (`cr-444` Spec #3).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_next_commit_on_slot(&mut self, slot_index: usize) {
        if let Ok(mut slot) = self.fail_commit_slot.lock() {
            *slot = Some(slot_index);
        }
    }

    /// Return a shared handle that arms a one-shot commit failure on member `slot_index` even
    /// while a branded `Request<'r>` borrows this host (for rollback & undo-region tests).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_commit_injector(&self) -> Arc<Mutex<Option<usize>>> {
        Arc::clone(&self.fail_commit_slot)
    }

    /// Return a shared handle that arms a one-shot fault on the `call_idx`-th
    /// `in_place_write_slice` call (`return_err == false` simulates a host decline `Ok(None)`;
    /// `return_err == true` returns `Err(AuthorError::InvalidOp)`).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_in_place_write_injector(&self) -> Arc<Mutex<Option<(usize, bool)>>> {
        Arc::clone(&self.fail_in_place_write)
    }

    /// Return a shared handle that injects an error on the `undo_idx`-th `restore_undo_region`
    /// call (0-based across the host's lifetime) alongside the counter of attempted restores.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn fail_restore_undo_injector(&self) -> (Arc<Mutex<Option<usize>>>, Arc<AtomicUsize>) {
        (
            Arc::clone(&self.fail_restore_undo),
            Arc::clone(&self.restore_undo_calls),
        )
    }

    /// Deterministically cancel this host's `CancelToken` immediately after reading back unique
    /// output `readback_index` during `snapshot_reusable` (host test hook for cancellation proofs).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn with_cancel_reusable_snapshot_after_readback(mut self, readback_index: usize) -> Self {
        self.cancel_reusable_snapshot_after_readback = Some(readback_index);
        self
    }

    /// Inspect the number of pending staged `.reusable()` commits queued on this host
    /// (`test-hooks` feature only).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn reusable_commit_queue_len(&self) -> usize {
        self.reusable_commit_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Inspect `(backing_id, DeviceTensorId)` pairs produced by the most recent graph execution
    /// (host/conformance telemetry only — keeps internal IDs off public `Tensor<'r>`).
    #[inline]
    pub fn last_graph_output_backings(&self) -> &[(u64, DeviceTensorId)] {
        &self.last_graph_output_backings
    }

    /// Borrow the underlying [`AuthorSession`] (host/conformance telemetry use only).
    #[inline]
    pub fn session(&self) -> &AuthorSession {
        self.session
    }

    /// Mutably borrow the underlying [`AuthorSession`] (host/conformance control use only).
    #[inline]
    pub fn session_mut(&mut self) -> &mut AuthorSession {
        self.session
    }

    /// Inspect `(host_to_device_input_bytes_last_run, device_to_host_output_bytes_last_run)`
    /// recorded after each graph execution on this host (host/conformance telemetry only).
    #[inline]
    pub fn run_io_history(&self) -> &[(u64, u64)] {
        &self.run_io_history
    }

    /// Clear recorded per-run host I/O telemetry (host/conformance telemetry only).
    #[inline]
    pub fn clear_run_io_history(&mut self) {
        self.run_io_history.clear();
    }

    /// Request-wide host transfer totals across imports, readbacks, scalar/noise uploads, and
    /// graph executions (`cr-444` Spec #4).
    #[inline]
    pub fn transfer_totals(&self) -> RequestTransferTotals {
        self.transfer_totals
    }

    /// Reset request-wide transfer counters (conformance/measurement helper).
    #[inline]
    pub fn clear_transfer_totals(&mut self) {
        self.transfer_totals = RequestTransferTotals::default();
    }

    /// Native LLM execution counters (recordings, reuses, in-place KV writes, COW detaches,
    /// bucket grows, and `.reusable()` prefix cache hits/misses — host telemetry only).
    #[inline]
    pub fn llm_stats(&self) -> LlmRuntimeStats {
        self.lane.llm_stats
    }

    /// Reset native LLM execution counters (conformance/measurement helper).
    #[inline]
    pub fn clear_llm_stats(&mut self) {
        self.lane.llm_stats = LlmRuntimeStats::default();
    }

    /// Unique non-marker kernel IDs executed on the underlying [`AuthorSession`].
    #[inline]
    pub fn executed_kernels(&self) -> &BTreeSet<String> {
        self.session.executed_kernels()
    }

    /// Clear recorded executed kernel IDs on the underlying [`AuthorSession`].
    pub fn clear_executed_kernels(&mut self) {
        self.session.clear_executed_kernels();
    }

    /// Peak planned VRAM observed across executed plans on the underlying [`AuthorSession`].
    #[inline]
    pub fn peak_plan_vram_bytes(&self) -> u64 {
        self.session.peak_plan_vram_bytes()
    }

    /// Clear peak planned VRAM telemetry on the underlying [`AuthorSession`].
    pub fn clear_peak_plan_vram_bytes(&mut self) {
        self.session.clear_peak_plan_vram_bytes();
    }

    /// Explicitly drain queued dropped [`Tensor<'r>`] and [`State<'r, S>`] handles right now.
    pub fn reclaim_dropped(&mut self) {
        <Self as RequestHost>::reclaim_dropped_handles(self);
    }

    /// Evict cached reusable LLM prefixes (and matching queued commits) scoped to `project`.
    pub fn forget_llm_prefix_scope(&mut self, project: &str) -> usize {
        <Self as RequestHost>::forget_llm_prefix_scope(self, project)
    }

    /// Borrow only while a separately mounted encoder runs on this worker.
    #[doc(hidden)]
    pub fn with_encoder_parent(
        mut self,
        parent: Option<&'a mut crate::author::session::EncoderParent<'_>>,
    ) -> Self {
        self.encoder_parent = parent.map(|p| &mut *p.0);
        self
    }

    /// Preflight every handle before the first optional transfer. Handle equality includes
    /// store, generation, descriptor and visible length, unlike a bare device address.
    fn snapshot_reusable(&mut self, key: ReusableResultKey, hids: &[u64]) -> Option<()> {
        if self.lane.cancel_token.is_cancelled() {
            return None;
        }
        let mut seen = HashMap::new();
        let mut unique = Vec::new();
        let mut output_alias_indices = Vec::with_capacity(hids.len());
        let mut bytes = 0usize;
        for hid in hids {
            let dev = self.handles.get(hid)?;
            let index = match seen.entry(dev) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    self.session
                        .tensor_store()
                        .validate_handle(dev, None, None, "reusable snapshot")
                        .ok()?;
                    bytes = bytes.checked_add(usize::try_from(dev.byte_len()).ok()?)?;
                    let index = unique.len();
                    unique.push(dev);
                    entry.insert(index);
                    index
                }
            };
            output_alias_indices.push(index);
        }
        let totals = &mut self.transfer_totals;
        totals.memo_attempted_bytes = totals.memo_attempted_bytes.saturating_add(bytes as u64);
        totals.memo_duplicate_handles = totals
            .memo_duplicate_handles
            .saturating_add((hids.len() - unique.len()) as u64);
        let Some(reservation) = self.session.reserve_reusable_result(bytes) else {
            totals.memo_skipped_bytes = totals.memo_skipped_bytes.saturating_add(bytes as u64);
            return None;
        };
        totals.memo_admitted_bytes = totals.memo_admitted_bytes.saturating_add(bytes as u64);
        let charge = Arc::new(reservation);
        let mut unique_outputs = Vec::with_capacity(unique.len());
        for (_idx, dev) in unique.into_iter().enumerate() {
            if self.lane.cancel_token.is_cancelled() {
                return None;
            }
            let payload = self.session.readback_tensor(dev).ok()?;
            if self.session.tensor_store().is_cuda_device(dev) {
                totals.memo_d2h_bytes = totals.memo_d2h_bytes.saturating_add(dev.byte_len());
                totals.host_sync_count = totals.host_sync_count.saturating_add(1);
            }
            if payload.len() as u64 != dev.byte_len() {
                return None;
            }
            unique_outputs.push((dev.desc().clone(), Arc::new(payload)));
            #[cfg(any(test, feature = "test-hooks"))]
            if self.cancel_reusable_snapshot_after_readback == Some(_idx) {
                self.lane.cancel_token.cancel();
            }
        }
        if !self.lane.cancel_token.is_cancelled() {
            self.session.insert_reusable_result(
                key,
                ReusableCachedOutputs {
                    charge,
                    unique_outputs,
                    output_alias_indices,
                },
            );
        }
        Some(())
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    /// What `run` does with a cache. As long as the card has no room for it, others leave if they `make_way`: idle scratch,
    /// then weights, those needed last first.
    fn with_kv_cache<T>(
        &mut self,
        cache_id: u64,
        op: &str,
        make_way: impl Fn(&KvCacheConfig) -> bool,
        mut run: impl FnMut(&mut TieredKvStore, &mut KvExecContext<'_>) -> Result<T, ExecError>,
    ) -> AuthorResult<T> {
        loop {
            let headroom = self.speculative_vram_headroom_bytes();
            let cache = self.kv_caches.get_mut(&cache_id).ok_or_else(|| AuthorError::InvalidOp {
                op: op.into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
            let make_way = make_way(cache.config());
            let (store, engine) = self.session.backend_mut().tensor_store_and_engine_mut();
            let done = run(cache, &mut KvExecContext::from_engine(store, engine, headroom));
            let lacking = match &done {
                Err(ExecError::OutOfMemory { requested_bytes, short, .. }) if make_way && short.memory == Memory::Gpu => {
                    *requested_bytes as usize
                }
                _ => return done.map_err(AuthorError::Exec),
            };
            let backend = self.session.backend_mut();
            let (weights, scratch) = (backend.resident_pinned_bytes(), backend.idle_scratch_bytes());
            backend.reclaim_idle_storage(lacking);
            let left = weights - backend.resident_pinned_bytes();
            if left > 0 {
                tracing::info!("{left} B of weights left the card, as {lacking} B for {op} had no room");
            } else if backend.idle_scratch_bytes() == scratch {
                return done.map_err(AuthorError::Exec);
            }
        }
    }

    fn register_device_handle(&mut self, dev_id: DeviceTensorId) -> HandleRecord {
        let handle_id = self.alloc_id();
        let backing_id = dev_id.id();
        let desc = dev_id.desc().clone();
        self.handles.insert(handle_id, dev_id);
        (handle_id, backing_id, desc)
    }

    fn lookup_device(&self, op: &str, handle_id: u64) -> AuthorResult<&DeviceTensorId> {
        self.handles
            .get(&handle_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: op.into(),
                detail: format!("unknown or expired tensor handle {handle_id}"),
            })
    }
}

impl Drop for SessionRequestHost<'_> {
    fn drop(&mut self) {
        // Reacquire any lazily-suspended GPU grant before flushing or freeing GPU handles.
        let _ = <Self as RequestHost>::ensure_device_ready(self);
        // Persist any staged `.reusable()` entries BEFORE releasing handles (`A15`).
        <Self as RequestHost>::flush_reusable_commits(self);
        if self.tap_sink.is_some() {
            self.session.backend_mut().set_tap_sink(None);
        }
        <Self as RequestHost>::reclaim_dropped_handles(self);
        let kv_caches: Vec<TieredKvStore> = self.kv_caches.drain().map(|(_, c)| c).collect();
        for mut cache in kv_caches {
            let (store, _) = self.session.backend_mut().tensor_store_and_engine_mut();
            cache.clear(store);
        }
        let state_slots: Vec<StateSlotId> = self
            .states
            .drain()
            .map(|(_, binding)| binding.slot_id)
            .collect();
        for slot_id in state_slots {
            let _ = self.session.drop_state(slot_id);
        }
        let dev_handles: Vec<DeviceTensorId> = self.handles.drain().map(|(_, h)| h).collect();
        for handle in dev_handles {
            let _ = self.session.release_tensor(&handle);
        }
    }
}

impl RequestHost for SessionRequestHost<'_> {
    fn request_id(&self) -> u64 {
        self.lane
            .request_id
            .unwrap_or_else(|| self.session.request_spec().request_id)
    }

    fn authority_scope(&self) -> Option<&str> {
        self.lane
            .authority_scope
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    fn active_stream_item(&self) -> usize {
        self.lane.active_stream_item
    }

    fn set_active_stream_item(&mut self, item: usize) {
        self.lane.active_stream_item = item;
    }

    fn swap_lane(&mut self, lane: &mut LaneState) {
        std::mem::swap(&mut self.lane, lane);
    }

    fn forget_llm_prefix_scope(&mut self, project: &str) -> usize {
        {
            let mut queue = self
                .reusable_commit_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            queue.retain(|(key, _)| {
                !crate::author::session::matches_project(key.authority_scope.as_deref(), project)
            });
        }
        self.session.forget_llm_prefix_scope(project)
    }

    fn set_vram_cap_controller(
        &mut self,
        controller: Option<Arc<crate::yield_gate::LiveVramCapController>>,
    ) {
        self.session.set_vram_cap_controller(controller);
    }

    fn apply_pending_live_vram_cap(&mut self) -> bool {
        self.session.apply_pending_live_vram_cap()
    }

    fn apply_live_vram_cap(&mut self, cap_bytes: Option<u64>) -> (u64, u64) {
        self.session.apply_live_vram_cap(cap_bytes)
    }

    fn backend_residency_counters(&self) -> (u64, u64, u64, u64, u64) {
        let stats = self.session.stats();
        let resident = self.session.backend().resident_pinned_bytes();
        (
            stats.pinned_bytes_uploaded_total,
            stats.pinned_weights_evicted_total,
            resident,
            stats.cuda_graph_captures,
            stats.cuda_graph_replays,
        )
    }

    fn is_cancelled(&self) -> bool {
        self.lane.cancel_token.is_cancelled()
    }

    fn cancel_token(&self) -> CancelToken {
        self.lane.cancel_token.clone()
    }

    fn next_child_id(&mut self) -> u64 {
        self.session.next_child_id()
    }

    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher> {
        self.child_dispatcher.as_deref()
    }

    fn child_wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>> {
        self.wait_permit.as_ref().map(Arc::clone)
    }

    fn wait_permit_error(&self) -> Option<AuthorError> {
        self.child_wait_permit()
            .as_deref()
            .and_then(ChildWaitPermit::reacquire_error)
    }

    fn ensure_device_ready(&self) -> AuthorResult<()> {
        if let Some(permit) = self.child_wait_permit() {
            permit.ensure_device_ready()?;
        }
        Ok(())
    }

    fn default_weight_slot(&self) -> &str {
        &self.default_slot
    }

    fn ulysses_rank(&self) -> UlyssesRankConfig {
        if let Some(t) = self.ulysses_transport.as_deref() {
            return t.ulysses_rank();
        }
        self.session.backend().ulysses_rank_config()
    }

    fn weight_resolver(&self) -> &dyn WeightResolver {
        if let Some(r) = self.resolver {
            r
        } else if let Some(store) = self.session.weights() {
            store.as_ref()
        } else {
            &self.empty_resolver
        }
    }

    fn drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::clone(&self.drop_queue)
    }

    fn state_drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::clone(&self.state_drop_queue)
    }

    fn kv_drop_queue(&self) -> Arc<Mutex<Vec<u64>>> {
        Arc::clone(&self.kv_drop_queue)
    }

    fn create_kv_cache(&mut self, cfg: KvCacheConfig) -> AuthorResult<u64> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let store = TieredKvStore::new(cfg).map_err(AuthorError::Exec)?;
        let cache_id = store.cache_id();
        self.kv_caches.insert(cache_id, store);
        Ok(cache_id)
    }

    fn kv_cache_write_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
        k_handle: u64,
        v_handle: u64,
    ) -> AuthorResult<KvTier> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let k_dev = self
            .lookup_device("kv_cache_write_layer(k)", k_handle)?
            .clone();
        let v_dev = self
            .lookup_device("kv_cache_write_layer(v)", v_handle)?
            .clone();
        let make_way = |config: &KvCacheConfig| config.vram_budget_without_ram.is_some();
        self.with_kv_cache(cache_id, "kv_cache_write_layer", make_way, |cache, ctx| {
            cache.write_layer(ctx, layer, &k_dev, &v_dev)
        })
    }

    fn kv_cache_append_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
        k_handle: u64,
        v_handle: u64,
        seq_axis: usize,
    ) -> AuthorResult<KvTier> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let k_dev = self
            .lookup_device("kv_cache_append_layer(k)", k_handle)?
            .clone();
        let v_dev = self
            .lookup_device("kv_cache_append_layer(v)", v_handle)?
            .clone();
        let headroom = self.speculative_vram_headroom_bytes();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_append_layer".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, engine) = self.session.backend_mut().tensor_store_and_engine_mut();
        let mut ctx = KvExecContext::from_engine(store, engine, headroom);
        cache
            .append_layer(&mut ctx, layer, &k_dev, &v_dev, seq_axis)
            .map_err(AuthorError::Exec)
    }

    fn kv_cache_prefetch_layer(&mut self, cache_id: u64, layer: usize) -> AuthorResult<()> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let headroom = self.speculative_vram_headroom_bytes();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_prefetch_layer".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, engine) = self.session.backend_mut().tensor_store_and_engine_mut();
        let mut ctx = KvExecContext::from_engine(store, engine, headroom);
        cache
            .prefetch_layer(&mut ctx, layer)
            .map_err(AuthorError::Exec)
    }

    fn kv_cache_read_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
    ) -> AuthorResult<(HandleRecord, HandleRecord)> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let name = "kv_cache_read_layer";
        let read = match self.with_kv_cache(cache_id, name, |_| true, |cache, ctx| cache.read_on_card(ctx, layer)) {
            Err(AuthorError::Exec(ExecError::OutOfMemory { .. })) => {
                self.with_kv_cache(cache_id, name, |_| true, |cache, ctx| cache.read_layer(ctx, layer))
            }
            read => read,
        };
        let (k_dev, v_dev) = read?;
        let k_rec = self.register_device_handle(k_dev);
        let v_rec = self.register_device_handle(v_dev);
        Ok((k_rec, v_rec))
    }

    fn kv_cache_clear_layer(&mut self, cache_id: u64, layer: usize) -> AuthorResult<()> {
        self.reclaim_dropped_handles();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_clear_layer".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, _) = self.session.backend_mut().tensor_store_and_engine_mut();
        cache.clear_layer(store, layer).map_err(AuthorError::Exec)
    }

    fn kv_cache_clear(&mut self, cache_id: u64) -> AuthorResult<()> {
        self.reclaim_dropped_handles();
        let cache = self
            .kv_caches
            .get_mut(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_clear".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        let (store, _) = self.session.backend_mut().tensor_store_and_engine_mut();
        cache.clear(store);
        Ok(())
    }

    fn kv_cache_layer_info(
        &self,
        cache_id: u64,
        layer: usize,
    ) -> AuthorResult<Option<KvLayerInfo>> {
        let cache = self
            .kv_caches
            .get(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_layer_info".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        cache.layer_info(layer).map_err(AuthorError::Exec)
    }

    fn kv_cache_stats(&self, cache_id: u64) -> AuthorResult<KvCacheStats> {
        let cache = self
            .kv_caches
            .get(&cache_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "kv_cache_stats".into(),
                detail: format!("unknown kv cache {cache_id}"),
            })?;
        Ok(cache.stats())
    }

    fn destroy_kv_cache(&mut self, cache_id: u64) {
        if let Some(mut cache) = self.kv_caches.remove(&cache_id) {
            let (store, _) = self.session.backend_mut().tensor_store_and_engine_mut();
            cache.clear(store);
        }
    }

    fn reclaim_dropped_handles(&mut self) {
        // A pending cache export can still own the last reference to a result.
        // Keep both queues intact during host-only activity on a parked parent.
        if self.wait_permit.as_ref().is_some_and(|p| p.suspended() || p.reacquire_error().is_some()) {
            return;
        }
        // Persist any staged `.reusable()` entries BEFORE releasing dropped handles (`A15`) so
        // `let y = req.reusable().compute(...).await?; drop(y);` still populates the cache.
        self.flush_reusable_commits();
        // Retire finished/dropped state writer slots first so their backing refcounts drop before
        // handle reclamation checks final release.
        let dropped_caches: Vec<u64> = self
            .kv_drop_queue
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();
        for cid in dropped_caches {
            self.destroy_kv_cache(cid);
        }
        let retired_states: Vec<u64> = self
            .state_drop_queue
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();
        for state_id in retired_states {
            if let Some(binding) = self.states.remove(&state_id) {
                let _ = self.session.drop_state(binding.slot_id);
            }
        }
        let dropped_handles: Vec<u64> = self
            .drop_queue
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();
        for hid in dropped_handles {
            if let Some(dev_id) = self.handles.remove(&hid) {
                let _ = self.session.release_tensor(&dev_id);
            }
        }
    }

    fn reusable_weight_context(&mut self) -> (u64, u64, [u8; 32]) {
        self.session.reusable_weight_context()
    }

    fn reusable_commit_queue(&self) -> Option<Arc<Mutex<Vec<(ReusableResultKey, Vec<u64>)>>>> {
        Some(Arc::clone(&self.reusable_commit_queue))
    }

    fn flush_reusable_commits(&mut self) {
        if self.wait_permit.as_ref().is_some_and(|p| p.suspended() || p.reacquire_error().is_some()) {
            return;
        }
        let pending: Vec<(ReusableResultKey, Vec<u64>)> = self
            .reusable_commit_queue
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();
        for (key, hids) in pending {
            if !hids.is_empty() && key.authority_scope.as_deref() == self.authority_scope() {
                let _ = self.snapshot_reusable(key, &hids);
            }
        }
    }

    fn lookup_reusable_handles(
        &mut self,
        key: &ReusableResultKey,
    ) -> AuthorResult<Option<Vec<HandleRecord>>> {
        self.ensure_device_ready()?;
        self.flush_reusable_commits();
        let Some(cached) = self.session.lookup_reusable_result(key) else {
            return Ok(None);
        };
        let mut unique_devs: Vec<DeviceTensorId> = Vec::with_capacity(cached.unique_outputs.len());
        for (desc, bytes) in &cached.unique_outputs {
            match self.session.import_tensor(desc.clone(), bytes) {
                Ok(dev_id) => {
                    if self.session.tensor_store().is_cuda_device(&dev_id) {
                        let totals = &mut self.transfer_totals;
                        totals.memo_h2d_bytes =
                            totals.memo_h2d_bytes.saturating_add(dev_id.byte_len());
                    }
                    unique_devs.push(dev_id);
                }
                Err(err) => {
                    for dev in unique_devs {
                        let _ = self.session.release_tensor(&dev);
                    }
                    return Err(err);
                }
            }
        }
        let mut seen_unique = vec![false; unique_devs.len()];
        let mut retained_extras: Vec<DeviceTensorId> = Vec::new();
        let mut ordered_devs: Vec<DeviceTensorId> =
            Vec::with_capacity(cached.output_alias_indices.len());
        for &u_idx in &cached.output_alias_indices {
            let dev_id = unique_devs[u_idx].clone();
            if seen_unique[u_idx] {
                if let Err(err) = self.session.retain_tensor(&dev_id) {
                    for d in retained_extras {
                        let _ = self.session.release_tensor(&d);
                    }
                    for d in unique_devs {
                        let _ = self.session.release_tensor(&d);
                    }
                    return Err(err);
                }
                retained_extras.push(dev_id.clone());
            } else {
                seen_unique[u_idx] = true;
            }
            ordered_devs.push(dev_id);
        }
        self.last_graph_output_backings.clear();
        let mut results = Vec::with_capacity(ordered_devs.len());
        for dev_id in ordered_devs {
            self.last_graph_output_backings
                .push((dev_id.id(), dev_id.clone()));
            results.push(self.register_device_handle(dev_id));
        }
        Ok(Some(results))
    }

    fn most_beside(&self, graph: &OpGraph) -> AuthorResult<u64> {
        let whole = self.session.whole_bytes(graph)?;
        let cap = self.session.request_spec().hw_budget.effective_cap_bytes();
        let backend = self.session.backend();
        let most = backend.memory_limit().map_or(cap, |limit| limit.min(cap));
        Ok(most.saturating_sub(whole.saturating_add(backend.tensor_store().resident_tensor_bytes())))
    }

    fn fits(&self, graph: &OpGraph) -> AuthorResult<bool> {
        self.session.fits(graph)
    }

    fn run_graph_handles(
        &mut self,
        graph: &OpGraph,
        input_handles: &[u64],
    ) -> AuthorResult<Vec<HandleRecord>> {
        #[cfg(test)]
        let on_cpu = self.as_on_card.as_mut().map(|runs| {
            runs.push((graph.in_place.len(), graph.leaving.len()));
            assert_eq!(graph.beside, graph.clone().with_room_beside().beside, "plans leave room for both");
            // The CPU reads copies only.
            graph.clone().with_in_place(BTreeSet::new())
        });
        #[cfg(test)]
        let graph = on_cpu.as_ref().unwrap_or(graph);
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        self.session.backend_mut().yield_gate.clone_from(&self.yield_gate);
        if input_handles.len() != graph.inputs.len() {
            return Err(AuthorError::InvalidOp {
                op: "SessionRequestHost::run_graph_handles".into(),
                detail: format!(
                    "expected {} inputs, got {}",
                    graph.inputs.len(),
                    input_handles.len()
                ),
            });
        }
        let mut input_map: BTreeMap<ValId, ExecInput<'_>> = BTreeMap::new();
        for (&val_id, &hid) in graph.inputs.iter().zip(input_handles) {
            let dev_id = self.lookup_device("run_graph_handles", hid)?.clone();
            let input = match graph.in_place.contains(&val_id) {
                true => ExecInput::DeviceDirect(dev_id),
                false => ExecInput::Device(dev_id),
            };
            input_map.insert(val_id, input);
        }
        let mut output_bindings = BTreeMap::new();
        for out_val in graph.unique_outputs() {
            output_bindings.insert(out_val, ExecOutputBinding::Device);
        }

        let (bound_out, _) = self.session.execute_bound_with_parent(
            graph,
            &input_map,
            &output_bindings,
            true,
            None,
            Drafted::No,
            self.encoder_parent.as_deref_mut(),
        )?;
        let st = self.session.stats();
        let h2d = st.host_to_device_input_bytes_last_run;
        let d2h = st.device_to_host_output_bytes_last_run;
        self.run_io_history.push((h2d, d2h));
        self.transfer_totals.graph_h2d_bytes =
            self.transfer_totals.graph_h2d_bytes.saturating_add(h2d);
        self.transfer_totals.graph_d2h_bytes =
            self.transfer_totals.graph_d2h_bytes.saturating_add(d2h);

        self.last_graph_output_backings.clear();
        let mut results = Vec::with_capacity(bound_out.ordered_outputs.len());
        for item in bound_out.ordered_outputs {
            match item {
                BoundOutputValue::Device(dev_id) => {
                    self.last_graph_output_backings
                        .push((dev_id.id(), dev_id.clone()));
                    results.push(self.register_device_handle(dev_id));
                }
                BoundOutputValue::Host(_) => {
                    return Err(AuthorError::InvalidOp {
                        op: "SessionRequestHost::run_graph_handles".into(),
                        detail: "unexpected host output for Device output binding".into(),
                    });
                }
            }
        }
        Ok(results)
    }

    fn sync_compute(&mut self) -> AuthorResult<()> {
        #[cfg(test)]
        self.sync_compute_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.session.backend().engine().sync_compute()?;
        Ok(())
    }

    fn is_on_card(&self, handle_id: u64) -> bool {
        #[cfg(test)]
        if let Some(runs) = &self.as_on_card {
            return runs.len() != 1;
        }
        self.lookup_device("is_on_card", handle_id).is_ok_and(|dev| self.session.tensor_store().is_cuda_device(dev))
    }

    fn is_cuda_host(&self) -> bool {
        self.session.target().is_cuda
    }

    fn supports_device_argmax(&self) -> bool {
        self.session.backend().engine().has_nan_safe_argmax_f32()
    }

    fn is_handle_own(&self, handle_id: u64) -> bool {
        let writer = (self.nonce, handle_id);
        self.handles.get(&handle_id).is_some_and(|dev| self.session.tensor_store().may_write(dev, writer, None))
    }

    fn write_behind(&mut self, handle_id: u64, from: usize) {
        let writer = (self.nonce, handle_id);
        let Some(dev) = self.handles.get(&handle_id) else { return };
        let store = self.session.tensor_store();
        // Asked for every tensor in every step, and mostly the answer is there already.
        if store.may_write(dev, writer, Some(from)) || !store.writes_behind(dev, writer) && self.is_handle_host_spilled(handle_id) {
            return;
        }
        self.session.backend_mut().write_behind(dev, writer, from);
    }

    fn is_only_handle(&self, handle_id: u64) -> bool {
        let Some(dev_id) = self.handles.get(&handle_id) else { return false };
        self.handles.values().filter(|other| other.id() == dev_id.id()).count() == 1
    }

    fn is_handle_cuda_resident(&self, handle_id: u64) -> bool {
        let Some(dev_id) = self.handles.get(&handle_id) else {
            return false;
        };
        self.session.tensor_store().is_cuda_device(dev_id)
    }

    fn drafting_cost(&self, on_card: f64) -> Option<f64> {
        self.session.drafting_cost(on_card)
    }

    fn model_ceiling_bytes(&self) -> Option<u64> {
        #[cfg(test)]
        if self.card_bytes.is_some() {
            return self.card_bytes;
        }
        self.session.backend().engine().model_ceiling_bytes()
    }

    fn step_bytes(&self, graph: &OpGraph, head: Option<&OpGraph>, ram: u64) -> AuthorResult<[u64; 3]> {
        self.session.step_bytes(graph, head, ram)
    }

    fn most_ram_for_experts(&self) -> u64 {
        self.session.backend().most_ram_for_experts()
    }

    fn lm_rooms(&mut self) -> Option<&mut HashMap<crate::author::llm::LmRoomKey, (usize, bool)>> {
        Some(self.session.lm_rooms())
    }

    fn is_handle_host_spilled(&self, handle_id: u64) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.simulate_kv_host_spilled {
            return true;
        }
        #[cfg(test)]
        if self.saved_in_ram && self.handles.get(&handle_id).is_some_and(|dev| self.session.backend().tensor_store().is_saved(dev.id())) {
            return true;
        }
        self.session.target().is_cuda && !self.is_handle_cuda_resident(handle_id)
    }

    fn expert_slots(&self, slot: &str) -> Option<SlotLayers> {
        self.session.expert_slots(slot)
    }

    fn expert_fit(&mut self, step: GraphFingerprint, reads: Reads) -> ExpertFitted {
        self.session.expert_fitted(step, reads)
    }

    fn fewer_expert_slots(&mut self, err: &AuthorError) -> bool {
        self.session.fewer_expert_slots(err)
    }

    fn fit_experts(&mut self, steps: &[(&OpGraph, bool)], more: u64) -> AuthorResult<bool> {
        self.reclaim_dropped_handles();
        // What running chats keep; saved prefixes nobody reads have no handle, and leave the card before experts do.
        let mut live: Vec<_> = self.handles.values().map(|t| (t.id(), t.byte_len())).collect();
        live.sort_unstable();
        live.dedup();
        self.session.fit_experts(steps, live.iter().map(|&(_, bytes)| bytes).sum(), more)
    }

    fn lookup_recorded_lm_graph(
        &self,
        key: &crate::author::llm::LmBucketKey,
    ) -> Option<Arc<crate::author::llm::RecordedLmGraph>> {
        self.session.lookup_recorded_lm_graph(key)
    }

    fn insert_recorded_lm_graph(
        &mut self,
        key: crate::author::llm::LmBucketKey,
        graph: Arc<crate::author::llm::RecordedLmGraph>,
    ) {
        self.session.insert_recorded_lm_graph(key, graph);
    }

    fn may_have_room_now(&self) -> bool {
        self.session.may_have_room_now()
    }

    fn running_chats_fit(&self) -> bool {
        self.session.running_fit()
    }

    fn bring_back(&mut self, state: &[(u64, u64)]) -> AuthorResult<()> {
        let state = state.iter().filter_map(|(id, reserve)| Some((self.handles.get(id)?.clone(), *reserve)));
        self.session.bring_back(&state.collect::<Vec<_>>())
    }

    fn leave_last(&mut self, state: &[u64]) {
        self.session.backend_mut().leave_last(state.iter().filter_map(|id| self.handles.get(id)));
    }

    fn run_lm_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &[FastGraphInput<'_>],
        first_to_host: bool,
        ends_prompt: bool,
        allow_graph_capture: bool,
        next: Option<usize>,
        drafted: Drafted<'_>,
    ) -> AuthorResult<(Vec<u8>, Vec<HandleRecord>)> {
        self.ensure_device_ready()?;
        self.session.ends_prompt = ends_prompt;
        self.reclaim_dropped_handles();
        if inputs.len() != graph.inputs.len() {
            return Err(AuthorError::InvalidOp {
                op: "SessionRequestHost::run_lm_graph".into(),
                detail: format!("expected {} inputs, got {}", graph.inputs.len(), inputs.len()),
            });
        }
        let mut input_map: BTreeMap<ValId, ExecInput<'_>> = BTreeMap::new();
        for (&val_id, inp) in graph.inputs.iter().zip(inputs) {
            let exec_in = match inp {
                FastGraphInput::Host(bytes) => ExecInput::Host(bytes),
                FastGraphInput::Device(hid) => {
                    ExecInput::Device(self.lookup_device("run_lm_graph", *hid)?.clone())
                }
                FastGraphInput::DeviceDirect(hid) => {
                    ExecInput::DeviceDirect(self.lookup_device("run_lm_graph", *hid)?.clone())
                }
            };
            input_map.insert(val_id, exec_in);
        }
        self.session.keep_running(self.handles.values().map(DeviceTensorId::id));
        let to_host = graph.outputs.first().filter(|_| first_to_host);
        let output_bindings = graph
            .unique_outputs()
            .into_iter()
            .map(|out| match to_host == Some(&out) {
                true => (out, ExecOutputBinding::Host),
                false => (out, ExecOutputBinding::Device),
            })
            .collect();
        let (bound_out, _) = self.session.execute_bound_with_parent(
            graph,
            &input_map,
            &output_bindings,
            allow_graph_capture,
            next,
            drafted,
            self.encoder_parent.as_deref_mut(),
        )?;
        self.session.expert_fit.steps += 1;
        let st = self.session.stats();
        let h2d = st.host_to_device_input_bytes_last_run;
        let d2h = st.device_to_host_output_bytes_last_run;
        self.run_io_history.push((h2d, d2h));
        self.transfer_totals.graph_h2d_bytes =
            self.transfer_totals.graph_h2d_bytes.saturating_add(h2d);
        self.transfer_totals.graph_d2h_bytes =
            self.transfer_totals.graph_d2h_bytes.saturating_add(d2h);
        if first_to_host {
            self.transfer_totals.host_sync_count =
                self.transfer_totals.host_sync_count.saturating_add(1);
        }

        self.last_graph_output_backings.clear();
        let mut on_host = Vec::new();
        let mut on_device = Vec::with_capacity(graph.outputs.len());
        for item in bound_out.ordered_outputs {
            match item {
                BoundOutputValue::Host(bytes) => on_host = bytes,
                BoundOutputValue::Device(dev_id) => {
                    self.last_graph_output_backings
                        .push((dev_id.id(), dev_id.clone()));
                    on_device.push(self.register_device_handle(dev_id));
                }
            }
        }
        Ok((on_host, on_device))
    }

    fn try_replay_warm_decode_graph(
        &mut self,
        fingerprint: GraphFingerprint,
        host_inputs: &[&[u8]],
        direct_handles: &[u64],
    ) -> AuthorResult<Option<Vec<u8>>> {
        self.ensure_device_ready()?;
        let mut dev_refs = Vec::with_capacity(direct_handles.len());
        for &hid in direct_handles {
            let Some(dev) = self.handles.get(&hid) else {
                return Ok(None);
            };
            dev_refs.push(dev);
        }
        let out = self.session.try_replay_warm_decode_graph(
            fingerprint,
            host_inputs,
            &dev_refs,
        )?;
        if out.is_some() {
            let st = self.session.stats();
            let h2d = st.host_to_device_input_bytes_last_run;
            let d2h = st.device_to_host_output_bytes_last_run;
            self.run_io_history.push((h2d, d2h));
            self.transfer_totals.graph_h2d_bytes =
                self.transfer_totals.graph_h2d_bytes.saturating_add(h2d);
            self.transfer_totals.graph_d2h_bytes =
                self.transfer_totals.graph_d2h_bytes.saturating_add(d2h);
            self.transfer_totals.host_sync_count =
                self.transfer_totals.host_sync_count.saturating_add(1);
        }
        Ok(out)
    }
    fn emit_text_delta(&mut self, delta: &TextDelta) {
        if let Some(tx) = self.lane.text_delta_tx.as_ref() {
            let _ = tx.send(delta.clone());
        }
        if let Some(cb) = self.text_delta_cb.as_mut() {
            cb(delta);
        }
    }

    fn has_logit_filter(&self) -> bool {
        self.logit_filter.is_some()
    }

    fn apply_logit_filter(&mut self, logits: &mut [f32]) -> AuthorResult<()> {
        if let Some(filter) = self.logit_filter.as_mut() {
            filter.mask_logits(logits)?;
        }
        Ok(())
    }

    fn on_token_committed(&mut self, token_id: u32) -> AuthorResult<()> {
        if let Some(filter) = self.logit_filter.as_mut() {
            filter.commit_token(token_id)?;
        }
        Ok(())
    }

    fn maybe_inject_speculative_repair_fault(&mut self, stage: &str) -> AuthorResult<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let armed =
                |fault: &mut &str| *fault == stage || fault.strip_suffix("_oom") == Some(stage);
            if let Ok(mut guard) = self.speculative_repair_fault.lock()
                && let Some(fault) = guard.take_if(armed)
            {
                if fault.ends_with("_oom") {
                    return Err(AuthorError::ResourceExhausted(format!(
                        "injected refusal at stage '{stage}'"
                    )));
                }
                return Err(AuthorError::InvalidOp {
                    op: format!("speculative_repair({stage})"),
                    detail: format!("injected speculative repair failure at stage '{stage}'"),
                });
            }
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = stage;
        Ok(())
    }

    fn record_draft_proposal(
        &mut self,
        round: usize,
        proposals: &[u32],
        first_logits: Option<Vec<f32>>,
    ) {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.capture_draft_proposals {
            self.draft_proposals_log
                .push((round, proposals.to_vec(), first_logits));
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = (round, proposals, first_logits);
    }

    fn should_capture_draft_proposals(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.capture_draft_proposals
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            false
        }
    }

    fn import_host_tensor(&mut self, tensor: HostTensor) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let byte_len = tensor.bytes().len() as u64;
        let desc = tensor.desc().clone();
        let dev_id = self.session.import_tensor(desc, tensor.bytes())?;
        self.transfer_totals.import_bytes =
            self.transfer_totals.import_bytes.saturating_add(byte_len);
        Ok(self.register_device_handle(dev_id))
    }

    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dev_id = self.lookup_device("readback", handle_id)?.clone();
        let desc = dev_id.desc().clone();
        let bytes = self.session.readback_tensor(&dev_id)?;
        self.transfer_totals.readback_bytes = self
            .transfer_totals
            .readback_bytes
            .saturating_add(bytes.len() as u64);
        self.transfer_totals.host_sync_count =
            self.transfer_totals.host_sync_count.saturating_add(1);
        HostTensor::from_raw(desc, bytes)
    }

    fn release_handle(&mut self, handle_id: u64) {
        if let Some(dev_id) = self.handles.remove(&handle_id) {
            let _ = self.session.release_tensor(&dev_id);
        }
    }

    fn create_noise(&mut self, spec: &NoiseSpec) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let (desc, bytes) = generate_noise_bytes(spec)?;
        let dev_id = self.session.import_tensor(desc, &bytes)?;
        self.transfer_totals.noise_upload_bytes = self
            .transfer_totals
            .noise_upload_bytes
            .saturating_add(bytes.len() as u64);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_zeros(&mut self, desc: TensorDesc) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dev_id = self.session.alloc_zeroed_tensor(desc)?;
        Ok(self.register_device_handle(dev_id))
    }

    fn create_zeros_to_grow(&mut self, desc: TensorDesc, reserve: u64) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dev_id = self.session.alloc_zeroed_tensor_to_grow(desc, reserve)?;
        Ok(self.register_device_handle(dev_id))
    }

    fn grow_handle(
        &mut self,
        handle_id: u64,
        desc: &TensorDesc,
        axis: usize,
    ) -> AuthorResult<Option<HandleRecord>> {
        self.ensure_device_ready()?;
        let dev_id = self.lookup_device("grow_handle", handle_id)?.clone();
        let Some(grown) = self.session.grow_tensor(&dev_id, desc, axis)? else {
            return Ok(None);
        };
        let wrote_behind = self.session.tensor_store().writes_behind(&grown, (self.nonce, handle_id));
        self.handles.remove(&handle_id);
        let record = self.register_device_handle(grown.clone());
        if wrote_behind {
            self.session.backend_mut().writer_is_now(&grown, (self.nonce, record.0));
        }
        Ok(Some(record))
    }

    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let desc = TensorDesc::contiguous(Vec::new(), DType::F32);
        let dev_id = self.session.import_tensor(desc, &value.to_le_bytes())?;
        self.transfer_totals.scalar_upload_bytes =
            self.transfer_totals.scalar_upload_bytes.saturating_add(4);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_scalar_i64(&mut self, value: i64) -> AuthorResult<HandleRecord> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let desc = TensorDesc::contiguous(Vec::new(), DType::I64);
        let dev_id = self.session.import_tensor(desc, &value.to_le_bytes())?;
        self.transfer_totals.scalar_upload_bytes =
            self.transfer_totals.scalar_upload_bytes.saturating_add(8);
        Ok(self.register_device_handle(dev_id))
    }

    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dev_id = self.lookup_device("create_state", initial_handle)?.clone();
        let desc = dev_id.desc().clone();
        // Retain a dedicated reference owned by the StateSlot so external clones stay valid.
        self.session.retain_tensor(&dev_id)?;
        let slot_id = match self.session.create_state(dev_id.clone()) {
            Ok(id) => id,
            Err(err) => {
                let _ = self.session.release_tensor(&dev_id);
                return Err(err);
            }
        };
        let state_id = self.alloc_id();
        self.states.insert(
            state_id,
            StateBinding {
                slot_id,
                handle_id: initial_handle,
                desc: desc.clone(),
            },
        );
        Ok((state_id, 0, desc))
    }

    fn state_handle(&self, state_id: u64, expected_version: u64) -> AuthorResult<u64> {
        let binding = self
            .states
            .get(&state_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "state_handle".into(),
                detail: format!("unknown state {state_id}"),
            })?;
        let slot = self.session.state_slot(binding.slot_id)?;
        if slot.version != expected_version {
            return Err(AuthorError::InvalidOp {
                op: "state_handle".into(),
                detail: format!(
                    "stale state version {expected_version} != current {}",
                    slot.version
                ),
            });
        }
        Ok(binding.handle_id)
    }

    fn commit_state_group(
        &mut self,
        updates: &[(u64, u64, u64)],
        optional_output: Option<u64>,
    ) -> AuthorResult<Vec<u64>> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();

        // Phase 1: prevalidate EVERY member + injectable failure seam BEFORE any retention/mutation!
        let mut store_updates = Vec::with_capacity(updates.len());
        for (i, &(state_id, expected_version, next_handle)) in updates.iter().enumerate() {
            if updates[..i]
                .iter()
                .any(|&(prev_sid, _, _)| prev_sid == state_id)
            {
                return Err(AuthorError::InvalidOp {
                    op: "commit_state_group".into(),
                    detail: format!("duplicate state id {state_id} in coupled commit"),
                });
            }
            #[cfg(any(test, feature = "test-hooks"))]
            {
                let injected = self
                    .fail_commit_slot
                    .lock()
                    .ok()
                    .and_then(|mut g| if *g == Some(i) { g.take() } else { None });
                if injected.is_some() {
                    return Err(AuthorError::InvalidOp {
                        op: "commit_state_group".into(),
                        detail: format!("injected commit failure on coupled state slot index {i}"),
                    });
                }
            }
            let next_dev = self
                .lookup_device("commit_state_group", next_handle)?
                .clone();
            let binding = self
                .states
                .get(&state_id)
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "commit_state_group".into(),
                    detail: format!("unknown state {state_id}"),
                })?;
            let slot = self.session.state_slot(binding.slot_id)?;
            if slot.version != expected_version {
                return Err(AuthorError::InvalidOp {
                    op: "commit_state_group".into(),
                    detail: format!(
                        "stale state version {expected_version} != current {} for state {state_id}",
                        slot.version
                    ),
                });
            }
            if *next_dev.desc() != binding.desc {
                return Err(AuthorError::InvalidShape {
                    op: "commit_state_group".into(),
                    detail: format!(
                        "next state[{i}] {:?} != committed {:?}",
                        next_dev.desc(),
                        binding.desc
                    ),
                });
            }
            store_updates.push((binding.slot_id, expected_version, next_dev));
        }
        let opt_out_dev = match optional_output {
            Some(hid) => Some(self.lookup_device("commit_state_group", hid)?.clone()),
            None => None,
        };

        // Phase 2: retain one StateSlot ref per member (rolling back on error).
        let mut retained = Vec::with_capacity(store_updates.len());
        for (_, _, dev_id) in &store_updates {
            if let Err(err) = self.session.retain_tensor(dev_id) {
                for r in retained {
                    let _ = self.session.release_tensor(&r);
                }
                return Err(err);
            }
            retained.push(dev_id.clone());
        }
        // Phase 3: ONE atomic group publication inside DeviceTensorStore!
        let committed = match self.session.commit_state_group(&store_updates, opt_out_dev) {
            Ok((slots, _)) => slots,
            Err(err) => {
                for r in retained {
                    let _ = self.session.release_tensor(&r);
                }
                return Err(err);
            }
        };

        // Phase 4: infallible host binding update.
        for &(state_id, _, next_handle) in updates {
            if let Some(binding) = self.states.get_mut(&state_id) {
                binding.handle_id = next_handle;
            }
        }
        Ok(committed.into_iter().map(|s| s.version).collect())
    }

    fn abort_state_group(&mut self, state_ids: &[u64], tentative_handles: &[u64]) {
        let mut tentative_devs = Vec::with_capacity(tentative_handles.len());
        for &hid in tentative_handles {
            if let Some(dev_id) = self.handles.remove(&hid) {
                tentative_devs.push(dev_id);
            }
        }
        if let Some(binding) = state_ids.first().and_then(|sid| self.states.get(sid)) {
            let _ = self.session.abort_state(binding.slot_id, &tentative_devs);
        } else {
            for dev_id in tentative_devs {
                let _ = self.session.release_tensor(&dev_id);
            }
        }
    }

    fn drop_state(&mut self, state_id: u64) {
        if let Some(binding) = self.states.remove(&state_id) {
            let _ = self.session.drop_state(binding.slot_id);
        }
    }

    fn in_place_write_slice(
        &mut self,
        state_id: u64,
        expected_version: u64,
        update_handle: u64,
        axis_starts: &[usize],
    ) -> AuthorResult<Option<SliceUndoRegion>> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let update_dev = self
            .lookup_device("in_place_write_slice", update_handle)?
            .clone();
        let slot_id = self
            .states
            .get(&state_id)
            .ok_or_else(|| AuthorError::InvalidOp {
                op: "in_place_write_slice".into(),
                detail: format!("unknown state {state_id}"),
            })?
            .slot_id;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let call_idx = self.in_place_write_calls;
            self.in_place_write_calls = self.in_place_write_calls.saturating_add(1);
            let injected = self
                .fail_in_place_write
                .lock()
                .ok()
                .and_then(|mut g| match *g {
                    Some((target_idx, return_err)) if target_idx == call_idx => {
                        g.take();
                        Some(return_err)
                    }
                    _ => None,
                });
            if let Some(return_err) = injected {
                if return_err {
                    return Err(AuthorError::InvalidOp {
                        op: "in_place_write_slice".into(),
                        detail: format!("injected in-place write failure on slot call {call_idx}"),
                    });
                }
                return Ok(None);
            }
        }
        // Max unaliased refs in DeviceTensorStore = 2 (1 for `self.handles`, 1 for `StateSlot`).
        let result = self.session
            .in_place_write_slice(slot_id, expected_version, &update_dev, axis_starts, 2);
        // A partial write can lose the target before the caller receives its undo.
        // Invalidate the attempt here, including when called by native KV updates (`cr-447`).
        if matches!(
            &result,
            Err(AuthorError::Exec(crate::exec::ExecError::ValueLost { .. }))
        ) {
            self.lane.cancel_token.cancel();
        }
        result
    }

    fn restore_undo_region(&mut self, undo: SliceUndoRegion) -> AuthorResult<()> {
        self.ensure_device_ready()?;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let attempt_idx = self.restore_undo_calls.fetch_add(1, Ordering::AcqRel);
            let fail_injected = self.fail_restore_undo.lock().ok().is_some_and(|mut g| {
                if *g == Some(attempt_idx) {
                    g.take();
                    true
                } else {
                    false
                }
            });
            if fail_injected {
                self.lane.cancel_token.cancel();
                return Err(AuthorError::InvalidOp {
                    op: "restore_undo_region".into(),
                    detail: format!("injected undo restore failure on undo attempt {attempt_idx}"),
                });
            }
        }
        self.session
            .restore_undo_region(undo)
            .inspect_err(|_| self.lane.cancel_token.cancel())
    }

    fn write_slice_unpublished(
        &mut self,
        dst_handle: u64,
        src_handle: u64,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> AuthorResult<()> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let dst_dev = self
            .lookup_device("write_slice_unpublished(dst)", dst_handle)?
            .clone();
        let src_dev = self
            .lookup_device("write_slice_unpublished(src)", src_handle)?
            .clone();
        self.session
            .write_slice_unpublished(&dst_dev, &src_dev, axis_starts, max_unaliased_refs)
    }

    fn copy_device_bytes(
        &mut self,
        dst_handle: u64,
        dst_offset: usize,
        src_handle: u64,
        src_offset: usize,
        len_bytes: usize,
    ) -> AuthorResult<()> {
        self.reclaim_dropped_handles();
        let dst_dev = self
            .lookup_device("copy_device_bytes(dst)", dst_handle)?
            .clone();
        let src_dev = self
            .lookup_device("copy_device_bytes(src)", src_handle)?
            .clone();
        self.session
            .copy_device_bytes(&dst_dev, dst_offset, &src_dev, src_offset, len_bytes)
    }

    fn encode_text_role(
        &mut self,
        role: &str,
        spec: &TextEncode<'_>,
    ) -> AuthorResult<EncodedHostOutput> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let encoder = self
            .text_roles
            .get(role)
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })?;
        let artifacts = self.lane.artifacts.lock().unwrap_or_else(|e| e.into_inner());
        encoder.as_role().encode_scoped(
            role,
            spec,
            &artifacts,
            Some(&mut crate::author::session::EncoderParent(self.session)),
        )
    }

    fn encode_texts_role(
        &mut self,
        role: &str,
        specs: &[TextEncode<'_>],
    ) -> AuthorResult<Vec<EncodedHostOutput>> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let encoder = self
            .text_roles
            .get(role)
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })?;
        let artifacts = self.lane.artifacts.lock().unwrap_or_else(|e| e.into_inner());
        encoder.as_role().encode_batch_scoped(
            role,
            specs,
            &artifacts,
            Some(&mut crate::author::session::EncoderParent(self.session)),
        )
    }

    fn slot_config_json(&self, role: &str) -> AuthorResult<serde_json::Value> {
        self.lane
            .slot_config_overrides
            .get(role)
            .or_else(|| self.slot_configs.get(role))
            .cloned()
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })
    }

    fn slot_configs_map(&self) -> Option<Cow<'_, BTreeMap<String, serde_json::Value>>> {
        if self.lane.slot_config_overrides.is_empty() {
            Some(Cow::Borrowed(&self.slot_configs))
        } else {
            let mut merged = self.slot_configs.clone();
            for (k, v) in &self.lane.slot_config_overrides {
                merged.insert(k.clone(), v.clone());
            }
            Some(Cow::Owned(merged))
        }
    }

    fn has_text_encoder_role(&self, role: &str) -> bool {
        self.text_roles.contains_key(role)
    }

    fn weights_revision(&self) -> (u64, u64) {
        self.session.weights_revision_pair()
    }

    fn llm_prefix_lookup(
        &mut self,
        query: &LlmPrefixQuery,
    ) -> AuthorResult<Option<(usize, ModelState<HandleRecord>)>> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        let Some((matched, saved)) = self.session.lookup_llm_prefix(query) else {
            return Ok(None);
        };
        let mut held = Vec::new();
        let state = saved.map(|dev| -> AuthorResult<HandleRecord> {
            self.session.retain_tensor(dev)?;
            let rec = self.register_device_handle(dev.clone());
            held.push(rec.0);
            Ok(rec)
        });
        if state.is_err() {
            for id in held {
                self.release_handle(id);
            }
        }
        Ok(Some((matched, state?)))
    }

    fn llm_prefix_saved_at(&mut self, message: LlmPrefixQuery, end: usize) -> Arc<()> {
        self.session.will_be_saved(message, end)
    }

    fn llm_prefix_store(
        &mut self,
        mut prefixes: Vec<(CachedPrefixEntry, ModelState<u64>)>,
    ) -> AuthorResult<()> {
        self.ensure_device_ready()?;
        self.reclaim_dropped_handles();
        // Retain every value of every prefix before exposing the first one. A missing handle or
        // failed retain leaves both the old cache and its LRU intact.
        let mut retained = Vec::new();
        let staged = prefixes.iter_mut().try_for_each(|(entry, state)| {
            let tokens = entry.saves();
            entry.state = state.map(|&handle| -> AuthorResult<DeviceTensorId> {
                let dev = self.lookup_device("llm_prefix_store", handle)?.clone();
                self.session.retain_saved(&dev, tokens)?;
                retained.push(dev.clone());
                Ok(dev)
            })?;
            Ok(())
        });
        if staged.is_err() {
            self.session.release_saved(&retained);
            return staged;
        }
        for (entry, _) in prefixes {
            self.session.store_llm_prefix(entry);
        }
        Ok(())
    }

    fn record_llm_stat(&mut self, event: LlmStatEvent) {
        let stats = &mut self.lane.llm_stats;
        match event {
            LlmStatEvent::GraphRecorded => {
                stats.graph_recordings = stats.graph_recordings.saturating_add(1);
            }
            LlmStatEvent::GraphReused => {
                stats.graph_reuses = stats.graph_reuses.saturating_add(1);
            }
            LlmStatEvent::InPlaceKvWrite => {
                stats.in_place_kv_writes = stats.in_place_kv_writes.saturating_add(1);
            }
            LlmStatEvent::CowKvWrite => {
                stats.cow_kv_writes = stats.cow_kv_writes.saturating_add(1);
            }
            LlmStatEvent::KvGrow => {
                stats.kv_grows = stats.kv_grows.saturating_add(1);
            }
            LlmStatEvent::PrefixCacheHit => {
                stats.prefix_cache_hits = stats.prefix_cache_hits.saturating_add(1);
            }
            LlmStatEvent::PrefixCacheMiss => {
                stats.prefix_cache_misses = stats.prefix_cache_misses.saturating_add(1);
            }
            LlmStatEvent::Timing {
                prefill_us,
                ttft_us,
                first_visible_text_us,
                decode_us,
                prefill_tokens,
                decode_steps,
            } => {
                stats.last_prefill_us = prefill_us;
                stats.last_ttft_us = ttft_us;
                stats.last_first_visible_text_us = first_visible_text_us;
                stats.last_decode_us = decode_us;
                stats.last_prefill_tokens = prefill_tokens;
                stats.last_decode_steps = decode_steps;
            }
        }
    }

    fn should_capture_prefill_logits(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.capture_prefill_logits
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            false
        }
    }

    fn record_prefill_logits(&mut self, logits: Vec<f32>) {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.last_prefill_logits = Some(logits);
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = logits;
    }

    fn slot_tokenizer(&self, role: &str) -> AuthorResult<Tokenizer> {
        self.tokenizers
            .get(role)
            .cloned()
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })
    }

    fn has_role(&self, role: &str) -> bool {
        self.declared_roles.contains(role)
            || self.text_roles.contains_key(role)
            || self.lane.slot_config_overrides.contains_key(role)
            || self.slot_configs.contains_key(role)
            || self.tokenizers.contains_key(role)
    }

    fn role_adapter_names(&self, role: &str) -> AuthorResult<Vec<String>> {
        self.role_adapters
            .get(role)
            .cloned()
            .ok_or_else(|| AuthorError::UnknownSlot {
                slot: role.to_owned(),
            })
    }

    fn artifact_store(&self) -> AuthorResult<Arc<Mutex<ArtifactStore>>> {
        Ok(Arc::clone(&self.lane.artifacts))
    }

    fn on_stage(&mut self, stage: &str) {
        if let Some(cb) = self.stage_cb.as_mut() {
            cb(stage);
        }
    }

    fn on_progress(&mut self, step: usize, total: usize, message: &str) {
        if let Some(cb) = self.progress_cb.as_mut() {
            cb(step, total, message);
        }
    }

    fn on_step(&mut self, step: usize, total: usize, message: &str) {
        self.session.apply_pending_live_vram_cap();
        let copied = self.session.backend().stats().weights_copied();
        let weights_mib = copied.saturating_sub(std::mem::replace(&mut self.weights_copied, copied)) >> 20;
        if weights_mib > 0 {
            tracing::info!(step, total, weights_mib, "weights were copied to the card since the last step");
        }
        if let Some(cb) = self.step_cb.as_mut().or(self.progress_cb.as_mut()) {
            cb(step, total, message);
        }
    }

    fn on_count(&mut self, done: usize, total: usize, unit: &str) {
        if let Some(cb) = self.count_cb.as_mut() {
            cb(done, total, unit);
        }
    }

    fn maybe_yield_step(&mut self, step_idx: usize, total_steps: usize) -> AuthorResult<bool> {
        if self.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        if step_idx.saturating_add(1) >= total_steps {
            return Ok(false);
        }
        let Some(gate) = self.yield_gate.as_ref().cloned() else {
            return Ok(false);
        };
        let cancel_flag = self.lane.cancel_token.local_flag();
        let yielded = gate.maybe_yield_at_step_boundary_with(
            step_idx,
            Some(cancel_flag.as_ref()),
            self.session,
            |sess| {
                // Reclaim BOTH ephemeral arenas AND pinned weights + VMM/mempool VRAM back to
                // CUDA/NVML so cross-process interactive borrowers see real freed VRAM on 24 GiB
                // GPUs while live `Request` `DeviceBuf` tensors (`tensor_store`) stay intact and
                // pinned weights re-upload cleanly from warm host RAM on resume.
                let engine = Arc::clone(sess.backend().engine());
                let used_before = engine.mem_info().map_or(0, |(u, _)| u);
                let pinned_before = sess.backend().resident_pinned_bytes();
                let arena_before = sess.backend().allocated_arena_bytes() as u64;
                sess.drain_ephemeral();
                engine.trim_vram();
                let _ = engine.flush_pending_persistent_vram();
                let used_after = engine.mem_info().map_or(0, |(u, _)| u);
                let freed = used_before
                    .saturating_sub(used_after)
                    .max(pinned_before);
                tracing::info!(
                    step_idx,
                    pinned_before_mib = pinned_before >> 20,
                    arena_before_mib = arena_before >> 20,
                    used_before_mib = used_before >> 20,
                    used_after_mib = used_after >> 20,
                    freed_mib = freed >> 20,
                    "SessionRequestHost yielded VRAM at step boundary for interactive preemption"
                );
                Ok(freed)
            },
            |_| Ok(()),
        )?;
        if self.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        Ok(yielded)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.as_ref().map(Arc::clone)
    }

    fn resume_checkpoint(&self) -> Option<Arc<[u8]>> {
        self.resume_checkpoint.as_ref().map(Arc::clone)
    }

    fn is_clean_yield_requested(&self) -> bool {
        self.yield_gate()
            .is_some_and(|gate| gate.is_clean_yield_requested())
    }

    fn preview_available(&self) -> bool {
        self.preview_sink.is_some()
    }

    fn emit_preview(&mut self, artifact: &dyn Artifact) -> AuthorResult<()> {
        let Some(sink) = self.preview_sink.as_mut() else {
            return Err(AuthorError::Unsupported {
                op: "Request::preview".into(),
                detail: "preview is not available on this host".into(),
            });
        };
        let store = self.lane.artifacts.lock().unwrap_or_else(|e| e.into_inner());
        sink(artifact, &store)
    }

    fn tap_enabled(&self) -> bool {
        self.tap_sink.is_some()
    }

    fn emit_tap(&mut self, name: &str, tensor: &HostTensor) -> AuthorResult<()> {
        if let Some(sink) = self.tap_sink.as_ref() {
            sink(name, tensor.desc(), tensor.bytes());
        }
        Ok(())
    }

    fn emit_tap_f32(&mut self, name: &str, _step: Option<usize>, shape: Vec<usize>, values: &[f32]) {
        if let Some(sink) = self.tap_sink.as_ref()
            && let Ok(ht) = HostTensor::from_f32(values, shape)
        {
            sink(name, ht.desc(), ht.bytes());
        }
    }

    fn dense_attention(&self) -> DenseAttention {
        self.dense_attention.clone()
    }

    fn inference_profile(&self) -> crate::adapter::InferenceProfile {
        self.inference_profile
    }

    fn set_output_meta(&mut self, key: &str, value: serde_json::Value) {
        self.lane.output_meta.insert(key.to_owned(), value);
    }

    fn push_warning(&mut self, warning: serde_json::Value) {
        self.lane.warnings.push(warning);
    }

    fn record_encoded_video_meta(
        &mut self,
        video_meta: BTreeMap<String, serde_json::Value>,
        output_meta: BTreeMap<String, serde_json::Value>,
        model_override: Option<String>,
        sidecars: Vec<SidecarArtifactSpec>,
    ) {
        self.lane.video_meta.extend(video_meta);
        self.lane.output_meta.extend(output_meta);
        if let Some(model) = model_override {
            self.lane.model_override = Some(model);
        }
        self.lane.sidecars.extend(sidecars);
    }

    fn resolve_attention_policy(
        &self,
        query: AttentionPolicyRequest,
    ) -> AuthorResult<crate::adapter::AttentionPolicy> {
        let arch = self.session.backend().engine().arch();
        let profile = self.inference_profile;
        let (base, req_override) = match query {
            AttentionPolicyRequest::Workload {
                workload,
                quant_lane,
                override_backend,
            } => (
                crate::adapter::AttentionPolicy::from_table_for_lane(
                    workload, profile, arch, quant_lane,
                ),
                override_backend,
            ),
            AttentionPolicyRequest::Sparse {
                schedule,
                override_backend,
            } => (
                crate::adapter::AttentionPolicy::from_sparse_schedule(
                    schedule(profile),
                    profile,
                    arch,
                ),
                override_backend,
            ),
        };
        let effective_backend = self.attention_backend.or(req_override);
        match effective_backend {
            Some(b) => base
                .with_validated_backend(b, arch)
                .map_err(AuthorError::Strassen),
            None => Ok(base),
        }
    }

    fn memory_phase(&mut self, phase: MemoryPhase) -> MemorySnapshot {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(cb) = self.memory_phase_observer.as_mut() {
            cb(phase);
        }
        // A large card of which other programs hold most is a small one (cr-800).
        let there = |host: &Self| host.session.backend().memory_there().filter(|&b| b > 0);
        let ffn_row_stripes = match phase {
            MemoryPhase::Inspect => 1,
            MemoryPhase::NeedsRam { bytes } => {
                let short = varena::live_host_shortage(bytes);
                // Chats of models that aren't on the card first: nothing that runs is slower without them.
                let chats = if short > 0 { crate::author::saved_chats::drop_saved_chats(short as usize) as u64 } else { 0 };
                let gave = if short > chats { self.session.backend().give_ram(short - chats) } else { 0 };
                tracing::info!(needed_mib = bytes >> 20, short_mib = short >> 20, chats_mib = chats >> 20, gave_mib = gave >> 20, "RAM is needed; saved chats and weights with a LoRA worked in go for what is short");
                1
            }
            MemoryPhase::MayGoInParts(yes) => {
                self.session.may_go_in_parts = yes;
                1
            }
            MemoryPhase::PreDenoise { rows, ffn_dim } => {
                let mut budget = self.session.request_spec().hw_budget;
                budget.vram_cap_bytes = [budget.vram_cap_bytes, there(self)].into_iter().flatten().min();
                crate::exec::recommend_ffn_row_stripes(&budget, rows, ffn_dim)
            }
            MemoryPhase::ReleaseEphemera => {
                self.session.drain_ephemeral_keep_pinned();
                let _ = self.session.backend().engine().trim_device_graph_mempool();
                if let Some(cb) = self.release_ephemera_cb.as_mut() {
                    cb();
                }
                1
            }
            MemoryPhase::PreDecode {
                min_free_bytes,
                aggressive,
            } => {
                if aggressive {
                    self.session.drain_ephemeral();
                } else {
                    self.session.drain_ephemeral_keep_pinned();
                }
                let _ = self.session.backend().engine().trim_device_graph_mempool();
                if let Some(cb) = self.relieve_vram_cb.as_mut() {
                    cb(min_free_bytes, aggressive);
                }
                1
            }
        };
        let eng = self.session.backend().engine();
        let cap_from_eng = Some(eng.vram_budget_bytes()).filter(|&b| b > 0);
        let cap_from_hw = self
            .session
            .request_spec()
            .hw_budget
            .vram_cap_bytes
            .filter(|&b| b > 0);
        let cap = [cap_from_eng, cap_from_hw].into_iter().flatten().min().unwrap_or(0);
        let free_vram_bytes = eng.mem_info_for_run().map_or(0, |(used, total)| {
            let ceiling = if cap > 0 {
                total.min(cap)
            } else {
                total
            };
            ceiling.saturating_sub(used)
        });
        MemorySnapshot {
            vram_budget_bytes: [Some(cap).filter(|&cap| cap > 0), there(self)].into_iter().flatten().min().unwrap_or(0),
            free_vram_bytes,
            ffn_row_stripes,
        }
    }

    fn host_resource_any(&self, key: &str) -> Option<Arc<dyn Any + Send + Sync>> {
        self.lane
            .host_resource_overrides
            .get(key)
            .or_else(|| self.host_resources.get(key))
            .cloned()
    }

    fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>> {
        if let Some(t) = self.ulysses_transport.as_deref_mut() {
            return t.ulysses_broadcast_bytes(rank0_payload);
        }
        let Some(pg) = self.session.backend().process_group().cloned() else {
            return Ok(rank0_payload.unwrap_or(&[]).to_vec());
        };
        if !pg.is_distributed() {
            return Ok(rank0_payload.unwrap_or(&[]).to_vec());
        }
        let eng = Arc::clone(self.session.backend().engine());
        pg.broadcast_host_bytes(&eng, rank0_payload, 0)
            .map_err(AuthorError::Strassen)
    }

    fn ulysses_gather_bytes_ragged(
        &mut self,
        local_payload: &[u8],
        rank_byte_counts: &[usize],
    ) -> AuthorResult<Option<Vec<u8>>> {
        if let Some(t) = self.ulysses_transport.as_deref_mut() {
            return t.ulysses_gather_bytes_ragged(local_payload, rank_byte_counts);
        }
        let Some(pg) = self.session.backend().process_group().cloned() else {
            return Ok(Some(local_payload.to_vec()));
        };
        if !pg.is_distributed() {
            return Ok(Some(local_payload.to_vec()));
        }
        let eng = Arc::clone(self.session.backend().engine());
        pg.gather_host_bytes_ragged(&eng, local_payload, rank_byte_counts, 0)
            .map_err(AuthorError::Strassen)
    }

    fn ulysses_send_bytes(&mut self, dst_rank: usize, payload: &[u8]) -> AuthorResult<()> {
        if let Some(t) = self.ulysses_transport.as_deref_mut() {
            return t.ulysses_send_bytes(dst_rank, payload);
        }
        let Some(pg) = self.session.backend().process_group().cloned() else {
            return Err(AuthorError::InvalidOp {
                op: "Distributed::send_bytes".into(),
                detail: format!("cannot send {} bytes to rank {dst_rank} without distributed ProcessGroup", payload.len()),
            });
        };
        let eng = Arc::clone(self.session.backend().engine());
        pg.p2p_send_host_bytes(&eng, dst_rank, payload)
            .map_err(AuthorError::Strassen)
    }

    fn ulysses_recv_bytes(&mut self, src_rank: usize, byte_len: usize) -> AuthorResult<Vec<u8>> {
        if let Some(t) = self.ulysses_transport.as_deref_mut() {
            return t.ulysses_recv_bytes(src_rank, byte_len);
        }
        let Some(pg) = self.session.backend().process_group().cloned() else {
            return Err(AuthorError::InvalidOp {
                op: "Distributed::recv_bytes".into(),
                detail: format!("cannot recv {byte_len} bytes from rank {src_rank} without distributed ProcessGroup"),
            });
        };
        let eng = Arc::clone(self.session.backend().engine());
        pg.p2p_recv_host_bytes(&eng, src_rank, byte_len)
            .map_err(AuthorError::Strassen)
    }
}
