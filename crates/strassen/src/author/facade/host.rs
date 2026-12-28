use std::any::Any;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use crate::author::child::{CancelToken, ChildDispatcher, ChildWaitPermit};
use crate::author::host_tensor::HostTensor;
use crate::author::llm::{
    CachedPrefixEntry, Drafted, FastGraphInput, LlmPrefixQuery, LlmRuntimeStats, LlmStatEvent,
    ModelState, TextDelta,
};
use crate::author::media::{Artifact, ArtifactStore, SidecarArtifactSpec};
use crate::author::net::{AuthorError, AuthorResult, WeightResolver};
use crate::author::noise::NoiseSpec;
use crate::author::ops::DenseAttention;
use crate::author::session::ReusableResultKey;
use crate::author::text::{EncodedHostOutput, TextEncode};
use crate::exec::GraphFingerprint;
use crate::exec::expert_slots::{ExpertFitted, Reads, SlotLayers};
use crate::exec::graph::{OpGraph, TensorDesc};
use crate::exec::kv_cache::{KvCacheConfig, KvCacheStats, KvLayerInfo, KvTier};
use crate::exec::tensor_store::SliceUndoRegion;
use crate::exec::ulysses::UlyssesRankConfig;
use crate::tokenizer::Tokenizer;
use crate::yield_gate::StepYieldGate;

use super::{HandleRecord, Tensor};

// ============================================================================
// Host Seam (`RequestHost`) & Branded `Request<'r>`
// ============================================================================

/// Decision returned by [`Request::check_yield_at_step`] at a natural step boundary (`cr-497`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldCheck {
    /// Continue executing subsequent denoising steps.
    Continue,
    /// All gang ranks agreed in lockstep to stop after this step. Rank 0 should hand over its
    /// compact step checkpoint via [`Request::finish_paused`]; followers call
    /// `finish_paused(&[], next_step, total_steps)`.
    YieldNow,
}

/// Outcome of a resumable denoising loop ([`Request::sample_resumable`] /
/// [`Request::sample_streams_resumable`], `cr-497`).
#[derive(Debug)]
pub enum SampleOutcome<'r, T> {
    /// All remaining denoising steps completed cleanly.
    Completed(T),
    /// Cooperative step-boundary pause triggered before the final step; `state_tensors` holds the
    /// live post-step committed latent(s) (and sampler state, if any) ready for checkpointing.
    Paused {
        state_tensors: Vec<Tensor<'r>>,
        next_step: usize,
        total_steps: usize,
    },
}

/// Per-request / per-lane state swapped atomically in O(1) via [`RequestPool::swap_lane`]
/// when a cooperative worker interleaves concurrent requests on one [`SessionRequestHost`].
pub struct LaneState {
    pub request_id: Option<u64>,
    pub cancel_token: CancelToken,
    pub authority_scope: Option<String>,
    pub active_stream_item: usize,
    pub artifacts: Arc<Mutex<ArtifactStore>>,
    pub text_delta_tx: Option<std::sync::mpsc::Sender<TextDelta>>,
    pub output_meta: BTreeMap<String, serde_json::Value>,
    pub video_meta: BTreeMap<String, serde_json::Value>,
    pub model_override: Option<String>,
    pub warnings: Vec<serde_json::Value>,
    pub sidecars: Vec<SidecarArtifactSpec>,
    pub slot_config_overrides: BTreeMap<String, serde_json::Value>,
    pub host_resource_overrides: BTreeMap<String, Arc<dyn Any + Send + Sync>>,
    pub llm_stats: LlmRuntimeStats,
}

impl LaneState {
    /// Construct a fresh lane state bound to `cancel_token`.
    pub fn new(cancel_token: CancelToken) -> Self {
        Self {
            request_id: None,
            cancel_token,
            authority_scope: None,
            active_stream_item: 0,
            artifacts: Arc::new(Mutex::new(ArtifactStore::new())),
            text_delta_tx: None,
            output_meta: BTreeMap::new(),
            video_meta: BTreeMap::new(),
            model_override: None,
            warnings: Vec::new(),
            sidecars: Vec::new(),
            slot_config_overrides: BTreeMap::new(),
            host_resource_overrides: BTreeMap::new(),
            llm_stats: LlmRuntimeStats::default(),
        }
    }

    /// Normalize an optional authority / project scope by trimming whitespace and collapsing
    /// empty strings to `None`.
    pub fn normalize_authority_scope(scope: Option<String>) -> Option<String> {
        scope.and_then(|s| {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        })
    }
}

impl Default for LaneState {
    fn default() -> Self {
        Self::new(CancelToken::new())
    }
}

/// Host runtime seam backing [`Request<'r>`] (NEVER exported in `strassen::prelude`).
/// Declarative workload query passed to [`Request::attention_policy`] so the host resolves the
/// exact validated [`crate::adapter::AttentionPolicy`] from its hardware `SmArch`, active
/// [`crate::adapter::InferenceProfile`], and optional explicit [`crate::adapter::AttentionBackend`]
/// override without exposing raw hardware/policy getters on [`Request`].
#[derive(Debug, Clone, Copy)]
pub enum AttentionPolicyRequest {
    /// Standard workload + quantization lane lookup (`ModelWorkload::ImageDit`, `VaeOrDecoder`, etc.).
    Workload {
        workload: crate::adapter::ModelWorkload,
        quant_lane: crate::QuantLane,
        override_backend: Option<crate::adapter::AttentionBackend>,
    },
    /// Block-sparse workload lookup parameterized by a model's profile-dependent
    /// [`crate::adapter::SparseAttentionSchedule`].
    Sparse {
        schedule:
            fn(crate::adapter::InferenceProfile) -> crate::adapter::SparseAttentionSchedule,
        override_backend: Option<crate::adapter::AttentionBackend>,
    },
}

/// High-level execution memory phase hint passed to [`Request::memory_phase`] so the host manages
/// ephemeral scratch buffers, decode headroom relief, and row-striping policy without exposing
/// raw allocator/VRAM controls to models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPhase {
    /// Inspect current budget/free VRAM snapshot without releasing buffers.
    Inspect,
    /// Entering a DiT denoise phase with `(rows, ffn_dim)` to query planner FFN row striping.
    PreDenoise { rows: usize, ffn_dim: usize },
    /// Release finished ephemeral activation arenas while preserving warm pinned weights.
    ReleaseEphemera,
    /// Preparing for (or retrying after typed OOM in) tiled VAE decode with desired headroom.
    PreDecode {
        min_free_bytes: u64,
        aggressive: bool,
    },
    /// So many bytes of RAM are needed from here on. If the machine hasn't as many, weights with a LoRA worked in go for them as far as
    /// it takes, those first that nobody has read for longest. No step reads them while the caller holds its bytes, or makes them again.
    NeedsRam { bytes: u64 },
    /// Whether steps from here on may go in parts of the picture's rows where they don't fit whole ([`crate::exec::parts`]).
    /// The caller says so for the steps that had better go so than its own smaller way, or have none.
    MayGoInParts(bool),
}

/// Host memory snapshot returned by [`Request::memory_phase`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// What Cozy may have of the card just now: its budget, or less while other programs hold more than that leaves (`0` when unbounded/CPU).
    pub vram_budget_bytes: u64,
    /// Live free GPU VRAM bytes bounded by active cap after applying the requested phase (`0` on CPU).
    pub free_vram_bytes: u64,
    /// Planner-recommended FFN row stripes (`>= 1`; computed for [`MemoryPhase::PreDenoise`], else `1`).
    pub ffn_row_stripes: usize,
}

pub(crate) trait RequestHost {
    fn request_id(&self) -> u64;
    fn is_cancelled(&self) -> bool;
    fn cancel_token(&self) -> CancelToken;
    fn next_child_id(&mut self) -> u64;
    fn child_dispatcher(&self) -> Option<&dyn ChildDispatcher>;
    fn child_wait_permit(&self) -> Option<Arc<dyn ChildWaitPermit>>;
    fn wait_permit_error(&self) -> Option<AuthorError>;
    fn ensure_device_ready(&self) -> AuthorResult<()>;
    fn default_weight_slot(&self) -> &str;
    fn ulysses_rank(&self) -> UlyssesRankConfig;
    fn weight_resolver(&self) -> &dyn WeightResolver;
    /// What the card has beside the tensors there are and a run of `graph` with all it needs, if everything else leaves.
    fn most_beside(&self, graph: &OpGraph) -> AuthorResult<u64>;
    /// Whether a run of `graph` has room beside the tensors there are, whole or in pieces.
    fn fits(&self, graph: &OpGraph) -> AuthorResult<bool>;
    fn run_graph_handles(
        &mut self,
        graph: &OpGraph,
        input_handles: &[u64],
    ) -> AuthorResult<Vec<HandleRecord>>;
    /// Wait for previously enqueued device compute work (such as an async CUDA Graph replay)
    /// to complete before releasing per-step ephemerals, committing state, or emitting
    /// `on_progress`. No-op on CPU hosts.
    fn sync_compute(&mut self) -> AuthorResult<()>;
    /// Whether a tensor lies on the GPU, where kernels can read it.
    fn is_on_card(&self, handle_id: u64) -> bool;
    fn is_cuda_host(&self) -> bool;
    fn supports_device_argmax(&self) -> bool;
    /// Whether nobody else holds the handle's tensor, or [`Self::write_behind`] let its chat write there.
    fn is_handle_own(&self, handle_id: u64) -> bool;
    /// Asks to write the rows of the tokens from `from` on where they are, though saved chats have those before. Not if they
    /// have left the card: they're copied there instead.
    fn write_behind(&mut self, handle_id: u64, from: usize);
    /// Whether no other handle has this one's tensor. A cache may still keep it, but can do without the card.
    fn is_only_handle(&self, handle_id: u64) -> bool;
    fn is_handle_cuda_resident(&self, handle_id: u64) -> bool;
    /// What a round of drafts costs in undrafted steps, with a draft head's room beside the last step's weights and state,
    /// if it's `on_card` while nothing is copied. `None` if that can't pay.
    fn drafting_cost(&self, on_card: f64) -> Option<f64>;
    /// Whether the last step that [`Self::run_lm_graph`] refused for its weights' sake might fit by now.
    fn may_have_room_now(&self) -> bool;
    /// Whether the state of all running chats stayed on the device beside the last step of a language model.
    fn running_chats_fit(&self) -> bool;
    /// What one model and its conversation could have of the card at most, whatever holds it now.
    /// `None`: this host has none.
    fn model_ceiling_bytes(&self) -> Option<u64>;
    /// What a run of `graph` takes of the card beside its inputs: with every weight it reads there and
    /// those of the model's draft `head`, but only the fewest experts if `ram` bytes can hold the
    /// others, and with as few weights at a time as it can run with. Last, the first with RAM for all
    /// of the others.
    fn step_bytes(&self, graph: &OpGraph, head: Option<&OpGraph>, ram: u64) -> AuthorResult<[u64; 3]>;
    /// The RAM that a mixture's experts can have now.
    fn most_ram_for_experts(&self) -> u64;
    /// How many tokens a conversation can have here, by the model that reads it: worked out once.
    fn lm_rooms(&mut self) -> Option<&mut HashMap<crate::author::llm::LmRoomKey, (usize, bool)>>;
    /// Returns `true` when `handle_id` has been spilled off-device to host RAM (on CUDA hosts,
    /// `!self.is_handle_cuda_resident(handle_id)`; on CPU hosts, `false` unless simulated).
    fn is_handle_host_spilled(&self, handle_id: u64) -> bool;
    /// Brings values back that had to leave the device, if there's room for all of these beside a language model's step.
    /// Each gets addresses for so many bytes.
    fn bring_back(&mut self, state: &[(u64, u64)]) -> AuthorResult<()>;
    /// If the device has no room for more state of the chat that keeps these, other chats' leaves before them.
    fn leave_last(&mut self, state: &[u64]);
    /// Runs one step of a language model: `graph.outputs[0]` comes back to the host if
    /// `first_to_host`, the rest stay on the device. `next` is how many tokens the step after it reads, and `ends_prompt`
    /// whether a prompt ends with this one or the next.
    fn run_lm_graph(
        &mut self,
        graph: &OpGraph,
        inputs: &[FastGraphInput<'_>],
        first_to_host: bool,
        ends_prompt: bool,
        allow_graph_capture: bool,
        next: Option<usize>,
        drafted: Drafted<'_>,
    ) -> AuthorResult<(Vec<u8>, Vec<HandleRecord>)>;
    /// Explicit authority / project scope isolating cross-request reusable KV prefixes.
    fn authority_scope(&self) -> Option<&str>;
    /// Current logical output item index (`0` for single output, `0..N` for prompt batches).
    fn active_stream_item(&self) -> usize;
    fn set_active_stream_item(&mut self, item: usize);
    /// Atomically swap all per-lane state (`request_id`, `cancel_token`, `authority_scope`,
    /// `active_stream_item`, `artifacts`, `text_delta_tx`, `output_meta`, per-lane slot-config
    /// and host-resource overrides, and `llm_stats`) in O(1) without cloning.
    fn swap_lane(&mut self, lane: &mut LaneState);
    fn forget_llm_prefix_scope(&mut self, project: &str) -> usize;
    /// Attach or clear a shared [`crate::yield_gate::LiveVramCapController`] (`cr-721` Phase 3).
    fn set_vram_cap_controller(
        &mut self,
        _controller: Option<Arc<crate::yield_gate::LiveVramCapController>>,
    ) {
    }
    /// Apply any pending live VRAM cap transition at a safe step boundary (`cr-721` Phase 3).
    fn apply_pending_live_vram_cap(&mut self) -> bool {
        false
    }
    /// Immediately apply a live VRAM cap transition (`cr-721` Phase 3), returning
    /// `(actual_vram_bytes, invalidated_graphs)`.
    fn apply_live_vram_cap(&mut self, _cap_bytes: Option<u64>) -> (u64, u64) {
        (0, 0)
    }
    /// Snapshot `(pinned_bytes_uploaded_total, pinned_weights_evicted_total, resident_pinned_bytes,
    /// cuda_graph_captures, cuda_graph_replays)` from the underlying execution backend.
    fn backend_residency_counters(&self) -> (u64, u64, u64, u64, u64);
    /// Which mixtures of the language model in `slot` keep only some experts on the card, and how many; `None` for all.
    fn expert_slots(&self, slot: &str) -> Option<SlotLayers>;
    /// What the expert slots were chosen for, asked before each step with what it `reads`.
    fn expert_fit(&mut self, step: GraphFingerprint, reads: Reads) -> ExpertFitted;
    /// Chooses the expert slots anew if `steps`, each with whether it is the draft head's, and `more` bytes of state don't
    /// fit beside them. True if they changed.
    fn fit_experts(&mut self, steps: &[(&OpGraph, bool)], more: u64) -> AuthorResult<bool>;
    /// Fewer expert slots, if a step failed with `err` for want of memory. False if there can't be fewer.
    fn fewer_expert_slots(&mut self, err: &AuthorError) -> bool;
    fn lookup_recorded_lm_graph(
        &self,
        key: &crate::author::llm::LmBucketKey,
    ) -> Option<Arc<crate::author::llm::RecordedLmGraph>>;
    fn insert_recorded_lm_graph(
        &mut self,
        key: crate::author::llm::LmBucketKey,
        graph: Arc<crate::author::llm::RecordedLmGraph>,
    );
    /// Zero-allocation warm CUDA Graph single-token decode fast path (`cr-445`), for steps that write
    /// every kept value in place.
    fn try_replay_warm_decode_graph(
        &mut self,
        fingerprint: GraphFingerprint,
        host_inputs: &[&[u8]],
        direct_handles: &[u64],
    ) -> AuthorResult<Option<Vec<u8>>>;
    /// Live streaming delta hook invoked immediately as each committed [`TextDelta`] is produced.
    fn emit_text_delta(&mut self, delta: &TextDelta);
    /// Returns `true` when a stateful host-supplied logit filter (e.g. `llguidance` JSON-Schema
    /// grammar) is installed, forcing lockstep full-vocab host logits rather than speculative
    /// verification or on-device greedy argmax.
    fn has_logit_filter(&self) -> bool;
    /// Optional host-supplied logit mask (e.g. token-level `llguidance` JSON-Schema grammar).
    fn apply_logit_filter(&mut self, logits: &mut [f32]) -> AuthorResult<()>;
    /// Advance optional host-supplied logit filter state after a token is committed.
    fn on_token_committed(&mut self, token_id: u32) -> AuthorResult<()>;
    /// Optional host fault-injection hook for proving atomic speculative rollback before
    /// publication/callbacks (`cr-445` / Codex P4.3).
    fn maybe_inject_speculative_repair_fault(&mut self, stage: &str) -> AuthorResult<()>;
    /// Optional host telemetry recording draft proposals and first-proposal logits for direct
    /// shifted-target oracle verification (`cr-445` / Codex P4.4).
    fn record_draft_proposal(
        &mut self,
        round: usize,
        proposals: &[u32],
        first_logits: Option<Vec<f32>>,
    );
    /// Whether the host requested capturing draft proposal logits (used by oracle parity tests).
    fn should_capture_draft_proposals(&self) -> bool;
    fn import_host_tensor(&mut self, tensor: HostTensor) -> AuthorResult<HandleRecord>;
    fn readback_handle(&mut self, handle_id: u64) -> AuthorResult<HostTensor>;
    fn release_handle(&mut self, handle_id: u64);
    fn create_noise(&mut self, spec: &NoiseSpec) -> AuthorResult<HandleRecord>;
    fn create_zeros(&mut self, desc: TensorDesc) -> AuthorResult<HandleRecord>;
    /// Zeros that [`Self::grow_handle`] can make `reserve` bytes long.
    fn create_zeros_to_grow(&mut self, desc: TensorDesc, reserve: u64) -> AuthorResult<HandleRecord>;
    /// `handle_id`'s tensor with more rows along `axis`, zeros, and nothing copied. That handle is
    /// gone then. `None` if it has to be a new tensor.
    fn grow_handle(
        &mut self,
        handle_id: u64,
        desc: &TensorDesc,
        axis: usize,
    ) -> AuthorResult<Option<HandleRecord>>;
    fn create_scalar_f32(&mut self, value: f32) -> AuthorResult<HandleRecord>;
    fn create_scalar_i64(&mut self, value: i64) -> AuthorResult<HandleRecord>;
    fn create_state(&mut self, initial_handle: u64) -> AuthorResult<(u64, u64, TensorDesc)>;
    fn state_handle(&self, state_id: u64, expected_version: u64) -> AuthorResult<u64>;
    fn commit_state_group(
        &mut self,
        updates: &[(u64, u64, u64)],
        optional_output: Option<u64>,
    ) -> AuthorResult<Vec<u64>>;
    fn abort_state_group(&mut self, state_ids: &[u64], tentative_handles: &[u64]);
    fn drop_state(&mut self, state_id: u64);
    fn in_place_write_slice(
        &mut self,
        state_id: u64,
        expected_version: u64,
        update_handle: u64,
        axis_starts: &[usize],
    ) -> AuthorResult<Option<SliceUndoRegion>>;
    fn restore_undo_region(&mut self, undo: SliceUndoRegion) -> AuthorResult<()>;
    fn write_slice_unpublished(
        &mut self,
        dst_handle: u64,
        src_handle: u64,
        axis_starts: &[usize],
        max_unaliased_refs: usize,
    ) -> AuthorResult<()>;
    fn copy_device_bytes(
        &mut self,
        dst_handle: u64,
        dst_offset: usize,
        src_handle: u64,
        src_offset: usize,
        len_bytes: usize,
    ) -> AuthorResult<()>;
    fn reclaim_dropped_handles(&mut self);
    fn drop_queue(&self) -> Arc<Mutex<Vec<u64>>>;
    fn state_drop_queue(&self) -> Arc<Mutex<Vec<u64>>>;
    fn kv_drop_queue(&self) -> Arc<Mutex<Vec<u64>>>;
    fn create_kv_cache(&mut self, cfg: KvCacheConfig) -> AuthorResult<u64>;
    fn kv_cache_write_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
        k_handle: u64,
        v_handle: u64,
    ) -> AuthorResult<KvTier>;
    fn kv_cache_append_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
        k_handle: u64,
        v_handle: u64,
        seq_axis: usize,
    ) -> AuthorResult<KvTier>;
    fn kv_cache_prefetch_layer(&mut self, cache_id: u64, layer: usize) -> AuthorResult<()>;
    fn kv_cache_read_layer(
        &mut self,
        cache_id: u64,
        layer: usize,
    ) -> AuthorResult<(HandleRecord, HandleRecord)>;
    fn kv_cache_clear_layer(&mut self, cache_id: u64, layer: usize) -> AuthorResult<()>;
    fn kv_cache_clear(&mut self, cache_id: u64) -> AuthorResult<()>;
    fn kv_cache_layer_info(
        &self,
        cache_id: u64,
        layer: usize,
    ) -> AuthorResult<Option<KvLayerInfo>>;
    fn kv_cache_stats(&self, cache_id: u64) -> AuthorResult<KvCacheStats>;
    fn destroy_kv_cache(&mut self, cache_id: u64);
    fn reusable_weight_context(&mut self) -> (u64, u64, [u8; 32]);
    fn lookup_reusable_handles(
        &mut self,
        key: &ReusableResultKey,
    ) -> AuthorResult<Option<Vec<HandleRecord>>>;
    fn reusable_commit_queue(&self) -> Option<Arc<Mutex<Vec<(ReusableResultKey, Vec<u64>)>>>>;
    fn flush_reusable_commits(&mut self);
    fn encode_text_role(
        &mut self,
        role: &str,
        spec: &TextEncode<'_>,
    ) -> AuthorResult<EncodedHostOutput>;
    fn encode_texts_role(
        &mut self,
        role: &str,
        specs: &[TextEncode<'_>],
    ) -> AuthorResult<Vec<EncodedHostOutput>>;
    fn slot_config_json(&self, role: &str) -> AuthorResult<serde_json::Value>;
    fn slot_configs_map(&self) -> Option<Cow<'_, BTreeMap<String, serde_json::Value>>>;
    fn has_text_encoder_role(&self, role: &str) -> bool;
    fn weights_revision(&self) -> (u64, u64);
    fn llm_prefix_lookup(
        &mut self,
        query: &LlmPrefixQuery,
    ) -> AuthorResult<Option<(usize, ModelState<HandleRecord>)>>;
    /// Says that a message which went on from a saved prefix will be saved at `end` tokens itself. As long as somebody has the
    /// result, the prefixes before that are the first to go where RAM is short, once the message no longer reads them.
    fn llm_prefix_saved_at(&mut self, message: LlmPrefixQuery, end: usize) -> Arc<()>;
    fn llm_prefix_store(
        &mut self,
        prefixes: Vec<(CachedPrefixEntry, ModelState<u64>)>,
    ) -> AuthorResult<()>;
    fn record_llm_stat(&mut self, event: LlmStatEvent);
    fn should_capture_prefill_logits(&self) -> bool;
    fn record_prefill_logits(&mut self, logits: Vec<f32>);
    fn slot_tokenizer(&self, role: &str) -> AuthorResult<Tokenizer>;
    fn has_role(&self, role: &str) -> bool;
    fn role_adapter_names(&self, role: &str) -> AuthorResult<Vec<String>>;
    fn artifact_store(&self) -> AuthorResult<Arc<Mutex<ArtifactStore>>>;
    fn on_stage(&mut self, stage: &str);
    fn on_progress(&mut self, step: usize, total: usize, message: &str);
    /// A step of a loop that can pause after it: the only steps a machine's scheduler counts, so the loop says it, not its author.
    fn on_step(&mut self, step: usize, total: usize, message: &str);
    /// See [`Request::count`].
    fn on_count(&mut self, done: usize, total: usize, unit: &str);
    fn maybe_yield_step(&mut self, step_idx: usize, total_steps: usize) -> AuthorResult<bool>;
    fn yield_gate(&self) -> Option<Arc<StepYieldGate>>;
    /// Optional host checkpoint bytes loaded from `Invoke.resume_checkpoint` (`cr-497`).
    fn resume_checkpoint(&self) -> Option<Arc<[u8]>>;
    /// Lock-free check whether a clean step-boundary pause was requested (`cr-497`).
    fn is_clean_yield_requested(&self) -> bool;
    fn preview_available(&self) -> bool;
    fn emit_preview(&mut self, artifact: &dyn Artifact) -> AuthorResult<()>;
    fn tap_enabled(&self) -> bool;
    fn emit_tap(&mut self, name: &str, tensor: &HostTensor) -> AuthorResult<()>;
    fn dense_attention(&self) -> DenseAttention;
    fn inference_profile(&self) -> crate::adapter::InferenceProfile;
    fn set_output_meta(&mut self, key: &str, value: serde_json::Value);
    fn push_warning(&mut self, warning: serde_json::Value);
    fn record_encoded_video_meta(
        &mut self,
        video_meta: BTreeMap<String, serde_json::Value>,
        output_meta: BTreeMap<String, serde_json::Value>,
        model_override: Option<String>,
        sidecars: Vec<SidecarArtifactSpec>,
    );
    fn emit_tap_f32(&mut self, name: &str, step: Option<usize>, shape: Vec<usize>, values: &[f32]);
    fn resolve_attention_policy(
        &self,
        query: AttentionPolicyRequest,
    ) -> AuthorResult<crate::adapter::AttentionPolicy>;
    fn memory_phase(&mut self, phase: MemoryPhase) -> MemorySnapshot;
    fn host_resource_any(&self, key: &str) -> Option<Arc<dyn Any + Send + Sync>>;
    fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>>;
    fn ulysses_gather_bytes_ragged(
        &mut self,
        local_payload: &[u8],
        rank_byte_counts: &[usize],
    ) -> AuthorResult<Option<Vec<u8>>>;
    fn ulysses_send_bytes(&mut self, dst_rank: usize, payload: &[u8]) -> AuthorResult<()>;
    fn ulysses_recv_bytes(&mut self, src_rank: usize, byte_len: usize) -> AuthorResult<Vec<u8>>;
}


/// Pluggable rank & host-byte collective transport attached to
/// [`SessionRequestHost::with_ulysses_transport`] (defaults to the underlying
/// `AuthorSession`'s `ProcessGroup` when unset).
pub trait UlyssesTransport {
    fn ulysses_rank(&self) -> UlyssesRankConfig;

    fn ulysses_broadcast_bytes(&mut self, rank0_payload: Option<&[u8]>) -> AuthorResult<Vec<u8>>;

    fn ulysses_gather_bytes_ragged(
        &mut self,
        local_payload: &[u8],
        rank_byte_counts: &[usize],
    ) -> AuthorResult<Option<Vec<u8>>> {
        if !self.ulysses_rank().is_distributed() {
            return Ok(Some(local_payload.to_vec()));
        }
        let _ = rank_byte_counts;
        Err(AuthorError::InvalidOp {
            op: "Distributed::gather_bytes_ragged".into(),
            detail: "ragged gather is not implemented on this UlyssesTransport".into(),
        })
    }

    fn ulysses_send_bytes(&mut self, dst_rank: usize, payload: &[u8]) -> AuthorResult<()> {
        Err(AuthorError::InvalidOp {
            op: "Distributed::send_bytes".into(),
            detail: format!(
                "point-to-point send to rank {dst_rank} ({} bytes) requires a distributed transport",
                payload.len()
            ),
        })
    }

    fn ulysses_recv_bytes(&mut self, src_rank: usize, byte_len: usize) -> AuthorResult<Vec<u8>> {
        Err(AuthorError::InvalidOp {
            op: "Distributed::recv_bytes".into(),
            detail: format!(
                "point-to-point recv from rank {src_rank} ({byte_len} bytes) requires a distributed transport"
            ),
        })
    }
}

/// Host-side per-step logit filter & state machine (e.g. `llguidance` constrained JSON Schema
/// decoding) attached to [`SessionRequestHost::with_logit_filter`] without coupling `strassen`
/// to external grammar crates (`cr-445`). It runs before the request's own [`Grammar`](crate::author::llm::Grammar), which picks
/// from what it leaves.
pub trait LlmLogitFilter {
    fn mask_logits(&mut self, logits: &mut [f32]) -> AuthorResult<()>;
    fn commit_token(&mut self, token_id: u32) -> AuthorResult<()>;
}
