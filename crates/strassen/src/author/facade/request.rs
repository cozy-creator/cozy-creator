use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use serde::de::DeserializeOwned;

use crate::author::child::{CancelToken, Child, Operation, spawn_via_dispatcher};
use crate::author::host_tensor::HostTensor;
use crate::author::kv_cache::{KvCache, KvCacheNeeds, KvResidencyPolicy};
use crate::author::llm::{
    Chat, GenerateOptions, Generating, Lm, Session, Tokens, execute_encode_text,
    render_chat_template, start_generate,
};
use crate::author::media::{
    Artifact, EncodedVideoOutput, HostImage, HostMedia, Image, ImageEncode, Video,
    host_tensor_to_image,
};
use crate::author::needs::{AdapterSet, SlotConfig, TokenizeOpts};
use crate::author::net::{AuthorError, AuthorResult, Index, Value};
use crate::author::noise::NoiseSpec;
use crate::author::ops::{DenseAttention, Ops};
use crate::author::pending::{Pending, block_on};
use crate::author::sampler::ResolvedDynamicInput;
use crate::author::session::ReusableResultKey;
use crate::author::text::{Encoded, EncodedHostOutput, TextEncode, TokenKind};
use crate::author::tile::{Region, TilePlan, tile_inv_weight_sum_nd_f32, tile_window_nd_f32};
use crate::exec::graph::{DType, OpGraph, OpKind, TensorDesc, ValId};
use crate::exec::kv_cache::KvCacheConfig;
use crate::tokenizer::{EncodeOptions, Tokenizer};
use crate::yield_gate::StepYieldGate;

use super::bindings::__bindings_private::{BindContext, BoundInput};
use super::state::{
    lineage_for_compute_output, lineage_for_host_tensor, lineage_for_scalar_f32,
    lineage_for_scalar_i64, lineage_for_tokens_i32, lineage_for_zeros,
};
use super::{
    AttentionPolicyRequest, Bindings, Brand, Distributed, HandleRecord, LaneState, MemoryPhase,
    MemorySnapshot, NEXT_REQUEST_NONCE, PREPARED_STATE_RESOURCE_KEY, RequestHost, RoomBeside,
    SessionRequestHost, SharedHost, Tensor, YieldCheck,
};

/// Host-supplied lifetime-branded request capability (`cr-434` §4, `API-REVISION.md` A4–A19).
///
/// Ordinary model code receives `&mut Request<'_>` and NEVER constructs a session or accesses
/// `Engine`, `CudaExecBackend`, or `HardwareBudget`.
pub struct Request<'r> {
    pub(super) host: SharedHost<'r>,
    pub(super) request_id: u64,
    pub(super) request_nonce: u64,
    pub(super) drop_queue: Arc<Mutex<Vec<u64>>>,
    pub(super) state_drop_queue: Arc<Mutex<Vec<u64>>>,
    pub(super) resume_checkpoint: Option<Arc<[u8]>>,
    pub(super) _brand: Brand<'r>,
}

/// Cooperative single-worker request pool sharing ONE [`SessionRequestHost`] (`AuthorSession`,
/// pinned weight table, shared VRAM budget, and `LlmPrefixCache`) across multiple concurrently
/// polled [`Request<'r>`] entrypoint tasks with ZERO `unsafe` and ZERO request-wide mutex.
pub struct RequestPool<'r> {
    host: SharedHost<'r>,
}

impl<'r> RequestPool<'r> {
    /// Mint a fresh lifetime-branded [`Request<'r>`] bound to this worker's shared host with a
    /// unique `request_nonce`.
    pub fn mint_request(&self, request_id: u64) -> Request<'r> {
        let request_nonce = NEXT_REQUEST_NONCE.fetch_add(1, Ordering::Relaxed);
        let (drop_queue, state_drop_queue, resume_checkpoint) = {
            let h = self.host.borrow();
            (h.drop_queue(), h.state_drop_queue(), h.resume_checkpoint())
        };
        Request {
            host: Rc::clone(&self.host),
            request_id,
            request_nonce,
            drop_queue,
            state_drop_queue,
            resume_checkpoint,
            _brand: PhantomData,
        }
    }

    /// Atomically swap all per-lane state with the shared host in O(1) without cloning.
    pub fn swap_lane(&self, lane: &mut LaneState) {
        self.host.borrow_mut().swap_lane(lane);
    }

    /// Snapshot `(pinned_bytes_uploaded_total, pinned_weights_evicted_total,
    /// resident_pinned_bytes, cuda_graph_captures, cuda_graph_replays)` from the host backend.
    pub fn backend_residency_counters(&self) -> (u64, u64, u64, u64, u64) {
        self.host.borrow().backend_residency_counters()
    }

    /// Whether the state of all running chats stayed on the device beside the last LM step.
    pub fn running_chats_fit(&self) -> bool {
        self.host.borrow().running_chats_fit()
    }

    /// Evict cached reusable LLM prefixes (and matching queued commits) scoped to `project`.
    pub fn forget_llm_prefix_scope(&self, project: &str) -> usize {
        self.host.borrow_mut().forget_llm_prefix_scope(project)
    }

    /// Drain queued dropped tensors, states, and KV caches after flushing pending reusable commits.
    pub fn reclaim_dropped_handles(&self) {
        self.host.borrow_mut().reclaim_dropped_handles();
    }
}

/// Run a cooperative worker-driven multi-request loop sharing ONE [`SessionRequestHost`] across
/// concurrently interleaved [`Request<'r>`] tasks (`DESIGN.md` / `LLM-REVIEW.md`).
pub fn with_request_pool<'h, 'a, R, F>(host: &'h mut SessionRequestHost<'a>, f: F) -> R
where
    F: for<'r> FnOnce(&RequestPool<'r>) -> R,
{
    let host: &'h mut (dyn RequestHost + 'h) = host;
    let pool = RequestPool {
        host: Rc::new(RefCell::new(host)),
    };
    let out = f(&pool);
    pool.host.borrow_mut().flush_reusable_commits();
    out
}

/// Canonical higher-ranked host constructor binding a [`SessionRequestHost`] to a fresh generative
/// [`Request<'r>`] brand (`review-5400-author.md` S12 — NEVER exported in `strassen::prelude`).
pub fn with_request<'h, 'a, R, F>(host: &'h mut SessionRequestHost<'a>, f: F) -> R
where
    F: for<'r> FnOnce(&mut Request<'r>) -> R,
{
    let host: &'h mut (dyn RequestHost + 'h) = host;
    let request_id = host.request_id();
    let request_nonce = NEXT_REQUEST_NONCE.fetch_add(1, Ordering::Relaxed);
    let drop_queue = host.drop_queue();
    let state_drop_queue = host.state_drop_queue();
    let resume_checkpoint = host.resume_checkpoint();
    let mut req = Request {
        host: Rc::new(RefCell::new(host)),
        request_id,
        request_nonce,
        drop_queue,
        state_drop_queue,
        resume_checkpoint,
        _brand: PhantomData,
    };
    let out = f(&mut req);
    req.host.borrow_mut().flush_reusable_commits();
    out
}



/// A one-call opt-in to cross-request lookup and publication (`cr-442`).
///
/// Selecting reuse before submission keeps independent `compute`/`compute_many` stages eager
/// and guarantees unmarked calls (including native `encode_text`) never hit or publish shared
/// cross-request cache entries.
#[must_use]
pub struct Reusable<'a, 'r>(&'a mut Request<'r>);

impl<'r> Reusable<'_, 'r> {
    pub fn compute<I, F>(self, inputs: &I, f: F) -> Pending<'r, Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.0.submit_one(inputs, f, true)
    }

    pub fn compute_many<I, F>(self, inputs: &I, f: F) -> Pending<'r, Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        Pending::ready(self.0.submit_many("Request::compute_many", inputs, f, true))
    }

    pub fn encode_text(self, role: &str, spec: &TextEncode<'_>) -> Pending<'r, Encoded<'r>> {
        self.0.submit_text(role, spec, true)
    }
}

impl<'r> Request<'r> {
    /// Enable engine-owned cross-request result lookup & publication for ONE operation before
    /// submitting it (`cr-442`).
    pub fn reusable(&mut self) -> Reusable<'_, 'r> {
        Reusable(self)
    }
    #[inline]
    pub(crate) fn wrap_tensor_raw(
        request_id: u64,
        request_nonce: u64,
        drop_queue: &Arc<Mutex<Vec<u64>>>,
        rec: HandleRecord,
        lineage_digest: Option<[u8; 32]>,
    ) -> Tensor<'r> {
        Tensor::from_handle_record(
            rec,
            request_id,
            request_nonce,
            Arc::clone(drop_queue),
            lineage_digest,
        )
    }

    #[inline]
    pub(super) fn wrap_tensor(&self, rec: HandleRecord, lineage_digest: Option<[u8; 32]>) -> Tensor<'r> {
        Self::wrap_tensor_raw(
            self.request_id,
            self.request_nonce,
            &self.drop_queue,
            rec,
            lineage_digest,
        )
    }

    pub(super) fn check_tensor(&self, op: &str, t: &Tensor<'r>) -> AuthorResult<()> {
        if t.request_nonce() != self.request_nonce || t.request_id() != self.request_id {
            return Err(AuthorError::InvalidOp {
                op: op.into(),
                detail: "tensor handle belongs to a different request".into(),
            });
        }
        Ok(())
    }

    pub(super) fn collect_bound_inputs<I: Bindings<'r>>(
        &self,
        op: &str,
        inputs: &I,
    ) -> AuthorResult<Vec<BoundInput<'r>>> {
        let mut items = Vec::new();
        inputs.collect_inputs(&mut items);
        for item in &items {
            if let BoundInput::Tensor(t) = item {
                self.check_tensor(op, t)?;
            }
        }
        Ok(items)
    }

    pub(super) fn collect_owned_tensors<S: Bindings<'r>>(
        &self,
        op: &str,
        state_val: &S,
    ) -> AuthorResult<Vec<Tensor<'r>>> {
        let items = self.collect_bound_inputs(op, state_val)?;
        let mut tensors = Vec::with_capacity(items.len());
        for item in items {
            match item {
                BoundInput::Tensor(t) => tensors.push(t),
                BoundInput::ScalarF32(_) | BoundInput::ScalarI64(_) | BoundInput::TokensI32(_) => {
                    return Err(AuthorError::InvalidOp {
                        op: op.into(),
                        detail: "State requires owned Tensor bindings, not scalar or token data"
                            .into(),
                    });
                }
            }
        }
        Ok(tensors)
    }

    fn import_encoded_host_output(
        &mut self,
        output: EncodedHostOutput,
    ) -> AuthorResult<Encoded<'r>> {
        let cond_digest = output.meta.conditioning_digest;
        let hidden_lin = lineage_for_host_tensor(
            "encoded.hidden",
            &output.hidden,
            Some(cond_digest.as_slice()),
        );
        let hidden_rec = self.host.borrow_mut().import_host_tensor(output.hidden)?;
        let hidden = self.wrap_tensor(hidden_rec, Some(hidden_lin));
        let mut layers = Vec::with_capacity(output.layers.len());
        for (idx, layer) in output.layers.into_iter().enumerate() {
            let tag = format!("encoded.layer.{idx}");
            let layer_lin =
                lineage_for_host_tensor(&tag, &layer, Some(cond_digest.as_slice()));
            let layer_rec = self.host.borrow_mut().import_host_tensor(layer)?;
            layers.push(self.wrap_tensor(layer_rec, Some(layer_lin)));
        }
        let mask = match output.mask {
            Some(m) => {
                let lin = lineage_for_host_tensor(
                    "encoded.mask",
                    &m,
                    Some(cond_digest.as_slice()),
                );
                let rec = self.host.borrow_mut().import_host_tensor(m)?;
                Some(self.wrap_tensor(rec, Some(lin)))
            }
            None => None,
        };
        let pooled = match output.pooled {
            Some(p) => {
                let lin = lineage_for_host_tensor(
                    "encoded.pooled",
                    &p,
                    Some(cond_digest.as_slice()),
                );
                let rec = self.host.borrow_mut().import_host_tensor(p)?;
                Some(self.wrap_tensor(rec, Some(lin)))
            }
            None => None,
        };
        Ok(Encoded {
            hidden,
            layers,
            mask,
            pooled,
            meta: output.meta,
        })
    }

    pub(super) fn bound_input_desc(item: &BoundInput<'r>) -> TensorDesc {
        match item {
            BoundInput::Tensor(t) => t.desc().clone(),
            BoundInput::ScalarF32(_) => TensorDesc::contiguous(Vec::new(), DType::F32),
            BoundInput::ScalarI64(_) => TensorDesc::contiguous(Vec::new(), DType::I64),
            BoundInput::TokensI32(ids) => TensorDesc::contiguous(vec![ids.len()], DType::I32),
        }
    }

    pub(super) fn materialize_bound_handles(
        &mut self,
        items: &[BoundInput<'r>],
    ) -> AuthorResult<(Vec<u64>, Vec<u64>)> {
        materialize_bound_handles_raw(&self.host, items)
    }

    pub(super) fn materialize_dynamic_inputs(
        &mut self,
        dynamic: &[ResolvedDynamicInput],
        handles: &mut Vec<u64>,
        ephemeral: &mut Vec<u64>,
    ) -> AuthorResult<()> {
        materialize_dynamic_inputs_raw(&self.host, dynamic, handles, ephemeral)
    }

    pub(super) fn release_ephemeral(&mut self, ephemeral: &[u64]) {
        release_ephemeral_raw(&self.host, ephemeral);
    }

    /// Request-scoped dense attention for the recorded network.
    #[inline]
    pub fn dense_attention(&self) -> DenseAttention {
        self.host.borrow().dense_attention()
    }

    /// Active [`crate::adapter::InferenceProfile`] (`Exact`, `Quality`, `Fast`, `Aggressive`)
    /// configured on this request.
    #[inline]
    pub fn inference_profile(&self) -> crate::adapter::InferenceProfile {
        self.host.borrow().inference_profile()
    }

    /// Wait for previously enqueued device compute work (such as async CUDA Graph replays) to
    /// complete before measuring elapsed stage time, emitting step progress, or checking
    /// step-boundary pause/yield gates (`cr-497`, `cr-612`). No-op on CPU hosts.
    pub fn sync_compute(&mut self) -> AuthorResult<()> {
        self.check_cancelled()?;
        self.host.borrow_mut().sync_compute()
    }

    /// Query the encoded device byte footprint of weight `key` in `slot` (or the request's
    /// default weight slot when `slot` is `None`), returning `None` if absent.
    pub fn weight_bytes(&self, slot: Option<&str>, key: &str) -> Option<u64> {
        let h = self.host.borrow();
        let resolved_slot = slot.unwrap_or_else(|| h.default_weight_slot());
        h.weight_resolver()
            .resolve(resolved_slot, key)
            .ok()
            .map(|meta| meta.bytes)
    }

    /// Attach structured JSON output metadata to the active request receipt.
    pub fn set_output_meta(&mut self, key: impl AsRef<str>, value: serde_json::Value) {
        self.host.borrow_mut().set_output_meta(key.as_ref(), value);
    }

    /// Tells the person, in the run's record, what went otherwise than asked with `field`. The run goes on.
    pub fn warn(&mut self, field: &str, reason: impl Into<String>) {
        self.host.borrow_mut().push_warning(serde_json::json!({
            "field": field, "kind": "warn", "requested": "", "applied": "", "reason": reason.into(), "source": "handler",
        }));
    }

    /// Emit a complete pre-encoded container video (bytes, video/output receipt metadata, optional
    /// model override, and companion sidecars) in one atomic host call.
    pub fn emit_encoded_video(&mut self, output: EncodedVideoOutput) -> AuthorResult<Video> {
        self.check_cancelled()?;
        let video = {
            let store_arc = self.host.borrow().artifact_store()?;
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_encoded_video(
                output.bytes,
                output.media_type,
                output.width,
                output.height,
                output.fps,
                output.frame_count,
                output.has_audio,
            )?
        };
        self.host.borrow_mut().record_encoded_video_meta(
            output.video_meta,
            output.output_meta,
            output.model_override,
            output.sidecars,
        );
        Ok(video)
    }

    /// Stage an in-memory multimodal host reference (`HostImage`, RGB8 video frames, or audio
    /// placeholder) into the host artifact store for [`Self::encode_text`].
    pub fn stage_media(&mut self, media: HostMedia) -> AuthorResult<crate::author::Media> {
        self.check_cancelled()?;
        let store_arc = self.host.borrow().artifact_store()?;
        let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
        match media {
            HostMedia::Image(img) => store.register_raw_image(img).map(crate::author::Media::Image),
            HostMedia::VideoRgb8 {
                width,
                height,
                source_fps,
                sample_fps,
                frames,
                frame_times,
                has_audio,
            } => {
                let video = store.register_video_rgb8_frames(
                    width, height, source_fps, frames, has_audio,
                )?;
                Ok(crate::author::Media::Video {
                    video,
                    fps: sample_fps,
                    frame_times,
                })
            }
            HostMedia::AudioPlaceholder {
                sample_rate,
                channels,
            } => store
                .register_audio_placeholder(sample_rate, channels)
                .map(crate::author::Media::Audio),
        }
    }

    /// Resolve the host-validated [`crate::adapter::AttentionPolicy`] for `query` using the host's
    /// active GPU `SmArch`, request [`crate::adapter::InferenceProfile`], and optional explicit
    /// backend pin.
    pub fn attention_policy(
        &self,
        query: AttentionPolicyRequest,
    ) -> AuthorResult<crate::adapter::AttentionPolicy> {
        self.host.borrow().resolve_attention_policy(query)
    }

    /// Transition or inspect the host's execution memory phase (ephemeral buffer release,
    /// pre-decode VRAM relief / OOM recovery, and FFN row-striping advice).
    pub fn memory_phase(&mut self, phase: MemoryPhase) -> MemorySnapshot {
        self.host.borrow_mut().memory_phase(phase)
    }

    /// Temporarily filter the active request LoRA stack for a sub-stage (for example Orbit's
    /// ORB360-free 5 s bridge shot), capturing the live stack directly from the session
    /// (preserving caller LoRAs without sharing `ResolvedRequestAdapters::loras`) and
    /// unconditionally restoring the exact previous stack before returning.
    pub async fn with_filtered_loras<T>(
        &mut self,
        mut keep: impl FnMut(&crate::adapter::LoraAdapter) -> bool,
        f: impl AsyncFnOnce(&mut Self) -> AuthorResult<T>,
    ) -> AuthorResult<T> {
        let current = self.host.borrow().request_loras()?;
        let mut changed = false;
        let mut filtered_stack = Vec::with_capacity(current.len());
        for (name, ov) in &current {
            let total = ov.loras.len();
            let kept: Vec<_> = ov
                .loras
                .adapters()
                .iter()
                .filter(|ad| keep(ad))
                .cloned()
                .collect();
            if kept.len() == total {
                filtered_stack.push((name.clone(), ov.clone()));
            } else {
                changed = true;
                if !kept.is_empty() {
                    let mut set = crate::adapter::LoraSet::empty();
                    for ad in kept {
                        set.push(ad);
                    }
                    filtered_stack.push((
                        name.clone(),
                        crate::author::AdapterOverlay {
                            loras: Arc::new(set),
                            slot: ov.slot.clone(),
                        },
                    ));
                }
            }
        }
        if !changed {
            return f(self).await;
        }
        let prev = self.host.borrow_mut().swap_request_loras(filtered_stack)?;
        let res = f(self).await;
        if let Err(restore_err) = self.host.borrow_mut().swap_request_loras(prev) {
            tracing::error!(
                error = %restore_err,
                "failed to restore previous request LoRA stack after scoped filter"
            );
            return match res {
                Err(err) => Err(err),
                Ok(_) => Err(restore_err),
            };
        }
        res
    }

    /// Look up a typed host-owned immutable session/request resource by key.
    pub fn host_resource<T: Any + Send + Sync + 'static>(&self, key: &str) -> Option<Arc<T>> {
        self.host
            .borrow()
            .host_resource_any(key)
            .and_then(|any| any.downcast::<T>().ok())
    }

    /// Look up the typed per-request state prepared once at the runtime boundary (`cr-455`),
    /// eliminating any JSON round-trip through `req.config`.
    pub fn prepared<T: Any + Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.host_resource::<T>(PREPARED_STATE_RESOURCE_KEY)
    }

    /// Access distributed sequence-parallel collectives & rank metadata for this request.
    #[inline]
    pub fn distributed(&mut self) -> Distributed<'_, 'r> {
        Distributed(self)
    }

    /// Returns `true` when host activation tapping is enabled for this request.
    #[inline]
    pub fn tap_enabled(&self) -> bool {
        self.host.borrow().tap_enabled()
    }

    /// Emit a host-side F32 activation tap (no-op when `tap_enabled()` is `false`).
    pub fn tap_host_f32(&mut self, name: &str, step: Option<usize>, shape: Vec<usize>, values: &[f32]) {
        if self.host.borrow().tap_enabled() {
            self.host.borrow_mut().emit_tap_f32(name, step, shape, values);
        }
    }

    /// Look up an already-staged input media [`Image`] handle by artifact ID from the host
    /// artifact store (registered by the host before entering `#[entrypoint]`).
    pub fn staged_image(&self, id: &str) -> AuthorResult<Image> {
        self.check_cancelled()?;
        let store_arc = self.host.borrow().artifact_store()?;
        let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
        store.get_image_handle(id)
    }

    /// The call's input video `id`. Its frames are unpacked the first time.
    pub fn staged_video(&self, id: &str) -> AuthorResult<Video> {
        self.check_cancelled()?;
        let store = self.host.borrow().artifact_store()?;
        let store = || store.lock().unwrap_or_else(|e| e.into_inner());
        let packed = store().packed_video(id);
        match packed {
            Some(video) => {
                let video = video.unpack()?;
                store().register_unpacked_video(id, &video)
            }
            None => store().get_video_handle(id),
        }
    }

    /// Drops the frames of the call's input videos but `kept`, such as before the next question of many.
    pub fn release_staged_videos(&self, kept: &[&str]) -> AuthorResult<()> {
        let store = self.host.borrow().artifact_store()?;
        store.lock().unwrap_or_else(|e| e.into_inner()).release_staged_videos(kept);
        Ok(())
    }

    /// Set the active logical output item index (`0..N`) tagged onto emitted [`TextDelta::item`]
    /// events during `Request::generate` for multi-prompt batch calls.
    pub fn set_stream_item(&mut self, item: usize) {
        self.host.borrow_mut().set_active_stream_item(item);
    }

    pub fn check_cancelled(&self) -> AuthorResult<()> {
        let h = self.host.borrow();
        if h.is_cancelled() {
            return Err(AuthorError::Cancelled);
        }
        if let Some(err) = h.wait_permit_error() {
            return Err(err);
        }
        Ok(())
    }

    pub fn stage(&mut self, stage: &str) {
        self.host.borrow_mut().on_stage(stage);
    }

    pub fn progress(&mut self, step: usize, total: usize, message: &str) {
        self.host.borrow_mut().on_progress(step, total, message);
    }

    /// How far a stage is in something other than steps (`unit`: `slices`). It shows as that stage's share; the run's time left is
    /// never worked out from it.
    pub fn count(&mut self, done: usize, total: usize, unit: &str) {
        self.host.borrow_mut().on_count(done, total, unit);
    }

    /// Reports a step of a sampling loop. `can_pause`: the loop checks [`Self::check_yield_at_step`] after it. A machine's scheduler asks a run to pause
    /// only at such steps, so a loop that checks without saying so here is never asked.
    pub fn sampled(&mut self, step: usize, total: usize, message: &str, can_pause: bool) {
        let mut host = self.host.borrow_mut();
        if can_pause {
            host.on_step(step, total, message);
        } else {
            host.on_progress(step, total, message);
        }
    }

    /// Cooperative cancellation + optional Tier-2 [`StepYieldGate`] boundary check between steps.
    pub fn maybe_yield(&mut self, step_idx: usize, total_steps: usize) -> AuthorResult<bool> {
        self.check_cancelled()?;
        self.host
            .borrow_mut()
            .maybe_yield_step(step_idx, total_steps)
    }

    /// Clone this request's cooperative cancellation token.
    #[inline]
    pub fn cancel_token(&self) -> CancelToken {
        self.host.borrow().cancel_token()
    }

    /// Return the optional Tier-2 [`StepYieldGate`] coordinating step-boundary VRAM preemption on
    /// this request's host.
    #[inline]
    pub fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.host.borrow().yield_gate()
    }

    /// Returns the compact step-boundary checkpoint bytes loaded from `Invoke.resume_checkpoint`,
    /// or `None` for a fresh invocation (`cr-497`).
    #[inline]
    pub fn resume_checkpoint(&self) -> Option<&[u8]> {
        self.resume_checkpoint.as_deref()
    }

    /// Coordinated step-boundary pause check (`cr-497`).
    ///
    /// - Checks cancellation first (`Err(AuthorError::Cancelled)` takes strict precedence).
    /// - Never pauses after the final step (`completed_step + 1 >= total_steps` always returns
    ///   `Ok(YieldCheck::Continue)`).
    /// - Single-GPU (`world_size <= 1`): one lock-free `AtomicBool::load(Ordering::Acquire)`.
    /// - Multi-GPU gang (`world_size > 1`): rank 0 reads its local `AtomicBool` into `[u8; 1]`
    ///   and broadcasts that 1 byte over the existing Ulysses NCCL comm so EVERY rank stops at
    ///   the exact same `completed_step` with zero skew.
    pub fn check_yield_at_step(
        &mut self,
        completed_step: usize,
        total_steps: usize,
    ) -> AuthorResult<YieldCheck> {
        self.check_cancelled()?;
        if completed_step.saturating_add(1) >= total_steps {
            return Ok(YieldCheck::Continue);
        }
        let rank_cfg = self.distributed().rank();
        if rank_cfg.world_size <= 1 {
            return if self.host.borrow().is_clean_yield_requested() {
                Ok(YieldCheck::YieldNow)
            } else {
                Ok(YieldCheck::Continue)
            };
        }
        let flag = [u8::from(self.host.borrow().is_clean_yield_requested())];
        let payload = (rank_cfg.rank == 0).then_some(flag.as_slice());
        let agreed = self.distributed().broadcast_bytes(payload)?;
        if agreed.first().copied().unwrap_or(0) != 0 {
            Ok(YieldCheck::YieldNow)
        } else {
            Ok(YieldCheck::Continue)
        }
    }

    /// Hands rank 0's step-boundary checkpoint to the host and exits cleanly with `Err(AuthorError::Paused { .. })` (`cr-497`).
    /// It never becomes a file. Followers pass `&[]`.
    pub fn finish_paused(
        &mut self,
        checkpoint: &[u8],
        next_step: usize,
        total_steps: usize,
    ) -> AuthorResult<()> {
        let state = (!checkpoint.is_empty()).then(|| checkpoint.into());
        Err(AuthorError::Paused { state, next_step, total_steps })
    }

    /// Opt-in named activation probe for `cozy-eval` parity (`review-5400-delta` §4 #10).
    ///
    /// Performs ZERO host readback when tapping is disabled on the host.
    pub fn tap(&mut self, name: &str, tensor: &Tensor<'r>) -> AuthorResult<()> {
        self.check_cancelled()?;
        self.check_tensor("Request::tap", tensor)?;
        if !self.host.borrow().tap_enabled() {
            return Ok(());
        }
        let host_tensor = {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            h.readback_handle(tensor.handle_id())?
        };
        self.host.borrow_mut().emit_tap(name, &host_tensor)
    }

    /// Whether the active host will accept preview artifacts (`review-5400-author.md` S10).
    #[inline]
    pub fn preview_available(&self) -> bool {
        self.host.borrow().preview_available()
    }

    /// Emit a provisional preview artifact. Returns [`AuthorError::Unsupported`] when previews
    /// are unavailable on this host instead of silently succeeding (`review-5400-author.md` S10).
    pub fn preview<A: Artifact>(&mut self, artifact: &A) -> AuthorResult<()> {
        self.check_cancelled()?;
        let mut h = self.host.borrow_mut();
        h.reclaim_dropped_handles();
        if !h.preview_available() {
            return Err(AuthorError::Unsupported {
                op: "Request::preview".into(),
                detail: "preview is not available on this host".into(),
            });
        }
        h.emit_preview(artifact)
    }

    /// Generate a deterministic logical noise tensor using the package-declared generator,
    /// shape, dtype, key, and optional axis draw order (`API-REVISION.md` A4, `cr-444` Spec #2).
    pub fn noise(&mut self, spec: &NoiseSpec) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        let _ = spec.tensor_desc()?;
        let rec = {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            h.create_noise(spec)?
        };
        Ok(self.wrap_tensor(rec, Some(spec.lineage_digest())))
    }

    /// Allocate a zero-initialized tensor on device (used by [`Sampler::history`] and `tile_map`).
    pub(crate) fn zeros(&mut self, desc: TensorDesc) -> AuthorResult<Tensor<'r>> {
        self.check_cancelled()?;
        let lin = lineage_for_zeros(&desc);
        let rec = {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            h.create_zeros(desc)?
        };
        Ok(self.wrap_tensor(rec, Some(lin)))
    }

    /// Import a validated [`HostTensor`] onto the device (`API-REVISION.md` A7).
    pub fn import(&mut self, tensor: HostTensor) -> Pending<'r, Tensor<'r>> {
        let res = (|| {
            self.check_cancelled()?;
            let lin = lineage_for_host_tensor("import", &tensor, None);
            let rec = {
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                h.import_host_tensor(tensor)?
            };
            Ok(self.wrap_tensor(rec, Some(lin)))
        })();
        Pending::ready(res)
    }

    /// Read back a device tensor to host memory (`API-REVISION.md` A7).
    pub fn readback(&mut self, tensor: &Tensor<'r>) -> Pending<'r, HostTensor> {
        let res = (|| {
            self.check_cancelled()?;
            self.check_tensor("Request::readback", tensor)?;
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            h.readback_handle(tensor.handle_id())
        })();
        Pending::ready(res)
    }

    /// Read back multiple device tensors in one host sync batch (`API-REVISION.md` A7).
    pub fn readback_many(&mut self, tensors: &[&Tensor<'r>]) -> Pending<'r, Vec<HostTensor>> {
        let res = (|| {
            self.check_cancelled()?;
            for t in tensors {
                self.check_tensor("Request::readback_many", t)?;
            }
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            let mut out = Vec::with_capacity(tensors.len());
            for t in tensors {
                out.push(h.readback_handle(t.handle_id())?);
            }
            Ok(out)
        })();
        Pending::ready(res)
    }

    /// Where a cache goes that the steps `f` read: on the card if there's room for all of it now, otherwise in RAM, and `None` if it's better
    /// to have none. The same model, inputs and machine always have one or never.
    pub fn place_kv_cache<F>(&mut self, inputs: &[(&str, TensorDesc)], needs: KvCacheNeeds, f: F) -> AuthorResult<Option<KvResidencyPolicy>>
    where
        F: for<'g> FnOnce(&Ops<'g>, &[Value<'g>]) -> AuthorResult<Value<'g>>,
    {
        let room = self.room_beside(inputs, needs.beside + needs.all(), f)?;
        let place = needs.place(room);
        let used = match place {
            Some(KvResidencyPolicy::ForceVram) => "used, on the card",
            Some(_) => "used, in RAM",
            None => "not used: there's too little room for it",
        };
        tracing::info!(?room, ?needs, "the K/V cache is {used}");
        Ok(place)
    }

    pub(super) fn room_beside<F>(&mut self, inputs: &[(&str, TensorDesc)], wanted: u64, f: F) -> AuthorResult<RoomBeside>
    where
        F: for<'g> FnOnce(&Ops<'g>, &[Value<'g>]) -> AuthorResult<Value<'g>>,
    {
        let mut host = self.host.borrow_mut();
        let graph = Ops::record_with_slot(host.default_weight_slot(), inputs, host.weight_resolver(), f)?;
        host.room_beside(&graph, wanted)
    }

    /// Create a request-scoped 3-tier KV cache (`VRAM` → pinned `HostRamTier` → ephemeral
    /// `DiskTier`) backed by Strassen's `DeviceTensorStore` and `varena::PinnedHostBudget`
    /// (`cr-577`).
    ///
    /// All VRAM, pinned host RAM, and ephemeral disk scratch files are reclaimed automatically
    /// when the returned [`KvCache<'r>`] is dropped (including on error or panic unwind).
    pub fn create_kv_cache(&mut self, mut cfg: KvCacheConfig) -> AuthorResult<KvCache<'r>> {
        self.check_cancelled()?;
        cfg.staging_slots = cfg.staging_slots.max(2);
        let (cache_id, kv_drop_queue) = {
            let mut h = self.host.borrow_mut();
            h.reclaim_dropped_handles();
            if cfg.disk_dir.is_none() {
                cfg.disk_dir = h.work_dir();
            }
            let cid = h.create_kv_cache(cfg.clone())?;
            (cid, h.kv_drop_queue())
        };
        Ok(KvCache::new(
            Rc::clone(&self.host),
            self.request_id,
            self.request_nonce,
            cache_id,
            cfg,
            Arc::clone(&self.drop_queue),
            kv_drop_queue,
        ))
    }

    /// Read typed slot configuration validated at Load (`API-REVISION.md` A8).
    pub fn config<C: SlotConfig>(&self, role: &str) -> AuthorResult<C> {
        self.check_cancelled()?;
        let raw = self.host.borrow().slot_config_json(role)?;
        serde_json::from_value(raw).map_err(|e| AuthorError::InvalidOp {
            op: "Request::config".into(),
            detail: format!("slot '{role}' config decode failed: {e}"),
        })
    }

    /// Read the tokenizer bound to `role` (`API-REVISION.md` A8).
    pub fn tokenizer(&self, role: &str) -> AuthorResult<Tokenizer> {
        self.check_cancelled()?;
        self.host.borrow().slot_tokenizer(role)
    }

    /// Query whether optional/declared `role` is bound on this request (`API-REVISION.md` A8).
    #[inline]
    pub fn has_role(&self, role: &str) -> bool {
        self.host.borrow().has_role(role)
    }

    /// Build a verified per-calculation adapter subset for `ops.slot_with(role, &set)`
    /// (`API-REVISION.md` A9).
    pub fn adapter_set(&self, role: &str, names: &[&str]) -> AuthorResult<AdapterSet> {
        self.check_cancelled()?;
        let available = self.host.borrow().role_adapter_names(role)?;
        let mut selected = Vec::with_capacity(names.len());
        for &name in names {
            if !available.iter().any(|a| a == name) {
                return Err(AuthorError::InvalidOp {
                    op: "Request::adapter_set".into(),
                    detail: format!(
                        "adapter '{name}' is not declared/bound on role '{role}' (available: {available:?})"
                    ),
                });
            }
            selected.push(name.to_owned());
        }
        Ok(AdapterSet::new(role.to_owned(), selected))
    }

    /// Tokenize `text` with `role`'s bound tokenizer into checked [`Tokens`] (`f0fb08ccc` §4).
    ///
    /// `Tokens` implements [`Bindings`] (binding its token IDs as an `[n]` `I32` `Value<'g>`) so
    /// Ops-native encoders (CLIP, T5) consume it directly in `req.compute(&tokens, ...)`.
    pub fn tokenize(&self, role: &str, text: &str, opts: &TokenizeOpts) -> AuthorResult<Tokens> {
        self.check_cancelled()?;
        let tok = self.host.borrow().slot_tokenizer(role)?;
        let mut ids: Vec<u32> = if opts.add_special_tokens && opts.parse_special {
            tok.encode_with_options(
                text,
                EncodeOptions {
                    max_length: opts.max_tokens.or(opts.pad_to),
                    add_bos: true,
                    add_eos: true,
                    pad_to_max_length: opts.pad_to.is_some(),
                    truncate: opts.max_tokens.is_some(),
                },
            )
            .input_ids
        } else {
            let mut raw = tok.encode_with_special_parsing(text, opts.parse_special);
            if let Some(max_tok) = opts.max_tokens
                && raw.len() > max_tok
            {
                raw.truncate(max_tok);
            }
            if let Some(pad_to) = opts.pad_to
                && raw.len() < pad_to
            {
                raw.resize(pad_to, 0);
            }
            raw
        };
        if let Some(pad_to) = opts.pad_to
            && ids.len() < pad_to
        {
            ids.resize(pad_to, 0);
        }
        let n = ids.len();
        Ok(Tokens::from_parts(
            ids,
            Vec::new(),
            vec![TokenKind::Text; n],
            (0..n as i32).collect(),
            Vec::new(),
            Some(role.to_owned()),
            Some(tok.vocab_size()),
            None,
            String::new(),
            text.to_owned(),
            0,
        ))
    }

    /// Apply `role`'s chat template and tokenize ordered turns/media into checked [`Tokens`]
    /// (`f0fb08ccc` §4).
    pub fn template(
        &self,
        role: &str,
        model: &'static Lm,
        chat: &Chat<'_>,
    ) -> AuthorResult<Tokens> {
        self.check_cancelled()?;
        let (tok, cfg) = {
            let h = self.host.borrow();
            (h.slot_tokenizer(role)?, h.slot_config_json(role).ok())
        };
        render_chat_template(role, model, &tok, cfg.as_ref(), chat)
    }

    /// Open a request-scoped LLM KV [`Session<'r>`] bound to `role` (`f0fb08ccc` §4).
    pub fn session(&mut self, role: &str) -> Session<'r> {
        Session::new(role, self.request_id, self.request_nonce)
    }

    /// Execute lockstep or speculative native LLM generation over `s` using `model` and `opts`,
    /// returning an incremental [`Generating<'s, 'r>`] stream handle that borrows its arguments (NOT `req`)
    /// and yields committed [`TextDelta`]s as tokens are generated (`f0fb08ccc` §4).
    pub fn generate<'s>(
        &mut self,
        s: &'s mut Session<'r>,
        prompt: &'s Tokens,
        model: &'static Lm,
        opts: &'s GenerateOptions,
    ) -> Generating<'s, 'r> {
        if s.request_nonce != self.request_nonce || s.request_id != self.request_id {
            return Generating::ready(
                Err(AuthorError::InvalidOp {
                    op: "Request::generate".into(),
                    detail: "Session handle belongs to a different request".into(),
                }),
                Vec::new(),
            );
        }
        start_generate(
            Rc::clone(&self.host),
            self.request_id,
            self.request_nonce,
            Arc::clone(&self.drop_queue),
            s,
            prompt,
            model,
            opts,
        )
    }

    /// How long the conversation in `s`, which `model` just answered, can get on this machine and stay
    /// fast. Its `fits` is what the model can read, or less where the card would run out first, which
    /// isn't looked at before it's longer than 4,096 tokens. Counted is all the card could give it,
    /// since what other models and conversations hold makes room. A longer one is read too, up to the
    /// model's own length. Its `target` is as much, and 131,072 at most, as a longer one takes too long
    /// to read again.
    pub fn room(&mut self, s: &mut Session<'r>, model: &'static Lm) -> AuthorResult<Option<crate::author::llm::Room>> {
        let wrap = |rec, lineage| self.wrap_tensor(rec, lineage);
        let tokens = s.consumed();
        let fits = crate::author::llm::room_of(&mut **self.host.borrow_mut(), s, model, tokens, &wrap)?;
        Ok(fits.map(|fits| crate::author::llm::Room { fits, target: fits.min(crate::author::llm::LONGEST_CHAT) }))
    }

    /// Encode text + ordered multimodal media through `spec.model` bound to `role` under this
    /// request's grant (`f0fb08ccc` §4, `cr-445`).
    ///
    /// Runs `spec.model.forward` headlessly (`Pos::needs_logits() == false`) directly on device
    /// through the shared `AuthorSession` (`Engine` + `varena`) unless a host test-double
    /// `TextEncoderRole` override is explicitly bound on `role`.
    pub fn encode_text(&mut self, role: &str, spec: &TextEncode<'_>) -> Pending<'r, Encoded<'r>> {
        self.submit_text(role, spec, false)
    }

    fn submit_text(
        &mut self,
        role: &str,
        spec: &TextEncode<'_>,
        reusable: bool,
    ) -> Pending<'r, Encoded<'r>> {
        let res = (|| {
            self.check_cancelled()?;
            if role.trim().is_empty() {
                return Err(AuthorError::InvalidOp {
                    op: "Request::encode_text".into(),
                    detail: "text encoder role name must be non-empty".into(),
                });
            }
            let has_override = self.host.borrow().has_text_encoder_role(role);
            if has_override {
                let out = {
                    let mut h = self.host.borrow_mut();
                    h.reclaim_dropped_handles();
                    h.encode_text_role(role, spec)?
                };
                self.import_encoded_host_output(out)
            } else {
                let req_id = self.request_id;
                let req_nonce = self.request_nonce;
                let drop_queue = Arc::clone(&self.drop_queue);
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                let (encoded, commit) = execute_encode_text(
                    &mut **h,
                    role,
                    spec,
                    reusable,
                    move |rec, lineage_digest| {
                        Self::wrap_tensor_raw(req_id, req_nonce, &drop_queue, rec, lineage_digest)
                    },
                )?;
                if reusable
                    && let Some(record) = commit
                    && let Some(q) = h.reusable_commit_queue()
                {
                    if let Ok(mut queue) = q.lock() {
                        queue.push(record);
                    }
                    h.flush_reusable_commits();
                }
                Ok(encoded)
            }
        })();
        Pending::ready(res)
    }

    /// Encode a batch of prompts in one text-encoder session window (`f0fb08ccc` §4).
    pub fn encode_texts(
        &mut self,
        role: &str,
        specs: &[TextEncode<'_>],
    ) -> Pending<'r, Vec<Encoded<'r>>> {
        let res = (|| {
            self.check_cancelled()?;
            if role.trim().is_empty() {
                return Err(AuthorError::InvalidOp {
                    op: "Request::encode_texts".into(),
                    detail: "text encoder role name must be non-empty".into(),
                });
            }
            let has_override = self.host.borrow().has_text_encoder_role(role);
            if has_override {
                let outs = {
                    let mut h = self.host.borrow_mut();
                    h.reclaim_dropped_handles();
                    h.encode_texts_role(role, specs)?
                };
                let mut encoded = Vec::with_capacity(outs.len());
                for out in outs {
                    encoded.push(self.import_encoded_host_output(out)?);
                }
                Ok(encoded)
            } else {
                let req_id = self.request_id;
                let req_nonce = self.request_nonce;
                let drop_queue = Arc::clone(&self.drop_queue);
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                let mut encoded = Vec::with_capacity(specs.len());
                for spec in specs {
                    let (enc, _) =
                        execute_encode_text(&mut **h, role, spec, false, |rec, lineage_digest| {
                            Self::wrap_tensor_raw(
                                req_id,
                                req_nonce,
                                &drop_queue,
                                rec,
                                lineage_digest,
                            )
                        })?;
                    encoded.push(enc);
                }
                Ok(encoded)
            }
        })();
        Pending::ready(res)
    }

    /// Open an immutable [`Image`] handle into a host pixel view (`API-REVISION.md` A11).
    pub fn open_image(&mut self, image: &Image) -> Pending<'r, HostImage> {
        let res = (|| {
            self.check_cancelled()?;
            let store_arc = self.host.borrow().artifact_store()?;
            let store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.resolve_image(image)
        })();
        Pending::ready(res)
    }

    /// Stage a pixel device [`Tensor<'r>`] as an immutable [`Image`] artifact handle
    /// (`API-REVISION.md` A11).
    pub fn image(&mut self, pixels: &Tensor<'r>, enc: &ImageEncode) -> Pending<'r, Image> {
        let res = (|| {
            self.check_cancelled()?;
            self.check_tensor("Request::image", pixels)?;
            let host_tensor = {
                let mut h = self.host.borrow_mut();
                h.reclaim_dropped_handles();
                h.readback_handle(pixels.handle_id())?
            };
            let host_img = host_tensor_to_image(&host_tensor, enc)?;
            let store_arc = self.host.borrow().artifact_store()?;
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_host_image(host_img, enc)
        })();
        Pending::ready(res)
    }

    /// Stage a [`HostImage`] directly as an immutable [`Image`] artifact handle (`API-REVISION.md` A11).
    pub fn image_from_host(
        &mut self,
        host_image: HostImage,
        enc: &ImageEncode,
    ) -> Pending<'r, Image> {
        let res = (|| {
            self.check_cancelled()?;
            let store_arc = self.host.borrow().artifact_store()?;
            let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
            store.register_host_image(host_image, enc)
        })();
        Pending::ready(res)
    }

    /// Stage a preprocessed raw [`HostImage`] into the request's `ArtifactStore` with zero image
    /// codec compression and a deterministic pixel content digest (for feeding resized references
    /// into [`Self::encode_text`] while preserving `req.reusable()` cache hits and RAII cleanup).
    pub fn stage_host_image(&mut self, host_image: HostImage) -> AuthorResult<Image> {
        self.check_cancelled()?;
        let store_arc = self.host.borrow().artifact_store()?;
        let mut store = store_arc.lock().unwrap_or_else(|e| e.into_inner());
        store.register_raw_image(host_image)
    }

    /// Record synchronously and eagerly submit a single-output device computation
    /// (`API-REVISION.md` A7/A17, `cr-442`). Opt in to cross-request reuse before submission via
    /// `req.reusable().compute(...)`.
    pub fn compute<I, F>(&mut self, inputs: &I, f: F) -> Pending<'r, Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        self.submit_one(inputs, f, false)
    }

    fn submit_one<I, F>(&mut self, inputs: &I, f: F, reusable: bool) -> Pending<'r, Tensor<'r>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Value<'g>>,
    {
        let outputs = self.submit_many(
            "Request::compute",
            inputs,
            |ops, v| Ok(vec![f(ops, v)?]),
            reusable,
        );
        Pending::ready(outputs.and_then(|outs| {
            outs.into_iter()
                .next()
                .ok_or_else(|| AuthorError::InvalidOp {
                    op: "Request::compute".into(),
                    detail: "recorded computation produced zero outputs".into(),
                })
        }))
    }

    /// Record synchronously and eagerly submit a multi-output device computation preserving
    /// aliases (`API-REVISION.md` A7/A17, `cr-442`). Opt in to cross-request reuse before
    /// submission via `req.reusable().compute_many(...)`.
    pub fn compute_many<I, F>(&mut self, inputs: &I, f: F) -> Pending<'r, Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        Pending::ready(self.submit_many("Request::compute_many", inputs, f, false))
    }

    fn submit_many<I, F>(
        &mut self,
        op_name: &'static str,
        inputs: &I,
        f: F,
        reusable: bool,
    ) -> AuthorResult<Vec<Tensor<'r>>>
    where
        I: Bindings<'r>,
        F: for<'g> FnOnce(&Ops<'g>, I::Values<'g>) -> AuthorResult<Vec<Value<'g>>>,
    {
        self.check_cancelled()?;
        self.host.borrow_mut().reclaim_dropped_handles();
        let bound = self.collect_bound_inputs(op_name, inputs)?;
        let mut input_lineage: Option<Vec<[u8; 32]>> = bound
            .iter()
            .map(|b| match b {
                BoundInput::Tensor(t) => t.lineage_digest(),
                BoundInput::ScalarF32(v) => Some(lineage_for_scalar_f32(*v)),
                BoundInput::ScalarI64(v) => Some(lineage_for_scalar_i64(*v)),
                BoundInput::TokensI32(ids) => Some(lineage_for_tokens_i32(ids)),
            })
            .collect();
        if reusable && input_lineage.is_none() {
            return Err(AuthorError::MissingLineage {
                op: "Request::reusable".into(),
                detail: format!(
                    "{op_name} input lacks verifiable content lineage (mutable state outputs must be exported as artifacts before reuse)"
                ),
            });
        }
        let names: Vec<String> = (0..bound.len()).map(|i| format!("in_{i}")).collect();
        let descs: Vec<(&str, TensorDesc)> = names
            .iter()
            .zip(&bound)
            .map(|(n, b)| (n.as_str(), Self::bound_input_desc(b)))
            .collect();
        let dynamic_sink = Rc::new(RefCell::new(BTreeMap::<ValId, ResolvedDynamicInput>::new()));
        let auto_i64 = RefCell::new(BTreeMap::<ValId, i64>::new());
        let graph = {
            let h = self.host.borrow();
            let slot_configs = h.slot_configs_map();
            Ops::record_multi_with_context(
                h.default_weight_slot(),
                h.ulysses_rank(),
                &descs,
                h.weight_resolver(),
                slot_configs.as_deref(),
                |ops, vals| {
                    let mut ctx = BindContext::new(
                        vals,
                        Some(ops.input_recorder()),
                        Some(Rc::clone(&dynamic_sink)),
                    );
                    let bound_vals = inputs.bind_values(&mut ctx);
                    let outs = f(ops, bound_vals)?;
                    *auto_i64.borrow_mut() = ops.input_recorder().auto_i64_inputs();
                    Ok(outs)
                },
            )?
        };
        let graph = large_outputs_leave(graph);
        let resolved_dynamic = collect_ordered_dynamic_inputs(
            op_name,
            &graph,
            descs.len(),
            &dynamic_sink.borrow(),
            &auto_i64.borrow(),
        )?;
        if let Some(ref mut digests) = input_lineage {
            for item in &resolved_dynamic {
                digests.push(lineage_for_dynamic_input(item));
            }
        }
        let cache_key = input_lineage.map(|input_lineage_digests| {
            let (weight_source_id, weight_revision, adapter_digest) =
                self.host.borrow_mut().reusable_weight_context();
            ReusableResultKey {
                authority_scope: self.host.borrow().authority_scope().map(str::to_owned),
                graph_fingerprint: graph.fingerprint,
                input_lineage_digests,
                weight_source_id,
                weight_revision,
                adapter_digest,
            }
        });
        let hit = if reusable {
            let key = cache_key.as_ref().ok_or_else(|| AuthorError::MissingLineage {
                op: "Request::reusable".into(),
                detail: format!("{op_name} input lacks verifiable content lineage"),
            })?;
            self.host.borrow_mut().lookup_reusable_handles(key)?
        } else {
            None
        };
        let cache_hit = hit.is_some();
        let outs = if let Some(hit_outs) = hit {
            hit_outs
        } else {
            let (mut handles, mut ephemeral) = materialize_bound_handles_raw(&self.host, &bound)?;
            materialize_dynamic_inputs_raw(
                &self.host,
                &resolved_dynamic,
                &mut handles,
                &mut ephemeral,
            )?;
            let run_res = self.host.borrow_mut().run_graph_handles(&graph, &handles);
            release_ephemeral_raw(&self.host, &ephemeral);
            run_res?
        };
        let ts: Vec<Tensor<'r>> = outs
            .into_iter()
            .enumerate()
            .map(|(idx, rec)| {
                let out_lin = cache_key
                    .as_ref()
                    .map(|k| lineage_for_compute_output(k, idx));
                Self::wrap_tensor_raw(
                    self.request_id,
                    self.request_nonce,
                    &self.drop_queue,
                    rec,
                    out_lin,
                )
            })
            .collect();
        if reusable
            && !cache_hit
            && let Some(key) = cache_key
        {
            let commit_q = self.host.borrow().reusable_commit_queue();
            if let Some(q) = commit_q {
                let hids: Vec<u64> = ts.iter().map(|t| t.handle_id()).collect();
                if let Ok(mut guard) = q.lock() {
                    guard.push((key, hids));
                }
                self.host.borrow_mut().flush_reusable_commits();
            }
        }
        Ok(ts)
    }

    /// Execute a declared deterministic ND [`TilePlan`] over `x` with declared [`Window`] blending
    /// (`API-REVISION.md` A12, `review-5400-delta` A15).
    ///
    /// - Runs 100% device-resident via `Ops` (`slice` + `expand` + `mul` + `add` + `write_slice`)
    ///   for arbitrary 1D/2D/3D/ND spatial tiles with **0 B readback**.
    /// - Geometry is fixed per request and never altered silently by memory pressure.
    pub fn tile_map<F>(
        &mut self,
        x: &Tensor<'r>,
        plan: &TilePlan,
        mut f: F,
    ) -> Pending<'r, Tensor<'r>>
    where
        F: for<'g> FnMut(&Ops<'g>, Value<'g>) -> AuthorResult<Value<'g>>,
    {
        let res = (|| {
            self.check_cancelled()?;
            self.host.borrow_mut().reclaim_dropped_handles();
            self.check_tensor("Request::tile_map", x)?;
            let out_spatial = plan.validate_nd(x.desc())?;
            let spatial_rank = out_spatial.len();
            let in_leading_rank = x.shape().len() - spatial_rank;

            fn slice_nd_ops<'g>(
                ops: &Ops<'g>,
                mut v: Value<'g>,
                leading_rank: usize,
                region: &Region,
            ) -> AuthorResult<Value<'g>> {
                for (a, (&start, &len)) in
                    region.origin.iter().zip(region.extent.iter()).enumerate()
                {
                    let ax = leading_rank + a;
                    let cur_shape = ops.shape(v)?;
                    if start != 0 || len != cur_shape[ax] {
                        v = ops.slice(v, ax, start, len)?;
                    }
                }
                Ok(v)
            }

            // Execute tile 0 purely on device to infer output leading dims / dtype / layout.
            let tile0 = &plan.tiles[0];
            let tile0_out = block_on(self.compute(x, |ops, xv| {
                let tin = slice_nd_ops(ops, xv, in_leading_rank, &tile0.src)?;
                f(ops, tin)
            }))?;
            let t0_shape = tile0_out.shape().to_vec();
            if t0_shape.len() < spatial_rank
                || t0_shape[t0_shape.len() - spatial_rank..] != tile0.dst.extent[..]
            {
                return Err(AuthorError::InvalidShape {
                    op: "Request::tile_map".into(),
                    detail: format!(
                        "tile[0] output shape {t0_shape:?} does not end with dst extent {:?}",
                        tile0.dst.extent
                    ),
                });
            }
            let out_leading_rank = t0_shape.len() - spatial_rank;
            let out_leading = t0_shape[..out_leading_rank].to_vec();
            let out_dtype = tile0_out.dtype();
            let out_layout = tile0_out.layout();
            let mut out_shape = out_leading.clone();
            out_shape.extend_from_slice(&out_spatial);

            let mut acc = self.zeros(TensorDesc::new(
                out_shape.clone(),
                DType::F32,
                out_layout,
            ))?;

            // Accumulate tile 0 into device accumulator.
            let total_tiles = plan.tiles.len();
            let win0_f32 = tile_window_nd_f32(
                &tile0.dst,
                &out_spatial,
                tile0.window,
            );
            let mut win0_shape = vec![1usize; out_leading_rank];
            win0_shape.extend_from_slice(&tile0.dst.extent);
            let win0_t = block_on(self.import(
                HostTensor::from_f32(&win0_f32, win0_shape)?.with_layout(out_layout),
            ))?;
            acc = block_on(self.compute(
                &(&acc, &tile0_out, &win0_t),
                |ops, (acc_v, to_v, w_v)| {
                    let to_f32 = if out_dtype == DType::F32 {
                        to_v
                    } else {
                        ops.cast(to_v, DType::F32)?
                    };
                    let w_exp = ops.expand(w_v, &t0_shape)?;
                    let weighted = ops.mul(to_f32, w_exp)?;
                    let cur_slice = slice_nd_ops(ops, acc_v, out_leading_rank, &tile0.dst)?;
                    let updated = ops.add(cur_slice, weighted)?;
                    let at: Vec<(usize, Index<'_>)> = tile0
                        .dst
                        .origin
                        .iter()
                        .enumerate()
                        .map(|(a, &orig)| (out_leading_rank + a, Index::Const(orig)))
                        .collect();
                    ops.write_slice(acc_v, &at, updated)
                },
            ))?;
            drop(tile0_out);
            drop(win0_t);
            self.host.borrow_mut().reclaim_dropped_handles();
            self.host.borrow_mut().on_progress(1, total_tiles, "");

            // Stream remaining tiles purely on device: slice -> f -> window -> accumulate.
            for (idx, tile) in plan.tiles.iter().enumerate().skip(1) {
                self.check_cancelled()?;
                let win_f32 = tile_window_nd_f32(
                    &tile.dst,
                    &out_spatial,
                    tile.window,
                );
                let mut win_shape = vec![1usize; out_leading_rank];
                win_shape.extend_from_slice(&tile.dst.extent);
                let win_t = block_on(self.import(
                    HostTensor::from_f32(&win_f32, win_shape)?.with_layout(out_layout),
                ))?;
                acc = block_on(self.compute(
                    &(x, &acc, &win_t),
                    |ops, (xv, acc_v, w_v)| {
                        let tin = slice_nd_ops(ops, xv, in_leading_rank, &tile.src)?;
                        let to_v = f(ops, tin)?;
                        let to_desc = ops.desc(to_v)?;
                        if to_desc.shape.len() != out_leading_rank + spatial_rank
                            || to_desc.shape[..out_leading_rank] != out_leading[..]
                            || to_desc.shape[out_leading_rank..] != tile.dst.extent[..]
                        {
                            return Err(AuthorError::InvalidShape {
                                op: "Request::tile_map".into(),
                                detail: format!(
                                    "tile[{idx}] output shape {:?} does not match expected leading {:?} and dst extent {:?}",
                                    to_desc.shape, out_leading, tile.dst.extent
                                ),
                            });
                        }
                        if to_desc.dtype != out_dtype {
                            return Err(AuthorError::InvalidOp {
                                op: "Request::tile_map".into(),
                                detail: format!(
                                    "tile[{idx}] output dtype {} != tile[0] dtype {out_dtype}",
                                    to_desc.dtype
                                ),
                            });
                        }
                        let to_f32 = if out_dtype == DType::F32 {
                            to_v
                        } else {
                            ops.cast(to_v, DType::F32)?
                        };
                        let w_exp = ops.expand(w_v, &to_desc.shape)?;
                        let weighted = ops.mul(to_f32, w_exp)?;
                        let cur_slice =
                            slice_nd_ops(ops, acc_v, out_leading_rank, &tile.dst)?;
                        let updated = ops.add(cur_slice, weighted)?;
                        let at: Vec<(usize, Index<'_>)> = tile
                            .dst
                            .origin
                            .iter()
                            .enumerate()
                            .map(|(a, &orig)| (out_leading_rank + a, Index::Const(orig)))
                            .collect();
                        ops.write_slice(acc_v, &at, updated)
                    },
                ))?;
                drop(win_t);
                self.host.borrow_mut().reclaim_dropped_handles();
                self.host.borrow_mut().on_progress(idx + 1, total_tiles, "");
            }

            // Normalize accumulated device tensor by inverse weight sum (0 B readback).
            let inv_f32 = tile_inv_weight_sum_nd_f32(&plan.tiles, &out_spatial);
            let mut inv_shape = vec![1usize; out_leading_rank];
            inv_shape.extend_from_slice(&out_spatial);
            let inv_t = block_on(self.import(
                HostTensor::from_f32(&inv_f32, inv_shape)?.with_layout(out_layout),
            ))?;
            block_on(self.compute(&(&acc, &inv_t), |ops, (acc_v, iv)| {
                let inv_exp = ops.expand(iv, &out_shape)?;
                let norm = ops.mul(acc_v, inv_exp)?;
                if out_dtype == DType::F32 {
                    Ok(norm)
                } else {
                    ops.cast(norm, out_dtype)
                }
            }))
        })();
        Pending::ready(res)
    }

    /// Which inputs a step can read where they lie, instead of from a copy in its working memory: those on the card, and
    /// those that only one block reads, which its plan brings there. `handles` are those of the inputs from `first` on,
    /// which it doesn't change. Asked before each step: between two, they can go to host memory.
    pub(super) fn inputs_in_place(&self, graph: &OpGraph, first: usize, handles: &[u64]) -> BTreeSet<ValId> {
        let h = self.host.borrow();
        let read = graph.large_inputs_of_blocks();
        let steady = graph.inputs[first..].iter().copied().zip(handles.iter().copied());
        let mut steady: BTreeMap<ValId, u64> = steady.filter(|(val, _)| read.contains(val)).collect();
        let travel = if h.is_cuda_host() { graph.of_one_block(steady.keys().copied().collect()) } else { BTreeMap::new() };
        steady.retain(|val, &mut handle| travel.contains_key(val) || h.is_on_card(handle));
        held_once(graph, steady.into_keys().collect()).unwrap_or_default()
    }

    /// Eagerly submit a typed child operation onto the host [`ChildDispatcher`] (`cr-434` §8).
    /// Never accepts closures or request-scoped `Tensor<'r>`.
    pub fn spawn<I, O>(&mut self, op: Operation<I, O>, args: I) -> Child<'r, O>
    where
        O: DeserializeOwned + 'r,
    {
        let dispatcher_call_index = self
            .host
            .borrow()
            .child_dispatcher()
            .and_then(|d| d.next_call_index());
        let call_index =
            dispatcher_call_index.unwrap_or_else(|| self.host.borrow_mut().next_child_id());
        let h = self.host.borrow();
        let cancel_token = h.cancel_token();
        let wait_permit = h.child_wait_permit();
        let dispatcher = h.child_dispatcher();
        let child = spawn_via_dispatcher(call_index, op, args, &cancel_token, dispatcher, wait_permit);
        match h.artifact_store() {
            Ok(store) => child.attach_artifacts(&store),
            Err(_) => child,
        }
    }
}


pub(super) fn collect_ordered_dynamic_inputs(
    op_name: &str,
    graph: &OpGraph,
    base_len: usize,
    dynamic_sink: &BTreeMap<ValId, ResolvedDynamicInput>,
    auto_i64: &BTreeMap<ValId, i64>,
) -> AuthorResult<Vec<ResolvedDynamicInput>> {
    let extra_ids = graph.inputs.get(base_len..).unwrap_or(&[]);
    let mut out = Vec::with_capacity(extra_ids.len());
    for &vid in extra_ids {
        if let Some(item) = dynamic_sink.get(&vid) {
            out.push(item.clone());
        } else if let Some(&v) = auto_i64.get(&vid) {
            out.push(ResolvedDynamicInput::ScalarI64(v));
        } else {
            return Err(AuthorError::InvalidOp {
                op: op_name.into(),
                detail: format!("unmatched dynamic graph input {vid:?}"),
            });
        }
    }
    Ok(out)
}

pub(super) fn lineage_for_dynamic_input(item: &ResolvedDynamicInput) -> [u8; 32] {
    match item {
        ResolvedDynamicInput::ScalarF32(v) => lineage_for_scalar_f32(*v),
        ResolvedDynamicInput::ScalarI64(v) => lineage_for_scalar_i64(*v),
        ResolvedDynamicInput::Tensor(ht) => lineage_for_host_tensor("step_tensor", ht, None),
        ResolvedDynamicInput::Noise(spec) => spec.lineage_digest(),
    }
}

/// From so many bytes on it's worth the few milliseconds of launching a pass's kernels one by one, or of capturing a
/// step's graph anew for the next request, that its working memory doesn't hold a second copy of them.
const WORTH_HOLDING_ONCE: u64 = 512 << 20;

fn held_once(graph: &OpGraph, vals: BTreeSet<ValId>) -> Option<BTreeSet<ValId>> {
    let bytes = vals.iter().filter_map(|&val| graph.value_desc(val)?.byte_len().ok());
    (bytes.sum::<u64>() >= WORTH_HOLDING_ONCE).then_some(vals)
}

/// What a pass makes for later ones and is done with before it ends, such as each block's keys and values.
fn large_outputs_leave(graph: OpGraph) -> OpGraph {
    // No merged step makes an output of these.
    let own_step = |op: &OpKind| {
        matches!(op, OpKind::QkNormRope { .. } | OpKind::Reshape { .. } | OpKind::Slice { .. } | OpKind::Permute { .. })
    };
    let read: BTreeSet<ValId> = graph.nodes.iter().flat_map(|node| node.inputs.iter().copied()).collect();
    let made: BTreeSet<ValId> = graph
        .nodes
        .iter()
        .filter(|node| own_step(&node.op))
        .flat_map(|node| node.outputs.iter().copied())
        .filter(|val| read.contains(val) && graph.outputs.contains(val))
        .collect();
    match held_once(&graph, made) {
        Some(leaving) => graph.with_leaving(leaving).with_room_beside(),
        None => graph,
    }
}

pub(super) fn materialize_bound_handles_raw<'r>(
    host: &SharedHost<'r>,
    items: &[BoundInput<'r>],
) -> AuthorResult<(Vec<u64>, Vec<u64>)> {
    let mut handles = Vec::with_capacity(items.len());
    let mut ephemeral = Vec::new();
    for item in items {
        match item {
            BoundInput::Tensor(t) => handles.push(t.handle_id()),
            BoundInput::ScalarF32(v) => {
                let scalar_res = host.borrow_mut().create_scalar_f32(*v);
                match scalar_res {
                    Ok((hid, _, _)) => {
                        ephemeral.push(hid);
                        handles.push(hid);
                    }
                    Err(e) => {
                        release_ephemeral_raw(host, &ephemeral);
                        return Err(e);
                    }
                }
            }
            BoundInput::ScalarI64(v) => {
                let scalar_res = host.borrow_mut().create_scalar_i64(*v);
                match scalar_res {
                    Ok((hid, _, _)) => {
                        ephemeral.push(hid);
                        handles.push(hid);
                    }
                    Err(e) => {
                        release_ephemeral_raw(host, &ephemeral);
                        return Err(e);
                    }
                }
            }
            BoundInput::TokensI32(ids) => {
                let mut bytes = Vec::with_capacity(ids.len() * 4);
                for &id in ids {
                    bytes.extend_from_slice(&id.to_le_bytes());
                }
                let ht = match HostTensor::from_raw(
                    TensorDesc::contiguous(vec![ids.len()], DType::I32),
                    bytes,
                ) {
                    Ok(ht) => ht,
                    Err(e) => {
                        release_ephemeral_raw(host, &ephemeral);
                        return Err(e);
                    }
                };
                let imp_res = host.borrow_mut().import_host_tensor(ht);
                match imp_res {
                    Ok((hid, _, _)) => {
                        ephemeral.push(hid);
                        handles.push(hid);
                    }
                    Err(e) => {
                        release_ephemeral_raw(host, &ephemeral);
                        return Err(e);
                    }
                }
            }
        }
    }
    Ok((handles, ephemeral))
}

pub(super) fn materialize_dynamic_inputs_raw<'r>(
    host: &SharedHost<'r>,
    dynamic: &[ResolvedDynamicInput],
    handles: &mut Vec<u64>,
    ephemeral: &mut Vec<u64>,
) -> AuthorResult<()> {
    for item in dynamic {
        let rec = match item {
            ResolvedDynamicInput::ScalarF32(v) => host.borrow_mut().create_scalar_f32(*v),
            ResolvedDynamicInput::ScalarI64(v) => host.borrow_mut().create_scalar_i64(*v),
            ResolvedDynamicInput::Tensor(ht) => host.borrow_mut().import_host_tensor(ht.clone()),
            ResolvedDynamicInput::Noise(spec) => host.borrow_mut().create_noise(spec),
        };
        match rec {
            Ok((hid, _, _)) => {
                ephemeral.push(hid);
                handles.push(hid);
            }
            Err(e) => {
                release_ephemeral_raw(host, ephemeral);
                ephemeral.clear();
                return Err(e);
            }
        }
    }
    Ok(())
}

pub(super) fn release_ephemeral_raw<'r>(host: &SharedHost<'r>, ephemeral: &[u64]) {
    let mut h = host.borrow_mut();
    for &hid in ephemeral {
        h.release_handle(hid);
    }
}
