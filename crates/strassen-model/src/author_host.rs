//! Host-owned `cr-434` execution bridge (`HostAuthorSession`) connecting [`RunCtx`] to
//! lifetime-branded [`strassen::prelude::Request<'r>`] without exposing `CudaExecBackend`,
//! `HardwareBudget`, `OomStepDownRunner`, or `PlanLadder` to model code.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

#![forbid(unsafe_code)]

use std::future::Future;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use strassen::Engine;
use strassen::adapter::LoraEpochDigest;
use strassen::author::facade::{SessionRequestHost, make_request};
use strassen::author::{
    AdapterOverlay, AuthorError, AuthorResult, AuthorSession, CheckpointWeightStore, HostTensor,
    OperationId, RequestSpec, WeightResolver, WeightSlot,
};
use strassen::exec::{
    BakedWeightCache, CostProfileStore, ExecError, GpuSkuKey, HardwareBudget, LiveBackendConfig,
    LiveExecBackend, PinnedDmaConfig, StagePrefetchItem, StagePrefetchPolicy, StagePrefetchQueue,
    StagePrefetchReport,
};
use strassen::prelude::{DType, Prompt, Request, TensorDesc};

use crate::ctx::RunCtx;
use crate::diffusion::{STAGE_ENCODING_PROMPT, STAGE_LOADING_TEXT_ENCODER};
use crate::error::{ModelError, Result};
use crate::text_encoder::{TextEncodeOutput, TextEncodeRequest};

const CTX_LORA_ADAPTER_NAME: &str = "__ctx_loras__";
const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const DEFAULT_TEXT_MAX_TOKENS: usize = 512;

struct NoopWake;

impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

fn map_author_error(err: AuthorError) -> ModelError {
    match err {
        AuthorError::Cancelled | AuthorError::Exec(ExecError::Cancelled) => ModelError::Cancelled,
        AuthorError::Strassen(e) => ModelError::from(e),
        other => ModelError::Execution(other.to_string()),
    }
}

fn sku_key_for_engine(engine: &Engine) -> GpuSkuKey {
    let raw = if engine.is_cuda() {
        format!("cuda-{:?}-sm{}", engine.arch(), engine.sm_count())
    } else {
        format!("host-{:?}-sm{}", engine.arch(), engine.sm_count())
    };
    GpuSkuKey::new(&raw, engine.arch()).with_current_sidecar_schema()
}

fn build_base_budget(
    engine: &Engine,
    vram_cap_bytes: Option<u64>,
    steps_hint: usize,
) -> HardwareBudget {
    let engine_budget = engine.vram_budget_bytes();
    let mem_total = engine.mem_info().map(|(_, total)| total).unwrap_or(0);
    let raw_usable = if engine_budget > 0 {
        engine_budget
    } else if mem_total > 0 {
        mem_total
    } else {
        DEFAULT_FALLBACK_VRAM_BYTES
    };
    let usable_vram_bytes = match vram_cap_bytes {
        Some(cap) if cap > 0 => raw_usable.min(cap),
        _ => raw_usable,
    };
    HardwareBudget {
        usable_vram_bytes,
        vram_cap_bytes,
        pcie_h2d_gbps: 25.0,
        steps: steps_hint.max(1),
        block_compute_ms_hint: 5.0,
    }
}

fn text_output_to_host_tensor(out: TextEncodeOutput) -> AuthorResult<HostTensor> {
    if let Some(bf16_bytes) = out.hidden_states_bf16 {
        HostTensor::from_raw(TensorDesc::contiguous(out.shape, DType::Bf16), bf16_bytes)
    } else {
        HostTensor::from_f32(&out.hidden_states, out.shape)
    }
}

/// Auxiliary metadata captured from the most recent [`Request::encode_text`] call on a
/// [`HostAuthorSession`] (e.g. VLM `image_pad_mask` and `attention_mask` for multi-reference DiTs).
#[derive(Debug, Clone, Default)]
pub struct TextEncodeMeta {
    pub shape: Vec<usize>,
    pub attention_mask: Option<Vec<u8>>,
    pub image_pad_mask: Option<Vec<bool>>,
    pub token_count: usize,
    pub hidden_states_f32: Option<Vec<f32>>,
}

/// Host-owned execution session stored inside a model's [`crate::ModelSession`] (`cr-434`).
///
/// Wraps [`AuthorSession`], [`CheckpointWeightStore`], [`BakedWeightCache`], and
/// [`CostProfileStore`] so models run end-to-end through [`Request<'r>`] with **zero** direct
/// access to `CudaExecBackend`, `HardwareBudget`, `OomStepDownRunner`, or `PlanLadder`.
pub struct HostAuthorSession {
    session: AuthorSession,
    store: Arc<CheckpointWeightStore>,
    baked_cache: Arc<BakedWeightCache>,
    cost_store: Arc<Mutex<CostProfileStore>>,
    sku_key: GpuSkuKey,
    default_slot: String,
    next_request_id: u64,
    last_ctx_lora_epoch: LoraEpochDigest,
    text_encode_template: Option<TextEncodeRequest>,
    text_encoder_warmed: Arc<AtomicBool>,
    last_text_encode_meta: Arc<Mutex<Option<TextEncodeMeta>>>,
    pending_prefetch: StagePrefetchQueue,
    prefetch_policy: StagePrefetchPolicy,
}

impl HostAuthorSession {
    /// Open a live CUDA-backed [`HostAuthorSession`] from `ctx` and `store`.
    ///
    /// - Enforces `require_cuda = true` (loudly refusing non-CUDA engines per `MF10`).
    /// - Attaches `ctx.process_group()` when running under distributed Ulysses SP.
    /// - Loads persistent per-GPU measured cost profiles via [`CostProfileStore::load_default`].
    /// - Enables CUDA Graphs, per-block Streaming Graphlets, and [`PinnedDmaConfig::default`].
    /// - Wires a bounded [`BakedWeightCache`] (with GPU LoRA baking on CUDA) onto `store`.
    pub fn open(ctx: &RunCtx<'_>, store: Arc<CheckpointWeightStore>) -> Result<Self> {
        Self::open_inner(ctx, store, true, CostProfileStore::load_default())
    }

    /// Open a live CUDA-backed [`HostAuthorSession`] from [`ModelPlugin::load_session`] where
    /// only `(engine, vram_cap_bytes, store)` are available (syncs per-request `ProcessGroup`,
    /// cancellation, `StepYieldGate`, and `ctx.loras()` automatically on every [`Self::run_request`]).
    pub fn open_for_engine(
        engine: Arc<Engine>,
        vram_cap_bytes: Option<u64>,
        store: Arc<CheckpointWeightStore>,
    ) -> Result<Self> {
        Self::open_engine_inner(
            engine,
            vram_cap_bytes,
            None,
            Arc::new(AtomicBool::new(false)),
            store,
            true,
            CostProfileStore::load_default(),
        )
    }

    fn open_inner(
        ctx: &RunCtx<'_>,
        store: Arc<CheckpointWeightStore>,
        require_cuda: bool,
        cost_profile_store: CostProfileStore,
    ) -> Result<Self> {
        let mut host = Self::open_engine_inner(
            Arc::clone(ctx.engine()),
            ctx.invoke_meta().vram_cap_bytes,
            ctx.process_group().cloned(),
            Arc::clone(ctx.cancellation()),
            store,
            require_cuda,
            cost_profile_store,
        )?;
        host.sync_ctx_loras(ctx)?;
        Ok(host)
    }

    fn open_engine_inner(
        engine: Arc<Engine>,
        vram_cap_bytes: Option<u64>,
        process_group: Option<Arc<strassen::engine::ProcessGroup>>,
        cancel: Arc<AtomicBool>,
        store: Arc<CheckpointWeightStore>,
        require_cuda: bool,
        cost_profile_store: CostProfileStore,
    ) -> Result<Self> {
        let config = LiveBackendConfig {
            enable_cuda_graphs: true,
            oom_limit_bytes: vram_cap_bytes,
        };
        let mut backend = if require_cuda {
            LiveExecBackend::with_config_cuda(Arc::clone(&engine), config)
                .map_err(|e| ModelError::Execution(e.to_string()))?
        } else {
            LiveExecBackend::with_config(Arc::clone(&engine), config)
        };
        backend.set_pinned_dma_config(PinnedDmaConfig::default());
        if let Some(pg) = process_group {
            backend.set_process_group(Some(pg));
        }

        let sku_key = sku_key_for_engine(&engine);
        let cost_store = Arc::new(Mutex::new(cost_profile_store));
        backend.apply_cost_profile(sku_key.clone(), Arc::clone(&cost_store));

        let baked_cache = Arc::new(BakedWeightCache::default());
        store.attach_baked_cache(Arc::clone(&baked_cache), Some(Arc::clone(&engine)));

        let base_budget = build_base_budget(&engine, vram_cap_bytes, 1);
        let calibrated = backend.calibrate_budget(None, base_budget);
        let spec =
            RequestSpec::new(1, OperationId::new("host", "open"), calibrated).with_cancel(cancel);
        let mut session = AuthorSession::with_backend(backend, spec);
        session.rebind_weights(Arc::clone(&store));

        Ok(Self {
            session,
            store,
            baked_cache,
            cost_store,
            sku_key,
            default_slot: WeightSlot::DEFAULT.to_owned(),
            next_request_id: 1,
            last_ctx_lora_epoch: LoraEpochDigest::ZERO,
            text_encode_template: None,
            text_encoder_warmed: Arc::new(AtomicBool::new(false)),
            last_text_encode_meta: Arc::new(Mutex::new(None)),
            pending_prefetch: StagePrefetchQueue::new(),
            prefetch_policy: StagePrefetchPolicy::default(),
        })
    }

    /// Borrow the underlying [`CheckpointWeightStore`] (for mounting checkpoints, overrides,
    /// or per-step dim-0 weight slices).
    #[inline]
    pub fn store(&self) -> &Arc<CheckpointWeightStore> {
        &self.store
    }

    /// Configure the default weight slot name used by `Ops<'g>` recordings inside [`Self::run_request`].
    pub fn with_default_slot(mut self, slot: impl Into<String>) -> Self {
        self.default_slot = slot.into();
        self
    }

    /// Update the default weight slot name used by `Ops<'g>` recordings inside [`Self::run_request`].
    pub fn set_default_slot(&mut self, slot: impl Into<String>) {
        self.default_slot = slot.into();
    }

    /// Configure an optional [`TextEncodeRequest`] template applied to [`Request::encode_text`]
    /// calls (`prompt.text` replaces the template's `prompt` field per call).
    pub fn with_text_encode_template(mut self, template: TextEncodeRequest) -> Self {
        self.text_encode_template = Some(template);
        self
    }

    /// Update or clear the [`TextEncodeRequest`] template applied to [`Request::encode_text`].
    pub fn set_text_encode_template(&mut self, template: Option<TextEncodeRequest>) {
        self.text_encode_template = template;
    }

    /// Shared handle populated on every [`Request::encode_text`] call with the encoder's auxiliary
    /// metadata (`shape`, `attention_mask`, `image_pad_mask`, `token_count`, and optional F32 tap).
    pub fn last_text_encode_meta_handle(&self) -> Arc<Mutex<Option<TextEncodeMeta>>> {
        Arc::clone(&self.last_text_encode_meta)
    }

    /// Whether the text encoder has already completed at least one cold-load encode on this session.
    #[inline]
    pub fn text_encoder_warmed(&self) -> bool {
        self.text_encoder_warmed.load(Ordering::Acquire)
    }

    /// Replace all active adapter overlays on this session's weight store.
    pub fn set_adapters(&mut self, overlay: impl Into<AdapterOverlay>) -> Result<u64> {
        self.session.set_adapters(overlay).map_err(map_author_error)
    }

    /// Push or update a named adapter overlay on this session's weight store.
    pub fn push_adapter(
        &mut self,
        name: impl Into<String>,
        overlay: impl Into<AdapterOverlay>,
    ) -> Result<u64> {
        self.session
            .push_adapter(name, overlay)
            .map_err(map_author_error)
    }

    /// Remove a named adapter overlay from this session's weight store.
    pub fn remove_adapter(&mut self, name: &str) -> Result<(bool, u64)> {
        self.session.remove_adapter(name).map_err(map_author_error)
    }

    /// Clear all active adapter overlays and reset cached baked LoRA entries.
    pub fn clear_adapters(&mut self) -> u64 {
        let digest = self.store.clear_adapters();
        self.session.rebind_weights(Arc::clone(&self.store));
        self.last_ctx_lora_epoch = LoraEpochDigest::ZERO;
        digest
    }

    /// Set the headroom policy used when draining queued stage prefetches during text encoding.
    pub fn set_stage_prefetch_policy(&mut self, policy: StagePrefetchPolicy) {
        self.prefetch_policy = policy;
    }

    /// Queue upcoming stage weights (e.g., DiT pinned prefix blocks) to be prefetched onto
    /// `copy_stream` via [`StagePrefetchQueue`] when [`Request::encode_text`] runs.
    pub fn queue_stage_prefetch(&mut self, items: impl IntoIterator<Item = StagePrefetchItem>) {
        for item in items {
            self.pending_prefetch.enqueue(item);
        }
    }

    /// Resolve weight sizes from `self.store()` for `(slot, key)` and enqueue them for overlapped
    /// prefetch onto `copy_stream` when [`Request::encode_text`] runs (`cr-429`).
    pub fn queue_stage_prefetch_keys<S: AsRef<str>>(&mut self, slot: &str, keys: &[S]) {
        for k in keys {
            let key = k.as_ref();
            if let Ok(meta) = self.store.resolve(slot, key) {
                self.pending_prefetch
                    .enqueue(StagePrefetchItem::new(slot, key, meta.bytes));
            }
        }
    }

    /// Clear any pending queued stage prefetch items.
    pub fn clear_stage_prefetch(&mut self) {
        self.pending_prefetch.clear();
    }

    /// Speculatively prefetch DiT prefix weights onto `copy_stream` via [`StagePrefetchQueue`]
    /// during prompt encoding, honoring VRAM headroom and `ctx.cancellation()` (`cr-429`).
    pub fn prefetch_di_t_prefix_during_encode(
        &mut self,
        ctx: &RunCtx<'_>,
        items: impl IntoIterator<Item = StagePrefetchItem>,
        policy: StagePrefetchPolicy,
    ) -> StagePrefetchReport {
        if let Some(cap) = ctx.invoke_meta().vram_cap_bytes {
            self.session.backend_mut().config_mut().oom_limit_bytes = Some(cap);
        }
        let _ = self.sync_ctx_loras(ctx);
        let mut queue = StagePrefetchQueue::new();
        for item in items {
            queue.enqueue(item);
        }
        self.session.backend_mut().prefetch_pinned_weights(
            &mut queue,
            policy,
            Some(ctx.cancellation().as_ref()),
        )
    }

    /// Resolve weight sizes from `self.store()` for `(slot, key)` and speculatively prefetch them
    /// during prompt encoding via [`Self::prefetch_di_t_prefix_during_encode`].
    pub fn prefetch_di_t_prefix_keys<S: AsRef<str>>(
        &mut self,
        ctx: &RunCtx<'_>,
        slot: &str,
        keys: &[S],
        policy: StagePrefetchPolicy,
    ) -> StagePrefetchReport {
        let items: Vec<StagePrefetchItem> = keys
            .iter()
            .filter_map(|k| {
                let key = k.as_ref();
                let meta = self.store.resolve(slot, key).ok()?;
                Some(StagePrefetchItem::new(slot, key, meta.bytes))
            })
            .collect();
        self.prefetch_di_t_prefix_during_encode(ctx, items, policy)
    }

    /// Execute an async `cr-434` model body through a fresh lifetime-branded [`Request<'r>`].
    ///
    /// Automatically:
    /// - Builds a calibrated `HardwareBudget` from `ctx.engine()`, `ctx.invoke_meta().vram_cap_bytes`,
    ///   and the bound [`CostProfileStore`].
    /// - Syncs `ctx.process_group()` (Ulysses SP), `ctx.loras()`, `ctx.cancellation()`,
    ///   `ctx.child_dispatcher()`, `ctx.wait_permit()`, `ctx.text_encoder()`, progress callbacks,
    ///   and queued [`StagePrefetchQueue`] DiT prefix prefetching during `req.encode_text`.
    /// - Keeps pinned weights warm on cancellation and atomically flushes measured cost profiles
    ///   after execution.
    pub fn run_request<T, F>(&mut self, ctx: &mut RunCtx<'_>, steps_hint: usize, f: F) -> Result<T>
    where
        F: for<'a, 'r> FnOnce(
            &'a mut Request<'r>,
        ) -> Pin<Box<dyn Future<Output = AuthorResult<T>> + 'a>>,
    {
        self.run_request_with(ctx, steps_hint, &(), |req, _| f(req))
    }

    /// Like [`Self::run_request`], also forwarding a borrowed environment reference `env` into the
    /// request closure with zero cloning.
    pub fn run_request_with<'env, E, T, F>(
        &mut self,
        ctx: &mut RunCtx<'_>,
        steps_hint: usize,
        env: &'env E,
        f: F,
    ) -> Result<T>
    where
        E: ?Sized,
        F: for<'a, 'r> FnOnce(
            &'a mut Request<'r>,
            &'a E,
        ) -> Pin<Box<dyn Future<Output = AuthorResult<T>> + 'a>>,
    {
        if ctx.is_cancelled() {
            return Err(ModelError::Cancelled);
        }

        self.sync_ctx_loras(ctx)?;

        let engine = Arc::clone(ctx.engine());
        let vram_cap_bytes = ctx.invoke_meta().vram_cap_bytes;
        let cancel = Arc::clone(ctx.cancellation());
        let child_dispatcher = ctx.child_dispatcher().cloned();
        let wait_permit = ctx.wait_permit().cloned();
        let process_group = ctx.process_group().cloned();
        let yield_gate = ctx.yield_gate().cloned();
        let tap_enabled = ctx.tap_enabled();

        {
            let backend = self.session.backend_mut();
            backend.config_mut().oom_limit_bytes = vram_cap_bytes;
            backend.set_process_group(process_group);
        }

        let base_budget = build_base_budget(&engine, vram_cap_bytes, steps_hint);
        let calibrated = self.session.backend().calibrate_budget(None, base_budget);

        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        let spec = RequestSpec::new(request_id, OperationId::new("host", "run"), calibrated)
            .with_cancel(cancel);
        self.session.set_request_spec(spec);

        let default_slot = self.default_slot.clone();
        let text_template = self.text_encode_template.clone();
        let te_warmed = Arc::clone(&self.text_encoder_warmed);
        let te_meta = Arc::clone(&self.last_text_encode_meta);
        *te_meta.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let prefetch_queue = std::mem::take(&mut self.pending_prefetch);
        let prefetch_policy = self.prefetch_policy;

        let res = {
            let (text_encoder, sink) = ctx.text_encoder_and_sink_mut();
            let sink_lock = Mutex::new(sink);
            let sink_for_te = &sink_lock;
            let sink_for_prog = &sink_lock;
            let mut host = SessionRequestHost::new(&mut self.session)
                .with_default_slot(default_slot)
                .with_text_encoder(move |prompt: &Prompt| {
                    let mut enc_req = text_template
                        .clone()
                        .unwrap_or_else(|| TextEncodeRequest::new("", DEFAULT_TEXT_MAX_TOKENS));
                    enc_req.prompt = prompt.text.clone();
                    let was_warmed = te_warmed.load(Ordering::Acquire);
                    let mut saw_loading = false;
                    let mut saw_encoding = false;
                    if !was_warmed {
                        sink_for_te
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .on_stage(STAGE_LOADING_TEXT_ENCODER);
                        saw_loading = true;
                    }
                    let (out, _tags) = text_encoder
                        .encode_with_tags_and_stage(&enc_req, &mut |stage| {
                            if stage.starts_with(STAGE_LOADING_TEXT_ENCODER) {
                                if saw_loading && stage == STAGE_LOADING_TEXT_ENCODER {
                                    return;
                                }
                                saw_loading = true;
                            }
                            if stage == STAGE_ENCODING_PROMPT {
                                saw_encoding = true;
                            }
                            sink_for_te
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .on_stage(stage);
                        })
                        .map_err(|e| match e {
                            ModelError::Cancelled => AuthorError::Cancelled,
                            other => AuthorError::InvalidOp {
                                op: "Request::encode_text".into(),
                                detail: other.to_string(),
                            },
                        })?;
                    if !saw_encoding {
                        sink_for_te
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .on_stage(STAGE_ENCODING_PROMPT);
                    }
                    te_warmed.store(true, Ordering::Release);
                    let meta = TextEncodeMeta {
                        shape: out.shape.clone(),
                        attention_mask: out.attention_mask.clone(),
                        image_pad_mask: out.image_pad_mask.clone(),
                        token_count: out.token_count,
                        hidden_states_f32: tap_enabled.then(|| out.to_f32_vec()),
                    };
                    *te_meta.lock().unwrap_or_else(|e| e.into_inner()) = Some(meta);
                    text_output_to_host_tensor(out)
                })
                .with_progress_cb(move |step, total, msg| {
                    let mut guard = sink_for_prog.lock().unwrap_or_else(|e| e.into_inner());
                    if step == 0 && total == 0 && !msg.is_empty() {
                        guard.on_stage(msg);
                    } else {
                        guard.on_progress(step, total, None);
                    }
                });
            if !prefetch_queue.is_empty() {
                host = host.with_prefetch_on_encode(prefetch_queue, prefetch_policy);
            }
            if let Some(gate) = yield_gate {
                host = host.with_yield_gate(gate);
            }
            if let Some(dispatcher) = child_dispatcher {
                host = host.with_child_dispatcher(dispatcher);
            }
            if let Some(permit) = wait_permit {
                host = host.with_wait_permit(permit);
            }
            let mut req = make_request(&mut host);
            let out = block_on(f(&mut req, env));
            drop(req);
            drop(host);
            out
        };

        if matches!(
            &res,
            Err(AuthorError::Cancelled | AuthorError::Exec(ExecError::Cancelled))
        ) {
            self.session.drain_ephemeral_keep_pinned();
        }
        let _ = self.flush_cost_profile();
        res.map_err(map_author_error)
    }

    /// Drain in-flight work and ephemeral arena/staging/prefetch buffers on Tier-2 yield while
    /// preserving warm pinned weights (`cr-434` §6 rule 6).
    pub fn drain_for_yield(&mut self) {
        self.session.drain_ephemeral_keep_pinned();
    }

    /// Release all GPU backing (arena, staging slots, prefetched weights, pinned weights) and
    /// clear the baked LoRA host cache on full session eviction / VRAM release.
    pub fn drain_all_for_release(&mut self) {
        self.session.drain_ephemeral();
        self.baked_cache.clear();
    }

    /// Atomically persist measured GPU H2D and per-block compute timings to [`CostProfileStore`].
    pub fn flush_cost_profile(&self) -> std::io::Result<()> {
        self.session.backend().flush_cost_profile()
    }

    /// Active canonical GPU SKU key used for persistent cost profile lookups.
    #[inline]
    pub fn gpu_sku_key(&self) -> &GpuSkuKey {
        &self.sku_key
    }

    /// Number of pinned weights currently resident on device.
    #[inline]
    pub fn resident_pinned_weight_count(&self) -> usize {
        self.session.backend().resident_pinned_weight_count()
    }

    /// Number of speculatively prefetched weights currently staged on device.
    #[inline]
    pub fn prefetched_weight_count(&self) -> usize {
        self.session.backend().prefetched_weight_count()
    }

    /// Snapshot of the host [`BakedWeightCache`] telemetry.
    pub fn baked_cache_stats(&self) -> strassen::exec::BakedWeightCacheStats {
        self.baked_cache.stats()
    }

    fn sync_ctx_loras(&mut self, ctx: &RunCtx<'_>) -> Result<()> {
        let loras = ctx.loras();
        let epoch = loras.epoch_digest();
        if epoch == self.last_ctx_lora_epoch {
            return Ok(());
        }
        if loras.is_empty() {
            let _ = self.remove_adapter(CTX_LORA_ADAPTER_NAME)?;
        } else {
            let _ = self.push_adapter(
                CTX_LORA_ADAPTER_NAME,
                AdapterOverlay::from_lora_set(Arc::clone(loras)),
            )?;
        }
        self.last_ctx_lora_epoch = epoch;
        // Touch cost store handle to keep field actively tracked on all targets.
        let _ = &self.cost_store;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctx::LocalRunHarness;
    use crate::text_encoder::TextEncoderService;
    use strassen::adapter::{LoraAdapter, LoraFormat, LoraLayerDelta, LoraSet};

    struct FixedTextEncoder;

    impl TextEncoderService for FixedTextEncoder {
        fn encode(&self, _req: &TextEncodeRequest) -> Result<TextEncodeOutput> {
            Ok(TextEncodeOutput {
                hidden_states: vec![1.0, 2.0, 3.0, 4.0],
                hidden_states_bf16: None,
                shape: vec![1, 4],
                attention_mask: Some(vec![1]),
                image_pad_mask: None,
                pooled: None,
                token_count: 1,
            })
        }
    }

    async fn run_linear_pipeline(
        req: &mut Request<'_>,
        prompt: Prompt,
    ) -> AuthorResult<HostTensor> {
        let cond = req.encode_text(&prompt).await?;
        let out = req
            .compute(&cond, |ops, x| ops.linear("proj", x, 4))
            .await?;
        req.readback(&out).await
    }

    #[test]
    fn open_refuses_cpu_engine_loudly_per_mf10() {
        let mut harness = LocalRunHarness::new();
        let ctx = harness.ctx().unwrap();
        let store = Arc::new(CheckpointWeightStore::new());
        let err = match HostAuthorSession::open(&ctx, store) {
            Ok(_) => panic!("HostAuthorSession::open must loudly refuse non-CUDA engines"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("CUDA execution required"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn host_author_session_bridges_request_encode_prefetch_adapters_yield_and_cost_profile() {
        let dir = tempfile::tempdir().unwrap();
        let profile_path = dir.path().join("gpu_cost_profiles.json");

        let mut harness = LocalRunHarness::new().with_text_encoder(FixedTextEncoder);
        let store = Arc::new(CheckpointWeightStore::new());
        // Identity 4x4 projection weight + prefetched DiT prefix weight.
        let mut eye = vec![0.0_f32; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        store
            .insert_f32("model", "proj.weight", [4, 4], &eye)
            .unwrap();
        store
            .insert_f32("model", "dit.block0.weight", [4, 4], &eye)
            .unwrap();

        let mut ctx = harness.ctx().unwrap();
        let mut host = HostAuthorSession::open_inner(
            &ctx,
            Arc::clone(&store),
            false,
            CostProfileStore::load(&profile_path),
        )
        .unwrap();

        // Queue DiT prefix prefetch to overlap with req.encode_text.
        host.queue_stage_prefetch([StagePrefetchItem::new("model", "dit.block0.weight", 64)]);

        let prompt = Prompt::from_text("a crisp lake");
        let out = host
            .run_request(&mut ctx, 4, move |req| {
                Box::pin(run_linear_pipeline(req, prompt))
            })
            .unwrap();
        assert_eq!(out.to_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(host.prefetched_weight_count(), 1);
        assert_eq!(host.resident_pinned_weight_count(), 1);
        assert!(
            profile_path.is_file(),
            "CostProfileStore must flush atomically"
        );

        // drain_for_yield releases ephemera/prefetch while keeping pinned weights warm!
        host.drain_for_yield();
        assert_eq!(host.resident_pinned_weight_count(), 1);
        assert_eq!(host.prefetched_weight_count(), 0);

        // Adapter push uses BakedWeightCache and updates output deterministically.
        let layer = LoraLayerDelta::new(
            "proj",
            4,
            4,
            1,
            1.0,
            vec![1.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0],
            None,
            LoraFormat::StandardLora,
        )
        .unwrap();
        let loras = Arc::new(LoraSet::empty().with_adapter(LoraAdapter::from_layers(
            "boost",
            LoraFormat::StandardLora,
            1.0,
            vec![layer],
        )));
        host.push_adapter("boost", loras).unwrap();

        let prompt2 = Prompt::from_text("boosted");
        let boosted = host
            .run_request_with(&mut ctx, 4, &prompt2, |req, p| {
                Box::pin(async move {
                    let cond = req.encode_text(p).await?;
                    let y = req
                        .compute(&cond, |ops, x| ops.linear("proj", x, 4))
                        .await?;
                    req.readback(&y).await
                })
            })
            .unwrap();
        assert_eq!(boosted.to_f32().unwrap(), vec![2.0, 2.0, 3.0, 4.0]);
        assert!(host.baked_cache_stats().bakes >= 1);
    }
}
