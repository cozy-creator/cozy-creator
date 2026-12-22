//! Host-owned `cr-434` execution bridge (`HostAuthorSession`) connecting [`RunCtx`] to
//! lifetime-branded [`strassen::prelude::Request<'r>`] without exposing `CudaExecBackend`,
//! `HardwareBudget`, `OomStepDownRunner`, or `PlanLadder` to model code.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero `cozy-runtime` dependency.

#![forbid(unsafe_code)]

use std::future::Future;
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use strassen::Engine;
use strassen::author::facade::{SessionRequestHost, make_request};
use strassen::author::{
    AdapterOverlay, AuthorError, AuthorResult, AuthorSession, CheckpointWeightStore, HostTensor,
    OperationId, RequestSpec, WeightSlot,
};
use strassen::exec::{
    BakedWeightCache, ExecError, HardwareBudget, LiveBackendConfig, LiveExecBackend,
    PinnedDmaConfig, compute_lora_set_digest,
};
use strassen::prelude::{DType, Prompt, Request, TensorDesc};

use crate::ctx::RunCtx;
use crate::error::{ModelError, Result};
use crate::text_encoder::{TextEncodeOutput, TextEncodeRequest};

const CTX_LORA_ADAPTER_NAME: &str = "__ctx_loras__";
const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 24 * 1024 * 1024 * 1024;
const DEFAULT_TEXT_MAX_TOKENS: usize = 512;

struct ThreadWake(std::thread::Thread);

impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

fn map_author_error(err: AuthorError) -> ModelError {
    match err {
        AuthorError::Cancelled | AuthorError::Exec(ExecError::Cancelled) => ModelError::Cancelled,
        AuthorError::ChildCancelled { call_index } => {
            ModelError::Execution(format!("child operation {call_index} cancelled"))
        }
        AuthorError::Strassen(e) => ModelError::from(e),
        other => ModelError::Execution(other.to_string()),
    }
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

/// Host-owned execution session stored inside a model's [`crate::ModelSession`] (`cr-434`).
///
/// Wraps [`AuthorSession`], [`CheckpointWeightStore`], and [`BakedWeightCache`] so models run
/// end-to-end through [`Request<'r>`] with **zero** direct access to `CudaExecBackend`,
/// `HardwareBudget`, `OomStepDownRunner`, or `PlanLadder`.
pub struct HostAuthorSession {
    session: AuthorSession,
    store: Arc<CheckpointWeightStore>,
    baked_cache: Arc<BakedWeightCache>,
    default_slot: String,
    next_request_id: u64,
    /// Explicit active `ctx.loras()` fingerprint (`None` before initial open sync so reopening a
    /// new session with no adapters on a reused store ALWAYS clears prior overlays & invalidates
    /// backend bindings; `cr-444` P0-1).
    active_adapter_fingerprint: Option<[u8; 32]>,
    text_encode_template: Option<TextEncodeRequest>,
}

impl HostAuthorSession {
    /// Open a live CUDA-backed [`HostAuthorSession`] from `ctx` and `store`.
    ///
    /// - Enforces `require_cuda = true` (loudly refusing non-CUDA engines per `MF10`).
    /// - Attaches `ctx.process_group()` when running under distributed Ulysses SP.
    /// - Enables CUDA Graphs, per-block Streaming Graphlets, and [`PinnedDmaConfig::default`].
    /// - Wires a bounded [`BakedWeightCache`] (with pre-Ready GPU LoRA baking on CUDA) onto `store`.
    pub fn open(ctx: &RunCtx<'_>, store: Arc<CheckpointWeightStore>) -> Result<Self> {
        Self::open_inner(ctx, store, true)
    }

    fn open_inner(
        ctx: &RunCtx<'_>,
        store: Arc<CheckpointWeightStore>,
        require_cuda: bool,
    ) -> Result<Self> {
        let engine = Arc::clone(ctx.engine());
        let config = LiveBackendConfig {
            enable_cuda_graphs: true,
            oom_limit_bytes: ctx.invoke_meta().vram_cap_bytes,
        };
        let mut backend = if require_cuda {
            LiveExecBackend::with_config_cuda(Arc::clone(&engine), config)
                .map_err(|e| ModelError::Execution(e.to_string()))?
        } else {
            LiveExecBackend::with_config(Arc::clone(&engine), config)
        };
        backend.set_pinned_dma_config(PinnedDmaConfig::default());
        if let Some(pg) = ctx.process_group() {
            backend.set_process_group(Some(Arc::clone(pg)));
        }

        let baked_cache = Arc::new(BakedWeightCache::default());
        store.attach_baked_cache(Arc::clone(&baked_cache), Some(Arc::clone(&engine)));

        let budget = build_base_budget(&engine, ctx.invoke_meta().vram_cap_bytes, 1);
        let spec = RequestSpec::new(1, OperationId::new("host", "open"), budget)
            .with_cancel(Arc::clone(ctx.cancellation()));
        let mut session = AuthorSession::with_backend(backend, spec);
        session.rebind_weights(Arc::clone(&store));

        let mut host = Self {
            session,
            store,
            baked_cache,
            default_slot: WeightSlot::DEFAULT.to_owned(),
            next_request_id: 1,
            active_adapter_fingerprint: None,
            text_encode_template: None,
        };
        host.sync_ctx_loras(ctx)?;
        Ok(host)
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

    /// Clear all active adapter overlays, reset cached baked LoRA entries for this store, and
    /// invalidate backend weight bindings.
    pub fn clear_adapters(&mut self) -> u64 {
        let digest = self.store.clear_adapters();
        self.session.rebind_weights(Arc::clone(&self.store));
        self.active_adapter_fingerprint = None;
        digest
    }

    /// Execute an async `cr-434` model body through a fresh lifetime-branded [`Request<'r>`].
    ///
    /// Automatically:
    /// - Builds a `HardwareBudget` from `ctx.engine()` and `ctx.invoke_meta().vram_cap_bytes`.
    /// - Syncs `ctx.process_group()` (Ulysses SP), `ctx.loras()`, `ctx.cancellation()`,
    ///   `ctx.child_dispatcher()`, `ctx.wait_permit()`, `ctx.text_encoder()`, and progress callbacks.
    /// - Settles request scratch (releasing ephemeral arena/staging buffers and request tensors)
    ///   on success, ordinary error, AND cancellation while keeping reusable pinned weights warm
    ///   (`cr-444` Standards #2).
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
            self.session.drain_ephemeral_keep_pinned();
            return Err(ModelError::Cancelled);
        }

        self.sync_ctx_loras(ctx)?;

        let engine = Arc::clone(ctx.engine());
        let vram_cap_bytes = ctx.invoke_meta().vram_cap_bytes;
        let cancel = Arc::clone(ctx.cancellation());
        let child_dispatcher = ctx.child_dispatcher().cloned();
        let wait_permit = ctx.wait_permit().cloned();
        let process_group = ctx.process_group().cloned();

        {
            let backend = self.session.backend_mut();
            backend.config_mut().oom_limit_bytes = vram_cap_bytes;
            backend.set_process_group(process_group);
        }

        let budget = build_base_budget(&engine, vram_cap_bytes, steps_hint);

        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        let spec = RequestSpec::new(request_id, OperationId::new("host", "run"), budget)
            .with_cancel(cancel);
        self.session.set_request_spec(spec);

        let default_slot = self.default_slot.clone();
        let text_template = self.text_encode_template.clone();

        let res = {
            let (text_encoder, sink) = ctx.text_encoder_and_sink_mut();
            let mut host = SessionRequestHost::new(&mut self.session)
                .with_default_slot(default_slot)
                .with_text_encoder(move |prompt: &Prompt| {
                    let mut enc_req = text_template
                        .clone()
                        .unwrap_or_else(|| TextEncodeRequest::new("", DEFAULT_TEXT_MAX_TOKENS));
                    enc_req.prompt = prompt.text.clone();
                    let out = text_encoder.encode(&enc_req).map_err(|e| match e {
                        ModelError::Cancelled => AuthorError::Cancelled,
                        other => AuthorError::InvalidOp {
                            op: "Request::encode_text".into(),
                            detail: other.to_string(),
                        },
                    })?;
                    text_output_to_host_tensor(out)
                })
                .with_progress_cb(move |step, total, _msg| {
                    sink.on_progress(step, total, None);
                });
            if let Some(dispatcher) = child_dispatcher {
                host = host.with_child_dispatcher(dispatcher);
            }
            if let Some(permit) = wait_permit {
                host = host.with_wait_permit(permit);
            }
            let mut req = make_request(&mut host);
            let out = block_on(f(&mut req, env));
            drop(req);
            out
        };

        // Settle request scratch (arena, staging, request handles) unconditionally on success,
        // ordinary error, AND cancellation while leaving reusable pinned weights intact (`cr-444` Standards #2).
        self.session.drain_ephemeral_keep_pinned();
        res.map_err(map_author_error)
    }

    /// Drain in-flight work and ephemeral arena/staging buffers on Tier-2 yield while preserving
    /// warm pinned weights (`cr-434` §6 rule 6).
    pub fn drain_for_yield(&mut self) {
        self.session.drain_ephemeral_keep_pinned();
    }

    /// Release all GPU backing (arena, staging slots, pinned weights) and clear the baked LoRA
    /// host cache on full session eviction / VRAM release.
    pub fn drain_all_for_release(&mut self) {
        self.session.drain_ephemeral();
        self.baked_cache.invalidate_source(self.store.source_id());
    }

    /// Number of pinned weights currently resident on device.
    #[inline]
    pub fn resident_pinned_weight_count(&self) -> usize {
        self.session.backend().resident_pinned_weight_count()
    }

    /// Snapshot of the host [`BakedWeightCache`] telemetry.
    pub fn baked_cache_stats(&self) -> strassen::exec::BakedWeightCacheStats {
        self.baked_cache.stats()
    }

    fn sync_ctx_loras(&mut self, ctx: &RunCtx<'_>) -> Result<()> {
        let loras = ctx.loras();
        let incoming_fp = compute_lora_set_digest(loras);
        let is_empty = loras.is_empty() || incoming_fp == [0u8; 32];

        // On initial session open (`None`), always reset any leftover overlays on a reused store
        // even when both initial and incoming epochs are zero (`cr-444` P0-1).
        if self.active_adapter_fingerprint.is_none() {
            if is_empty {
                self.store.clear_adapters();
                self.session.rebind_weights(Arc::clone(&self.store));
            } else {
                self.store.clear_adapters();
                let _ = self.push_adapter(
                    CTX_LORA_ADAPTER_NAME,
                    AdapterOverlay::from_lora_set(Arc::clone(loras)),
                )?;
            }
            self.active_adapter_fingerprint = Some(incoming_fp);
            return Ok(());
        }

        if self.active_adapter_fingerprint == Some(incoming_fp) {
            return Ok(());
        }

        if is_empty {
            let _ = self.remove_adapter(CTX_LORA_ADAPTER_NAME)?;
            self.session.rebind_weights(Arc::clone(&self.store));
        } else {
            let _ = self.push_adapter(
                CTX_LORA_ADAPTER_NAME,
                AdapterOverlay::from_lora_set(Arc::clone(loras)),
            )?;
        }
        self.active_adapter_fingerprint = Some(incoming_fp);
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
    fn host_author_session_bridges_request_clears_reopened_overlays_and_settles_scratch() {
        let mut harness = LocalRunHarness::new().with_text_encoder(FixedTextEncoder);
        let store = Arc::new(CheckpointWeightStore::new());
        let mut eye = vec![0.0_f32; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        store
            .insert_f32("model", "proj.weight", [4, 4], &eye)
            .unwrap();

        let mut ctx = harness.ctx().unwrap();
        let mut host = HostAuthorSession::open_inner(&ctx, Arc::clone(&store), false).unwrap();

        let prompt = Prompt::from_text("a crisp lake");
        let out = host
            .run_request(&mut ctx, 4, move |req| {
                Box::pin(run_linear_pipeline(req, prompt))
            })
            .unwrap();
        assert_eq!(out.to_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        // Request scratch settled on success while pinned weight stays warm!
        assert_eq!(host.resident_pinned_weight_count(), 1);
        assert_eq!(host.session.backend().allocated_arena_bytes(), 0);
        assert_eq!(host.session.tensor_store().live_tensor_count(), 0);

        // Request scratch also settles on ordinary error while keeping pinned weight warm.
        let err_res: Result<HostTensor> = host.run_request(&mut ctx, 4, |req| {
            Box::pin(async move {
                let x = req.import(HostTensor::from_f32(&[1.0; 4], [1, 4])?).await?;
                let _ = req.compute(&x, |ops, v| ops.linear("proj", v, 4)).await?;
                Err(AuthorError::InvalidOp {
                    op: "test_fail".into(),
                    detail: "intentional error".into(),
                })
            })
        });
        assert!(err_res.is_err());
        assert_eq!(host.resident_pinned_weight_count(), 1);
        assert_eq!(host.session.backend().allocated_arena_bytes(), 0);
        assert_eq!(host.session.tensor_store().live_tensor_count(), 0);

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
        drop(host);

        // Reopen Session B on the SAME store with empty ctx.loras() (both initial & incoming epochs 0):
        // MUST clear Session A's overlay and produce unadapted base output [1, 2, 3, 4]!
        let mut host_b = HostAuthorSession::open_inner(&ctx, Arc::clone(&store), false).unwrap();
        let prompt3 = Prompt::from_text("clean session b");
        let clean = host_b
            .run_request(&mut ctx, 4, move |req| {
                Box::pin(run_linear_pipeline(req, prompt3))
            })
            .unwrap();
        assert_eq!(
            clean.to_f32().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0],
            "reopening session B with no adapters must clear prior session A overlay"
        );
    }

    #[test]
    fn parking_block_on_wakes_cleanly_and_child_cancelled_never_cancels_parent() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        // 1. Verify parking `block_on` parks the thread until woken by a background thread.
        struct DelayedReady {
            ready: Arc<AtomicBool>,
            waker: Arc<Mutex<Option<Waker>>>,
        }
        impl Future for DelayedReady {
            type Output = u32;
            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u32> {
                if self.ready.load(Ordering::Acquire) {
                    return Poll::Ready(77);
                }
                *self.waker.lock().unwrap() = Some(cx.waker().clone());
                if self.ready.load(Ordering::Acquire) {
                    Poll::Ready(77)
                } else {
                    Poll::Pending
                }
            }
        }
        let ready = Arc::new(AtomicBool::new(false));
        let waker_slot: Arc<Mutex<Option<Waker>>> = Arc::new(Mutex::new(None));
        let (r2, w2) = (Arc::clone(&ready), Arc::clone(&waker_slot));
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            r2.store(true, Ordering::Release);
            if let Some(w) = w2.lock().unwrap().take() {
                w.wake();
            }
        });
        assert_eq!(block_on(DelayedReady { ready, waker: waker_slot }), 77);
        t.join().unwrap();

        // 2. ChildCancelled must NOT map to ModelError::Cancelled (only parent Cancelled does).
        assert!(matches!(
            map_author_error(AuthorError::Cancelled),
            ModelError::Cancelled
        ));
        assert!(matches!(
            map_author_error(AuthorError::ChildCancelled { call_index: 3 }),
            ModelError::Execution(ref msg) if msg.contains("child operation 3 cancelled")
        ));
    }
}
