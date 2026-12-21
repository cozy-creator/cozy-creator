//! Lock-free, CUDA-graph-accurate runtime kernel & graph dispatch telemetry (`strassen::telemetry`).
//!
//! Records every actual GPU attention backend launch, exact-layer override, cuDNN/policy fallback,
//! GEMM backend dispatch, and `StepGraph` warmup/capture/replay/invalidation/fallback event using
//! relaxed atomics so steady-state execution incurs zero locks and zero heap allocations.
//!
//! Captured `StepGraph` entries record the exact delta of attention and GEMM dispatches executed
//! during stream capture and credit them back on every `CUgraphExec` replay so telemetry stays
//! accurate even when 98% of steps replay captured CUDA graphs.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

/// Snapshot of cumulative GPU kernel & graph dispatch counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchSnapshot {
    // Attention kernels actually executed
    pub attn_cudnn9: u64,
    pub attn_cudnn9_gqa: u64,
    pub attn_cudnn9_causal: u64,
    pub attn_cudnn9_fallback_fa2: u64,
    pub attn_fa2_mma: u64,
    pub attn_fa2_causal_d128: u64,
    pub attn_fa2_fp16: u64,
    pub attn_fa2_scalar: u64,
    pub attn_tiled_single_head: u64,
    pub attn_conv_vae_sdpa: u64,
    pub attn_int8_dense: u64,
    pub attn_sage2_fp8: u64,
    pub attn_fp8_dense: u64,
    pub attn_sol_int8: u64,
    pub attn_sol_wgmma: u64,
    pub attn_sol_fp8: u64,
    pub attn_na3d: u64,
    // Attention policy & override metadata
    pub attn_exact_layer_overrides: u64,
    pub attn_prefix_exact_calls: u64,
    pub attn_policy_fallbacks: u64,
    // GEMM kernels actually executed
    pub gemm_int8_mma_sync: u64,
    pub gemm_int8_tma_wgmma: u64,
    pub gemm_int8_tma_tcgen05: u64,
    pub gemm_int8_gemv: u64,
    pub gemm_fp8_rowwise_tma: u64,
    pub gemm_fp8_rowwise_mma: u64,
    pub gemm_fp8_rowwise_cublas: u64,
    pub gemm_fp8_tensorwise: u64,
    pub gemm_svdq_nvfp4: u64,
    pub gemm_nvfp4: u64,
    pub gemm_w4a8_fused: u64,
    pub gemm_cublas_bf16: u64,
    pub gemm_cublas_fp16: u64,
    pub gemm_cublas_f32: u64,
    // StepGraph lifecycle events
    pub graph_warmups: u64,
    pub graph_captures: u64,
    pub graph_replays: u64,
    pub graph_eager_runs: u64,
    pub graph_invalidations: u64,
    pub graph_capture_fallbacks: u64,
    // StepCache (FirstBlockCache / EasyCache) hit/miss counters
    pub stepcache_hits: u64,
    pub stepcache_misses: u64,
    // Ulysses multi-GPU exchange counters (rank 0, `cr-396` UL-13)
    pub ulysses_exchanges: u64,
    pub ulysses_exchange_us: u64,
    // cuDNN plan compilation & cache counters (`P1.6`; never re-credited on CUDA graph replay)
    pub cudnn_compile_us: u64,
    pub cudnn_compiles: u64,
    pub cudnn_cache_hits: u64,
    pub cudnn_disk_hits: u64,
    /// Stage-2 planned vendor/SDPA kernel counts bound to the active invocation (`B1`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub planned_kernel_counts: BTreeMap<String, usize>,
}

/// Subset of `DispatchSnapshot` representing GPU kernels inside a captured `StepGraph`
/// (credited back on every graph replay).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CapturedKernelOps {
    pub attn_cudnn9: u64,
    pub attn_cudnn9_gqa: u64,
    pub attn_cudnn9_causal: u64,
    pub attn_cudnn9_fallback_fa2: u64,
    pub attn_fa2_mma: u64,
    pub attn_fa2_causal_d128: u64,
    pub attn_fa2_fp16: u64,
    pub attn_fa2_scalar: u64,
    pub attn_tiled_single_head: u64,
    pub attn_conv_vae_sdpa: u64,
    pub attn_int8_dense: u64,
    pub attn_sage2_fp8: u64,
    pub attn_fp8_dense: u64,
    pub attn_sol_int8: u64,
    pub attn_sol_wgmma: u64,
    pub attn_sol_fp8: u64,
    pub attn_na3d: u64,
    pub attn_exact_layer_overrides: u64,
    pub attn_prefix_exact_calls: u64,
    pub attn_policy_fallbacks: u64,
    pub gemm_int8_mma_sync: u64,
    pub gemm_int8_tma_wgmma: u64,
    pub gemm_int8_tma_tcgen05: u64,
    pub gemm_int8_gemv: u64,
    pub gemm_fp8_rowwise_tma: u64,
    pub gemm_fp8_rowwise_mma: u64,
    pub gemm_fp8_rowwise_cublas: u64,
    pub gemm_fp8_tensorwise: u64,
    pub gemm_svdq_nvfp4: u64,
    pub gemm_nvfp4: u64,
    pub gemm_w4a8_fused: u64,
    pub gemm_cublas_bf16: u64,
    pub gemm_cublas_fp16: u64,
    pub gemm_cublas_f32: u64,
}

impl CapturedKernelOps {
    pub(crate) fn from_delta(before: DispatchSnapshot, after: DispatchSnapshot) -> Self {
        let d = after.saturating_sub(before);
        Self {
            attn_cudnn9: d.attn_cudnn9,
            attn_cudnn9_gqa: d.attn_cudnn9_gqa,
            attn_cudnn9_causal: d.attn_cudnn9_causal,
            attn_cudnn9_fallback_fa2: d.attn_cudnn9_fallback_fa2,
            attn_fa2_mma: d.attn_fa2_mma,
            attn_fa2_causal_d128: d.attn_fa2_causal_d128,
            attn_fa2_fp16: d.attn_fa2_fp16,
            attn_fa2_scalar: d.attn_fa2_scalar,
            attn_tiled_single_head: d.attn_tiled_single_head,
            attn_conv_vae_sdpa: d.attn_conv_vae_sdpa,
            attn_int8_dense: d.attn_int8_dense,
            attn_sage2_fp8: d.attn_sage2_fp8,
            attn_fp8_dense: d.attn_fp8_dense,
            attn_sol_int8: d.attn_sol_int8,
            attn_sol_wgmma: d.attn_sol_wgmma,
            attn_sol_fp8: d.attn_sol_fp8,
            attn_na3d: d.attn_na3d,
            attn_exact_layer_overrides: d.attn_exact_layer_overrides,
            attn_prefix_exact_calls: d.attn_prefix_exact_calls,
            attn_policy_fallbacks: d.attn_policy_fallbacks,
            gemm_int8_mma_sync: d.gemm_int8_mma_sync,
            gemm_int8_tma_wgmma: d.gemm_int8_tma_wgmma,
            gemm_int8_tma_tcgen05: d.gemm_int8_tma_tcgen05,
            gemm_int8_gemv: d.gemm_int8_gemv,
            gemm_fp8_rowwise_tma: d.gemm_fp8_rowwise_tma,
            gemm_fp8_rowwise_mma: d.gemm_fp8_rowwise_mma,
            gemm_fp8_rowwise_cublas: d.gemm_fp8_rowwise_cublas,
            gemm_fp8_tensorwise: d.gemm_fp8_tensorwise,
            gemm_svdq_nvfp4: d.gemm_svdq_nvfp4,
            gemm_nvfp4: d.gemm_nvfp4,
            gemm_w4a8_fused: d.gemm_w4a8_fused,
            gemm_cublas_bf16: d.gemm_cublas_bf16,
            gemm_cublas_fp16: d.gemm_cublas_fp16,
            gemm_cublas_f32: d.gemm_cublas_f32,
        }
    }

    pub(crate) fn credit_replay(&self) {
        self.credit_to(&GLOBAL);
        ACTIVE_SCOPE.with(|cell| {
            if let Some(ref scope) = *cell.borrow() {
                self.credit_to(scope);
            }
        });
    }

    fn credit_to(&self, target: &AtomicCounters) {
        macro_rules! add_if_nz {
            ($atomic:expr, $val:expr) => {
                if $val > 0 {
                    $atomic.fetch_add($val, Ordering::Relaxed);
                }
            };
        }
        add_if_nz!(target.attn_cudnn9, self.attn_cudnn9);
        add_if_nz!(target.attn_cudnn9_gqa, self.attn_cudnn9_gqa);
        add_if_nz!(target.attn_cudnn9_causal, self.attn_cudnn9_causal);
        add_if_nz!(target.attn_cudnn9_fallback_fa2, self.attn_cudnn9_fallback_fa2);
        add_if_nz!(target.attn_fa2_mma, self.attn_fa2_mma);
        add_if_nz!(target.attn_fa2_causal_d128, self.attn_fa2_causal_d128);
        add_if_nz!(target.attn_fa2_fp16, self.attn_fa2_fp16);
        add_if_nz!(target.attn_fa2_scalar, self.attn_fa2_scalar);
        add_if_nz!(target.attn_tiled_single_head, self.attn_tiled_single_head);
        add_if_nz!(target.attn_conv_vae_sdpa, self.attn_conv_vae_sdpa);
        add_if_nz!(target.attn_int8_dense, self.attn_int8_dense);
        add_if_nz!(target.attn_sage2_fp8, self.attn_sage2_fp8);
        add_if_nz!(target.attn_fp8_dense, self.attn_fp8_dense);
        add_if_nz!(target.attn_sol_int8, self.attn_sol_int8);
        add_if_nz!(target.attn_sol_wgmma, self.attn_sol_wgmma);
        add_if_nz!(target.attn_sol_fp8, self.attn_sol_fp8);
        add_if_nz!(target.attn_na3d, self.attn_na3d);
        add_if_nz!(
            target.attn_exact_layer_overrides,
            self.attn_exact_layer_overrides
        );
        add_if_nz!(target.attn_prefix_exact_calls, self.attn_prefix_exact_calls);
        add_if_nz!(target.attn_policy_fallbacks, self.attn_policy_fallbacks);
        add_if_nz!(target.gemm_int8_mma_sync, self.gemm_int8_mma_sync);
        add_if_nz!(target.gemm_int8_tma_wgmma, self.gemm_int8_tma_wgmma);
        add_if_nz!(target.gemm_int8_tma_tcgen05, self.gemm_int8_tma_tcgen05);
        add_if_nz!(target.gemm_int8_gemv, self.gemm_int8_gemv);
        add_if_nz!(target.gemm_fp8_rowwise_tma, self.gemm_fp8_rowwise_tma);
        add_if_nz!(target.gemm_fp8_rowwise_mma, self.gemm_fp8_rowwise_mma);
        add_if_nz!(target.gemm_fp8_rowwise_cublas, self.gemm_fp8_rowwise_cublas);
        add_if_nz!(target.gemm_fp8_tensorwise, self.gemm_fp8_tensorwise);
        add_if_nz!(target.gemm_svdq_nvfp4, self.gemm_svdq_nvfp4);
        add_if_nz!(target.gemm_nvfp4, self.gemm_nvfp4);
        add_if_nz!(target.gemm_w4a8_fused, self.gemm_w4a8_fused);
        add_if_nz!(target.gemm_cublas_bf16, self.gemm_cublas_bf16);
        add_if_nz!(target.gemm_cublas_fp16, self.gemm_cublas_fp16);
        add_if_nz!(target.gemm_cublas_f32, self.gemm_cublas_f32);
    }
}

struct AtomicCounters {
    attn_cudnn9: AtomicU64,
    attn_cudnn9_gqa: AtomicU64,
    attn_cudnn9_causal: AtomicU64,
    attn_cudnn9_fallback_fa2: AtomicU64,
    attn_fa2_mma: AtomicU64,
    attn_fa2_causal_d128: AtomicU64,
    attn_fa2_fp16: AtomicU64,
    attn_fa2_scalar: AtomicU64,
    attn_tiled_single_head: AtomicU64,
    attn_conv_vae_sdpa: AtomicU64,
    attn_int8_dense: AtomicU64,
    attn_sage2_fp8: AtomicU64,
    attn_fp8_dense: AtomicU64,
    attn_sol_int8: AtomicU64,
    attn_sol_wgmma: AtomicU64,
    attn_sol_fp8: AtomicU64,
    attn_na3d: AtomicU64,
    attn_exact_layer_overrides: AtomicU64,
    attn_prefix_exact_calls: AtomicU64,
    attn_policy_fallbacks: AtomicU64,
    gemm_int8_mma_sync: AtomicU64,
    gemm_int8_tma_wgmma: AtomicU64,
    gemm_int8_tma_tcgen05: AtomicU64,
    gemm_int8_gemv: AtomicU64,
    gemm_fp8_rowwise_tma: AtomicU64,
    gemm_fp8_rowwise_mma: AtomicU64,
    gemm_fp8_rowwise_cublas: AtomicU64,
    gemm_fp8_tensorwise: AtomicU64,
    gemm_svdq_nvfp4: AtomicU64,
    gemm_nvfp4: AtomicU64,
    gemm_w4a8_fused: AtomicU64,
    gemm_cublas_bf16: AtomicU64,
    gemm_cublas_fp16: AtomicU64,
    gemm_cublas_f32: AtomicU64,
    graph_warmups: AtomicU64,
    graph_captures: AtomicU64,
    graph_replays: AtomicU64,
    graph_eager_runs: AtomicU64,
    graph_invalidations: AtomicU64,
    graph_capture_fallbacks: AtomicU64,
    stepcache_hits: AtomicU64,
    stepcache_misses: AtomicU64,
    ulysses_exchanges: AtomicU64,
    ulysses_exchange_us: AtomicU64,
    cudnn_compile_us: AtomicU64,
    cudnn_compiles: AtomicU64,
    cudnn_cache_hits: AtomicU64,
    cudnn_disk_hits: AtomicU64,
    planned_kernel_counts: Mutex<BTreeMap<String, usize>>,
}

impl AtomicCounters {
    const fn new() -> Self {
        Self {
            attn_cudnn9: AtomicU64::new(0),
            attn_cudnn9_gqa: AtomicU64::new(0),
            attn_cudnn9_causal: AtomicU64::new(0),
            attn_cudnn9_fallback_fa2: AtomicU64::new(0),
            attn_fa2_mma: AtomicU64::new(0),
            attn_fa2_causal_d128: AtomicU64::new(0),
            attn_fa2_fp16: AtomicU64::new(0),
            attn_fa2_scalar: AtomicU64::new(0),
            attn_tiled_single_head: AtomicU64::new(0),
            attn_conv_vae_sdpa: AtomicU64::new(0),
            attn_int8_dense: AtomicU64::new(0),
            attn_sage2_fp8: AtomicU64::new(0),
            attn_fp8_dense: AtomicU64::new(0),
            attn_sol_int8: AtomicU64::new(0),
            attn_sol_wgmma: AtomicU64::new(0),
            attn_sol_fp8: AtomicU64::new(0),
            attn_na3d: AtomicU64::new(0),
            attn_exact_layer_overrides: AtomicU64::new(0),
            attn_prefix_exact_calls: AtomicU64::new(0),
            attn_policy_fallbacks: AtomicU64::new(0),
            gemm_int8_mma_sync: AtomicU64::new(0),
            gemm_int8_tma_wgmma: AtomicU64::new(0),
            gemm_int8_tma_tcgen05: AtomicU64::new(0),
            gemm_int8_gemv: AtomicU64::new(0),
            gemm_fp8_rowwise_tma: AtomicU64::new(0),
            gemm_fp8_rowwise_mma: AtomicU64::new(0),
            gemm_fp8_rowwise_cublas: AtomicU64::new(0),
            gemm_fp8_tensorwise: AtomicU64::new(0),
            gemm_svdq_nvfp4: AtomicU64::new(0),
            gemm_nvfp4: AtomicU64::new(0),
            gemm_w4a8_fused: AtomicU64::new(0),
            gemm_cublas_bf16: AtomicU64::new(0),
            gemm_cublas_fp16: AtomicU64::new(0),
            gemm_cublas_f32: AtomicU64::new(0),
            graph_warmups: AtomicU64::new(0),
            graph_captures: AtomicU64::new(0),
            graph_replays: AtomicU64::new(0),
            graph_eager_runs: AtomicU64::new(0),
            graph_invalidations: AtomicU64::new(0),
            graph_capture_fallbacks: AtomicU64::new(0),
            stepcache_hits: AtomicU64::new(0),
            stepcache_misses: AtomicU64::new(0),
            ulysses_exchanges: AtomicU64::new(0),
            ulysses_exchange_us: AtomicU64::new(0),
            cudnn_compile_us: AtomicU64::new(0),
            cudnn_compiles: AtomicU64::new(0),
            cudnn_cache_hits: AtomicU64::new(0),
            cudnn_disk_hits: AtomicU64::new(0),
            planned_kernel_counts: Mutex::new(BTreeMap::new()),
        }
    }
    fn snapshot(&self) -> DispatchSnapshot {
        DispatchSnapshot {
            attn_cudnn9: self.attn_cudnn9.load(Ordering::Relaxed),
            attn_cudnn9_gqa: self.attn_cudnn9_gqa.load(Ordering::Relaxed),
            attn_cudnn9_causal: self.attn_cudnn9_causal.load(Ordering::Relaxed),
            attn_cudnn9_fallback_fa2: self.attn_cudnn9_fallback_fa2.load(Ordering::Relaxed),
            attn_fa2_mma: self.attn_fa2_mma.load(Ordering::Relaxed),
            attn_fa2_causal_d128: self.attn_fa2_causal_d128.load(Ordering::Relaxed),
            attn_fa2_fp16: self.attn_fa2_fp16.load(Ordering::Relaxed),
            attn_fa2_scalar: self.attn_fa2_scalar.load(Ordering::Relaxed),
            attn_tiled_single_head: self.attn_tiled_single_head.load(Ordering::Relaxed),
            attn_conv_vae_sdpa: self.attn_conv_vae_sdpa.load(Ordering::Relaxed),
            attn_int8_dense: self.attn_int8_dense.load(Ordering::Relaxed),
            attn_sage2_fp8: self.attn_sage2_fp8.load(Ordering::Relaxed),
            attn_fp8_dense: self.attn_fp8_dense.load(Ordering::Relaxed),
            attn_sol_int8: self.attn_sol_int8.load(Ordering::Relaxed),
            attn_sol_wgmma: self.attn_sol_wgmma.load(Ordering::Relaxed),
            attn_sol_fp8: self.attn_sol_fp8.load(Ordering::Relaxed),
            attn_na3d: self.attn_na3d.load(Ordering::Relaxed),
            attn_exact_layer_overrides: self.attn_exact_layer_overrides.load(Ordering::Relaxed),
            attn_prefix_exact_calls: self.attn_prefix_exact_calls.load(Ordering::Relaxed),
            attn_policy_fallbacks: self.attn_policy_fallbacks.load(Ordering::Relaxed),
            gemm_int8_mma_sync: self.gemm_int8_mma_sync.load(Ordering::Relaxed),
            gemm_int8_tma_wgmma: self.gemm_int8_tma_wgmma.load(Ordering::Relaxed),
            gemm_int8_tma_tcgen05: self.gemm_int8_tma_tcgen05.load(Ordering::Relaxed),
            gemm_int8_gemv: self.gemm_int8_gemv.load(Ordering::Relaxed),
            gemm_fp8_rowwise_tma: self.gemm_fp8_rowwise_tma.load(Ordering::Relaxed),
            gemm_fp8_rowwise_mma: self.gemm_fp8_rowwise_mma.load(Ordering::Relaxed),
            gemm_fp8_rowwise_cublas: self.gemm_fp8_rowwise_cublas.load(Ordering::Relaxed),
            gemm_fp8_tensorwise: self.gemm_fp8_tensorwise.load(Ordering::Relaxed),
            gemm_svdq_nvfp4: self.gemm_svdq_nvfp4.load(Ordering::Relaxed),
            gemm_nvfp4: self.gemm_nvfp4.load(Ordering::Relaxed),
            gemm_w4a8_fused: self.gemm_w4a8_fused.load(Ordering::Relaxed),
            gemm_cublas_bf16: self.gemm_cublas_bf16.load(Ordering::Relaxed),
            gemm_cublas_fp16: self.gemm_cublas_fp16.load(Ordering::Relaxed),
            gemm_cublas_f32: self.gemm_cublas_f32.load(Ordering::Relaxed),
            graph_warmups: self.graph_warmups.load(Ordering::Relaxed),
            graph_captures: self.graph_captures.load(Ordering::Relaxed),
            graph_replays: self.graph_replays.load(Ordering::Relaxed),
            graph_eager_runs: self.graph_eager_runs.load(Ordering::Relaxed),
            graph_invalidations: self.graph_invalidations.load(Ordering::Relaxed),
            graph_capture_fallbacks: self.graph_capture_fallbacks.load(Ordering::Relaxed),
            stepcache_hits: self.stepcache_hits.load(Ordering::Relaxed),
            stepcache_misses: self.stepcache_misses.load(Ordering::Relaxed),
            ulysses_exchanges: self.ulysses_exchanges.load(Ordering::Relaxed),
            ulysses_exchange_us: self.ulysses_exchange_us.load(Ordering::Relaxed),
            cudnn_compile_us: self.cudnn_compile_us.load(Ordering::Relaxed),
            cudnn_compiles: self.cudnn_compiles.load(Ordering::Relaxed),
            cudnn_cache_hits: self.cudnn_cache_hits.load(Ordering::Relaxed),
            cudnn_disk_hits: self.cudnn_disk_hits.load(Ordering::Relaxed),
            planned_kernel_counts: self.planned_kernel_counts.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        }
    }
}

static GLOBAL: AtomicCounters = AtomicCounters::new();

thread_local! {
    static ACTIVE_SCOPE: RefCell<Option<Arc<AtomicCounters>>> = const { RefCell::new(None) };
}

/// Shareable handle to a per-invocation telemetry counter set (`UL-13`, Codex §10).
///
/// Clone and call [`Self::enter`] on spawned worker/Ulysses follower threads so every rank's
/// kernel dispatches aggregate into the parent invocation's counters without cross-contaminating
/// concurrent lanes in the shared daemon.
#[derive(Clone)]
pub struct TelemetryScopeHandle {
    counters: Arc<AtomicCounters>,
}

impl Default for TelemetryScopeHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryScopeHandle {
    /// Allocate a fresh zeroed per-invocation counter set.
    pub fn new() -> Self {
        Self {
            counters: Arc::new(AtomicCounters::new()),
        }
    }

    /// Attach this counter set to the current thread until the returned guard is dropped.
    pub fn enter(&self) -> TelemetryScopeGuard {
        let active = Arc::clone(&self.counters);
        let prev = ACTIVE_SCOPE.with(|cell| cell.borrow_mut().replace(Arc::clone(&active)));
        TelemetryScopeGuard {
            prev,
            active,
            _not_send: std::marker::PhantomData,
        }
    }

    /// Read all counters accumulated in this scope so far.
    pub fn snapshot(&self) -> DispatchSnapshot {
        self.counters.snapshot()
    }
}

/// RAII guard attaching a per-invocation [`TelemetryScopeHandle`] to the current thread (`UL-13`).
///
/// Restores any enclosing thread-local scope on `Drop` so nested scopes compose cleanly.
#[must_use = "dropping TelemetryScopeGuard immediately detaches the scoped telemetry counters"]
pub struct TelemetryScopeGuard {
    prev: Option<Arc<AtomicCounters>>,
    active: Arc<AtomicCounters>,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl TelemetryScopeGuard {
    /// Return a cloneable handle that spawned helper/follower threads can [`TelemetryScopeHandle::enter`].
    pub fn handle(&self) -> TelemetryScopeHandle {
        TelemetryScopeHandle {
            counters: Arc::clone(&self.active),
        }
    }

    /// Read all counters accumulated in this invocation's scope so far.
    pub fn snapshot(&self) -> DispatchSnapshot {
        self.active.snapshot()
    }
}

impl Drop for TelemetryScopeGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_SCOPE.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Create a fresh per-invocation telemetry scope and attach it to the current thread (`UL-13`).
pub fn enter_scope() -> TelemetryScopeGuard {
    TelemetryScopeHandle::new().enter()
}

/// Return a cloneable handle to the current thread's active telemetry scope, if any.
pub fn current_scope() -> Option<TelemetryScopeHandle> {
    ACTIVE_SCOPE.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|c| TelemetryScopeHandle {
                counters: Arc::clone(c),
            })
    })
}

/// Snapshot the current thread's active telemetry scope when present, falling back to [`GLOBAL`]
/// when no invocation scope is active (used by `StepGraph` capture deltas so concurrent lanes
/// never pollute each other's `CapturedKernelOps`).
pub fn snapshot_current() -> DispatchSnapshot {
    ACTIVE_SCOPE.with(|cell| match *cell.borrow() {
        Some(ref scope) => scope.snapshot(),
        None => GLOBAL.snapshot(),
    })
}

/// Capture a snapshot of all cumulative process-wide GPU dispatch counters.
pub fn snapshot() -> DispatchSnapshot {
    GLOBAL.snapshot()
}

impl DispatchSnapshot {
    /// Compute the per-call delta `self - before`.
    pub fn saturating_sub(self, before: Self) -> Self {
        Self {
            attn_cudnn9: self.attn_cudnn9.saturating_sub(before.attn_cudnn9),
            attn_cudnn9_gqa: self.attn_cudnn9_gqa.saturating_sub(before.attn_cudnn9_gqa),
            attn_cudnn9_causal: self.attn_cudnn9_causal.saturating_sub(before.attn_cudnn9_causal),
            attn_cudnn9_fallback_fa2: self
                .attn_cudnn9_fallback_fa2
                .saturating_sub(before.attn_cudnn9_fallback_fa2),
            attn_fa2_mma: self.attn_fa2_mma.saturating_sub(before.attn_fa2_mma),
            attn_fa2_causal_d128: self
                .attn_fa2_causal_d128
                .saturating_sub(before.attn_fa2_causal_d128),
            attn_fa2_fp16: self.attn_fa2_fp16.saturating_sub(before.attn_fa2_fp16),
            attn_fa2_scalar: self.attn_fa2_scalar.saturating_sub(before.attn_fa2_scalar),
            attn_tiled_single_head: self
                .attn_tiled_single_head
                .saturating_sub(before.attn_tiled_single_head),
            attn_conv_vae_sdpa: self.attn_conv_vae_sdpa.saturating_sub(before.attn_conv_vae_sdpa),
            attn_int8_dense: self.attn_int8_dense.saturating_sub(before.attn_int8_dense),
            attn_sage2_fp8: self.attn_sage2_fp8.saturating_sub(before.attn_sage2_fp8),
            attn_fp8_dense: self.attn_fp8_dense.saturating_sub(before.attn_fp8_dense),
            attn_sol_int8: self.attn_sol_int8.saturating_sub(before.attn_sol_int8),
            attn_sol_wgmma: self.attn_sol_wgmma.saturating_sub(before.attn_sol_wgmma),
            attn_sol_fp8: self.attn_sol_fp8.saturating_sub(before.attn_sol_fp8),
            attn_na3d: self.attn_na3d.saturating_sub(before.attn_na3d),
            attn_exact_layer_overrides: self
                .attn_exact_layer_overrides
                .saturating_sub(before.attn_exact_layer_overrides),
            attn_prefix_exact_calls: self
                .attn_prefix_exact_calls
                .saturating_sub(before.attn_prefix_exact_calls),
            attn_policy_fallbacks: self
                .attn_policy_fallbacks
                .saturating_sub(before.attn_policy_fallbacks),
            gemm_int8_mma_sync: self.gemm_int8_mma_sync.saturating_sub(before.gemm_int8_mma_sync),
            gemm_int8_tma_wgmma: self
                .gemm_int8_tma_wgmma
                .saturating_sub(before.gemm_int8_tma_wgmma),
            gemm_int8_tma_tcgen05: self
                .gemm_int8_tma_tcgen05
                .saturating_sub(before.gemm_int8_tma_tcgen05),
            gemm_int8_gemv: self.gemm_int8_gemv.saturating_sub(before.gemm_int8_gemv),
            gemm_fp8_rowwise_tma: self
                .gemm_fp8_rowwise_tma
                .saturating_sub(before.gemm_fp8_rowwise_tma),
            gemm_fp8_rowwise_mma: self
                .gemm_fp8_rowwise_mma
                .saturating_sub(before.gemm_fp8_rowwise_mma),
            gemm_fp8_rowwise_cublas: self
                .gemm_fp8_rowwise_cublas
                .saturating_sub(before.gemm_fp8_rowwise_cublas),
            gemm_fp8_tensorwise: self
                .gemm_fp8_tensorwise
                .saturating_sub(before.gemm_fp8_tensorwise),
            gemm_svdq_nvfp4: self.gemm_svdq_nvfp4.saturating_sub(before.gemm_svdq_nvfp4),
            gemm_nvfp4: self.gemm_nvfp4.saturating_sub(before.gemm_nvfp4),
            gemm_w4a8_fused: self.gemm_w4a8_fused.saturating_sub(before.gemm_w4a8_fused),
            gemm_cublas_bf16: self.gemm_cublas_bf16.saturating_sub(before.gemm_cublas_bf16),
            gemm_cublas_fp16: self.gemm_cublas_fp16.saturating_sub(before.gemm_cublas_fp16),
            gemm_cublas_f32: self.gemm_cublas_f32.saturating_sub(before.gemm_cublas_f32),
            graph_warmups: self.graph_warmups.saturating_sub(before.graph_warmups),
            graph_captures: self.graph_captures.saturating_sub(before.graph_captures),
            graph_replays: self.graph_replays.saturating_sub(before.graph_replays),
            graph_eager_runs: self.graph_eager_runs.saturating_sub(before.graph_eager_runs),
            graph_invalidations: self
                .graph_invalidations
                .saturating_sub(before.graph_invalidations),
            graph_capture_fallbacks: self
                .graph_capture_fallbacks
                .saturating_sub(before.graph_capture_fallbacks),
            stepcache_hits: self.stepcache_hits.saturating_sub(before.stepcache_hits),
            stepcache_misses: self.stepcache_misses.saturating_sub(before.stepcache_misses),
            ulysses_exchanges: self.ulysses_exchanges.saturating_sub(before.ulysses_exchanges),
            ulysses_exchange_us: self
                .ulysses_exchange_us
                .saturating_sub(before.ulysses_exchange_us),
            cudnn_compile_us: self.cudnn_compile_us.saturating_sub(before.cudnn_compile_us),
            cudnn_compiles: self.cudnn_compiles.saturating_sub(before.cudnn_compiles),
            cudnn_cache_hits: self.cudnn_cache_hits.saturating_sub(before.cudnn_cache_hits),
            cudnn_disk_hits: self.cudnn_disk_hits.saturating_sub(before.cudnn_disk_hits),
            planned_kernel_counts: self.planned_kernel_counts,
        }
    }

    /// Wall-clock milliseconds spent building/compiling cuDNN plans on cache miss (`0.0` on warm hits/replays).
    #[inline] pub fn cudnn_compile_ms(&self) -> f64 { (self.cudnn_compile_us as f64) / 1000.0 }

    /// Return all non-zero `(name, count)` attention kernel counts in canonical order.
    pub fn attention_counts(&self) -> Vec<(&'static str, u64)> {
        [
            ("cudnn", self.attn_cudnn9),
            ("cudnn-gqa", self.attn_cudnn9_gqa),
            ("cudnn-causal", self.attn_cudnn9_causal),
            ("flash-attention", self.attn_fa2_mma),
            ("flash-attention-d128-causal", self.attn_fa2_causal_d128),
            ("fp16-accum", self.attn_fa2_fp16),
            ("flash-attention-scalar", self.attn_fa2_scalar),
            ("tiled-single-head", self.attn_tiled_single_head),
            ("conv-vae-sdpa", self.attn_conv_vae_sdpa),
            ("int8-mma", self.attn_int8_dense),
            ("int8-fp8-wgmma", self.attn_sage2_fp8),
            ("fp8-tcgen05", self.attn_fp8_dense),
            ("block-sparse-int8-mma", self.attn_sol_int8),
            ("block-sparse-int8-fp8-wgmma", self.attn_sol_wgmma),
            ("block-sparse-fp8-tcgen05", self.attn_sol_fp8),
            ("na3d", self.attn_na3d),
        ]
        .into_iter()
        .filter(|&(_, c)| c > 0)
        .collect()
    }

    /// Return all non-zero `(name, count)` GEMM kernel counts in canonical order.
    pub fn gemm_counts(&self) -> Vec<(&'static str, u64)> {
        [
            ("int8-mma-sync", self.gemm_int8_mma_sync),
            ("int8-tma-wgmma", self.gemm_int8_tma_wgmma),
            ("int8-tma-tcgen05", self.gemm_int8_tma_tcgen05),
            ("int8-gemv", self.gemm_int8_gemv),
            ("fp8-rowwise-tma", self.gemm_fp8_rowwise_tma),
            ("fp8-rowwise-mma", self.gemm_fp8_rowwise_mma),
            ("fp8-rowwise-cublas", self.gemm_fp8_rowwise_cublas),
            ("fp8-tensorwise", self.gemm_fp8_tensorwise),
            ("svdq-nvfp4", self.gemm_svdq_nvfp4),
            ("nvfp4", self.gemm_nvfp4),
            ("w4a8-fused", self.gemm_w4a8_fused),
            ("cublas-bf16", self.gemm_cublas_bf16),
            ("cublas-fp16", self.gemm_cublas_fp16),
            ("cublas-f32", self.gemm_cublas_f32),
        ]
        .into_iter()
        .filter(|&(_, c)| c > 0)
        .collect()
    }

    /// Total attention calls recorded across all backends.
    #[inline]
    pub fn total_attention_calls(&self) -> u64 {
        self.attn_cudnn9
            + self.attn_cudnn9_gqa
            + self.attn_cudnn9_causal
            + self.attn_fa2_mma
            + self.attn_fa2_causal_d128
            + self.attn_fa2_fp16
            + self.attn_fa2_scalar
            + self.attn_tiled_single_head
            + self.attn_conv_vae_sdpa
            + self.attn_int8_dense
            + self.attn_sage2_fp8
            + self.attn_fp8_dense
            + self.attn_sol_int8
            + self.attn_sol_wgmma
            + self.attn_sol_fp8
            + self.attn_na3d
    }

    /// Total lossy 8-bit dense or Sol block-sparse attention calls executed.
    #[inline]
    pub fn total_fast_attention_calls(&self) -> u64 {
        self.attn_int8_dense
            + self.attn_sage2_fp8
            + self.attn_fp8_dense
            + self.attn_sol_int8
            + self.attn_sol_wgmma
            + self.attn_sol_fp8
    }

    /// Total lossless 16-bit dense attention calls executed.
    #[inline]
    pub fn total_exact_attention_calls(&self) -> u64 {
        self.attn_cudnn9
            + self.attn_cudnn9_gqa
            + self.attn_cudnn9_causal
            + self.attn_fa2_mma
            + self.attn_fa2_causal_d128
            + self.attn_fa2_fp16
            + self.attn_fa2_scalar
            + self.attn_tiled_single_head
            + self.attn_conv_vae_sdpa
            + self.attn_na3d
    }

    /// Verify whether an explicit `attention_kernel` pin string (e.g. `"profile=fast"`,
    /// `"profile=quality"`, `"cudnn"`, `"flash-attention"`, `"int8-mma"`, `"block-sparse-int8-mma"`,
    /// `"transformer=int8-mma"`) was actually served by at least one executed GPU attention call.
    pub fn pin_was_applied(&self, pin: &str) -> bool {
        let pin = pin.trim();
        if pin.is_empty() || self.total_attention_calls() == 0 {
            return false;
        }
        let (scope, val) = match pin.split_once('=') {
            Some((s, v)) => (s.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase()),
            None => (String::new(), pin.to_ascii_lowercase()),
        };
        if scope == "profile" {
            return match val.as_str() {
                "fast" | "aggressive" => self.total_fast_attention_calls() > 0,
                "quality" | "exact" => {
                    self.total_exact_attention_calls() > 0 && self.total_fast_attention_calls() == 0
                }
                _ => false,
            };
        }
        match val.as_str() {
            "auto" => self.total_attention_calls() > 0,
            "cudnn" => (self.attn_cudnn9 + self.attn_cudnn9_gqa + self.attn_cudnn9_causal) > 0,
            "flash-attention" => {
                (self.attn_fa2_mma + self.attn_fa2_causal_d128 + self.attn_fa2_scalar) > 0
            }
            "fp16-accum" => self.attn_fa2_fp16 > 0,
            "int8-mma" => self.attn_int8_dense > 0,
            "int8-fp8-wgmma" => self.attn_sage2_fp8 > 0,
            "fp8-tcgen05" => self.attn_fp8_dense > 0,
            "block-sparse-int8-mma" => self.attn_sol_int8 > 0,
            "block-sparse-int8-fp8-wgmma" => self.attn_sol_wgmma > 0,
            "block-sparse-fp8-tcgen05" => self.attn_sol_fp8 > 0,
            "na3d" => self.attn_na3d > 0,
            _ => false,
        }
    }
}

#[inline]
fn bump_counter(field: fn(&AtomicCounters) -> &AtomicU64, delta: u64) {
    field(&GLOBAL).fetch_add(delta, Ordering::Relaxed);
    ACTIVE_SCOPE.with(|cell| {
        if let Some(ref scope) = *cell.borrow() {
            field(scope).fetch_add(delta, Ordering::Relaxed);
        }
    });
}

// Crate-internal fast atomic increment helpers (update both `GLOBAL` and active per-invoke scope)
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_cudnn9() {
    bump_counter(|c| &c.attn_cudnn9, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_cudnn9_gqa() {
    bump_counter(|c| &c.attn_cudnn9_gqa, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_cudnn9_causal() {
    bump_counter(|c| &c.attn_cudnn9_causal, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_cudnn9_fallback_fa2() {
    bump_counter(|c| &c.attn_cudnn9_fallback_fa2, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fa2_mma() {
    bump_counter(|c| &c.attn_fa2_mma, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fa2_causal_d128() {
    bump_counter(|c| &c.attn_fa2_causal_d128, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fa2_fp16() {
    bump_counter(|c| &c.attn_fa2_fp16, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fa2_scalar() {
    bump_counter(|c| &c.attn_fa2_scalar, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_tiled_single_head() {
    bump_counter(|c| &c.attn_tiled_single_head, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_conv_vae_sdpa() {
    bump_counter(|c| &c.attn_conv_vae_sdpa, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_int8_dense() {
    bump_counter(|c| &c.attn_int8_dense, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_sage2_fp8() {
    bump_counter(|c| &c.attn_sage2_fp8, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fp8_dense() {
    bump_counter(|c| &c.attn_fp8_dense, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_sol_int8() {
    bump_counter(|c| &c.attn_sol_int8, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_sol_wgmma() {
    bump_counter(|c| &c.attn_sol_wgmma, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_sol_fp8() {
    bump_counter(|c| &c.attn_sol_fp8, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]

pub(crate) fn inc_attn_na3d() {
    bump_counter(|c| &c.attn_na3d, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_exact_layer_override() {
    bump_counter(|c| &c.attn_exact_layer_overrides, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_prefix_exact() {
    bump_counter(|c| &c.attn_prefix_exact_calls, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_policy_fallback() {
    bump_counter(|c| &c.attn_policy_fallbacks, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_int8_mma_sync() {
    bump_counter(|c| &c.gemm_int8_mma_sync, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_int8_tma_wgmma() {
    bump_counter(|c| &c.gemm_int8_tma_wgmma, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_int8_tma_tcgen05() {
    bump_counter(|c| &c.gemm_int8_tma_tcgen05, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_int8_gemv() {
    bump_counter(|c| &c.gemm_int8_gemv, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_fp8_rowwise_tma() {
    bump_counter(|c| &c.gemm_fp8_rowwise_tma, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_fp8_rowwise_mma() {
    bump_counter(|c| &c.gemm_fp8_rowwise_mma, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_fp8_rowwise_cublas() {
    bump_counter(|c| &c.gemm_fp8_rowwise_cublas, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_fp8_tensorwise() {
    bump_counter(|c| &c.gemm_fp8_tensorwise, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_svdq_nvfp4() {
    bump_counter(|c| &c.gemm_svdq_nvfp4, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_nvfp4() {
    bump_counter(|c| &c.gemm_nvfp4, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_w4a8_fused() {
    bump_counter(|c| &c.gemm_w4a8_fused, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_cublas_bf16() {
    bump_counter(|c| &c.gemm_cublas_bf16, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_cublas_fp16() {
    bump_counter(|c| &c.gemm_cublas_fp16, 1);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_cublas_f32() {
    bump_counter(|c| &c.gemm_cublas_f32, 1);
}
#[inline]
pub(crate) fn inc_graph_warmup() {
    bump_counter(|c| &c.graph_warmups, 1);
}
#[inline]
pub(crate) fn inc_graph_capture() {
    bump_counter(|c| &c.graph_captures, 1);
}
#[inline]
pub(crate) fn inc_graph_replay() {
    bump_counter(|c| &c.graph_replays, 1);
}
#[inline]
pub(crate) fn inc_graph_eager() {
    bump_counter(|c| &c.graph_eager_runs, 1);
}
#[inline]
pub(crate) fn inc_graph_invalidation(n: u64) {
    if n > 0 {
        bump_counter(|c| &c.graph_invalidations, n);
    }
}
#[inline]
pub(crate) fn inc_graph_capture_fallback() {
    bump_counter(|c| &c.graph_capture_fallbacks, 1);
}
#[inline]
pub(crate) fn inc_stepcache_hit() {
    bump_counter(|c| &c.stepcache_hits, 1);
}
#[inline]
pub(crate) fn inc_stepcache_miss() {
    bump_counter(|c| &c.stepcache_misses, 1);
}
/// Record admitted Stage-2 `planned_kernel_counts` in the active telemetry scope (`B1`).
pub fn record_planned_kernel_counts(counts: &BTreeMap<String, usize>) {
    if counts.is_empty() { return; }
    ACTIVE_SCOPE.with(|cell| {
        if let Some(ref scope) = *cell.borrow() {
            *scope.planned_kernel_counts.lock().unwrap_or_else(|e| e.into_inner()) = counts.clone();
        }
    });
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn record_ulysses_exchange_us(us: u64) {
    bump_counter(|c| &c.ulysses_exchanges, 1);
    bump_counter(|c| &c.ulysses_exchange_us, us);
}

/// Record real cuDNN plan compile/build wall-clock microseconds and cache hit/miss deltas (`P1.6`).
#[inline] pub fn record_cudnn_compile(compile_us: u64, compiles: u64, cache_hits: u64, disk_hits: u64) {
    if compile_us > 0 { bump_counter(|c| &c.cudnn_compile_us, compile_us); }
    if compiles > 0 { bump_counter(|c| &c.cudnn_compiles, compiles); }
    if cache_hits > 0 { bump_counter(|c| &c.cudnn_cache_hits, cache_hits); }
    if disk_hits > 0 { bump_counter(|c| &c.cudnn_disk_hits, disk_hits); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Barrier, Condvar, Mutex};

    #[test]
    fn cudnn_compile_telemetry_tracks_real_ms_isolates_scopes_and_excludes_graph_replays() {
        let scope = enter_scope();
        record_cudnn_compile(0, 0, 1, 0); let warm = scope.snapshot();
        assert_eq!((warm.cudnn_compile_ms(), warm.cudnn_cache_hits, warm.cudnn_compiles), (0.0, 1, 0));
        record_cudnn_compile(12_500, 1, 0, 0); let cold = scope.snapshot();
        assert!((cold.cudnn_compile_ms() - 12.5).abs() < 1e-6 && cold.cudnn_compiles == 1);
        CapturedKernelOps::from_delta(warm.clone(), cold.clone()).credit_replay();
        let other = std::thread::spawn(|| { let s = enter_scope(); record_cudnn_compile(50_000, 0, 0, 1); s.snapshot() }).join().unwrap();
        assert!((other.cudnn_compile_ms() - 50.0).abs() < 1e-6 && other.cudnn_disk_hits == 1 && scope.snapshot().cudnn_compile_us == cold.cudnn_compile_us);
    }

    #[test]
    fn per_key_inflight_compile_never_stalls_unrelated_key_cache_hit() {
        type Slot = (Mutex<Option<u64>>, Condvar);
        type Cache = Mutex<(HashMap<&'static str, u64>, HashMap<&'static str, Arc<Slot>>)>;
        fn get_or_build<F: FnOnce() -> u64>(c: &Cache, k: &'static str, f: F) -> u64 {
            let slot = { let mut g = c.lock().unwrap(); if let Some(&v) = g.0.get(k) { return v; } g.1.get(k).cloned().map(Err).unwrap_or_else(|| { let s = Arc::new((Mutex::new(None), Condvar::new())); g.1.insert(k, Arc::clone(&s)); Ok(s) }) };
            match slot {
                Err(s) => { let mut d = s.0.lock().unwrap(); while d.is_none() { d = s.1.wait(d).unwrap(); } d.unwrap() }
                Ok(s) => { let v = f(); { let mut g = c.lock().unwrap(); g.0.insert(k, v); g.1.remove(k); } *s.0.lock().unwrap() = Some(v); s.1.notify_all(); v }
            }
        }
        let (cache, enter, release, calls) = (Arc::new(Mutex::new((HashMap::from([("key_b", 42)]), HashMap::new()))), Arc::new(Barrier::new(2)), Arc::new(Barrier::new(2)), Arc::new(AtomicU64::new(0)));
        let (c1, e1, r1, n1, c2, n2) = (Arc::clone(&cache), Arc::clone(&enter), Arc::clone(&release), Arc::clone(&calls), Arc::clone(&cache), Arc::clone(&calls));
        let t_a = std::thread::spawn(move || get_or_build(&c1, "key_a", || { n1.fetch_add(1, Ordering::Relaxed); e1.wait(); r1.wait(); 99 }));
        enter.wait(); assert_eq!(get_or_build(&cache, "key_b", || unreachable!()), 42);
        let t_a2 = std::thread::spawn(move || get_or_build(&c2, "key_a", || { n2.fetch_add(1, Ordering::Relaxed); 100 }));
        release.wait(); assert_eq!((t_a.join().unwrap(), t_a2.join().unwrap(), calls.load(Ordering::Relaxed)), (99, 99, 1));
    }
}
