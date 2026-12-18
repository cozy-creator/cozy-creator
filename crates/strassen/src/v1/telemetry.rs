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

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Snapshot of cumulative GPU kernel & graph dispatch counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchSnapshot {
    // Attention kernels actually executed
    pub attn_cudnn9: u64,
    pub attn_cudnn9_gqa: u64,
    pub attn_cudnn9_causal: u64,
    pub attn_cudnn9_fallback_fa2: u64,
    pub attn_fa2_mma: u64,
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
    pub attn_attn4: u64,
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
    pub attn_attn4: u64,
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
            attn_attn4: d.attn_attn4,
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
        macro_rules! add_if_nz {
            ($atomic:expr, $val:expr) => {
                if $val > 0 {
                    $atomic.fetch_add($val, Ordering::Relaxed);
                }
            };
        }
        add_if_nz!(GLOBAL.attn_cudnn9, self.attn_cudnn9);
        add_if_nz!(GLOBAL.attn_cudnn9_gqa, self.attn_cudnn9_gqa);
        add_if_nz!(GLOBAL.attn_cudnn9_causal, self.attn_cudnn9_causal);
        add_if_nz!(GLOBAL.attn_cudnn9_fallback_fa2, self.attn_cudnn9_fallback_fa2);
        add_if_nz!(GLOBAL.attn_fa2_mma, self.attn_fa2_mma);
        add_if_nz!(GLOBAL.attn_fa2_fp16, self.attn_fa2_fp16);
        add_if_nz!(GLOBAL.attn_fa2_scalar, self.attn_fa2_scalar);
        add_if_nz!(GLOBAL.attn_tiled_single_head, self.attn_tiled_single_head);
        add_if_nz!(GLOBAL.attn_conv_vae_sdpa, self.attn_conv_vae_sdpa);
        add_if_nz!(GLOBAL.attn_int8_dense, self.attn_int8_dense);
        add_if_nz!(GLOBAL.attn_sage2_fp8, self.attn_sage2_fp8);
        add_if_nz!(GLOBAL.attn_fp8_dense, self.attn_fp8_dense);
        add_if_nz!(GLOBAL.attn_sol_int8, self.attn_sol_int8);
        add_if_nz!(GLOBAL.attn_sol_wgmma, self.attn_sol_wgmma);
        add_if_nz!(GLOBAL.attn_sol_fp8, self.attn_sol_fp8);
        add_if_nz!(GLOBAL.attn_attn4, self.attn_attn4);
        add_if_nz!(GLOBAL.attn_na3d, self.attn_na3d);
        add_if_nz!(GLOBAL.attn_exact_layer_overrides, self.attn_exact_layer_overrides);
        add_if_nz!(GLOBAL.attn_prefix_exact_calls, self.attn_prefix_exact_calls);
        add_if_nz!(GLOBAL.attn_policy_fallbacks, self.attn_policy_fallbacks);
        add_if_nz!(GLOBAL.gemm_int8_mma_sync, self.gemm_int8_mma_sync);
        add_if_nz!(GLOBAL.gemm_int8_tma_wgmma, self.gemm_int8_tma_wgmma);
        add_if_nz!(GLOBAL.gemm_int8_tma_tcgen05, self.gemm_int8_tma_tcgen05);
        add_if_nz!(GLOBAL.gemm_int8_gemv, self.gemm_int8_gemv);
        add_if_nz!(GLOBAL.gemm_fp8_rowwise_tma, self.gemm_fp8_rowwise_tma);
        add_if_nz!(GLOBAL.gemm_fp8_rowwise_mma, self.gemm_fp8_rowwise_mma);
        add_if_nz!(GLOBAL.gemm_fp8_rowwise_cublas, self.gemm_fp8_rowwise_cublas);
        add_if_nz!(GLOBAL.gemm_fp8_tensorwise, self.gemm_fp8_tensorwise);
        add_if_nz!(GLOBAL.gemm_svdq_nvfp4, self.gemm_svdq_nvfp4);
        add_if_nz!(GLOBAL.gemm_nvfp4, self.gemm_nvfp4);
        add_if_nz!(GLOBAL.gemm_w4a8_fused, self.gemm_w4a8_fused);
        add_if_nz!(GLOBAL.gemm_cublas_bf16, self.gemm_cublas_bf16);
        add_if_nz!(GLOBAL.gemm_cublas_fp16, self.gemm_cublas_fp16);
        add_if_nz!(GLOBAL.gemm_cublas_f32, self.gemm_cublas_f32);
    }
}

struct AtomicCounters {
    attn_cudnn9: AtomicU64,
    attn_cudnn9_gqa: AtomicU64,
    attn_cudnn9_causal: AtomicU64,
    attn_cudnn9_fallback_fa2: AtomicU64,
    attn_fa2_mma: AtomicU64,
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
    attn_attn4: AtomicU64,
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
}

impl AtomicCounters {
    const fn new() -> Self {
        Self {
            attn_cudnn9: AtomicU64::new(0),
            attn_cudnn9_gqa: AtomicU64::new(0),
            attn_cudnn9_causal: AtomicU64::new(0),
            attn_cudnn9_fallback_fa2: AtomicU64::new(0),
            attn_fa2_mma: AtomicU64::new(0),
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
            attn_attn4: AtomicU64::new(0),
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
        }
    }
}

static GLOBAL: AtomicCounters = AtomicCounters::new();

/// Capture a snapshot of all cumulative GPU dispatch counters.
pub fn snapshot() -> DispatchSnapshot {
    DispatchSnapshot {
        attn_cudnn9: GLOBAL.attn_cudnn9.load(Ordering::Relaxed),
        attn_cudnn9_gqa: GLOBAL.attn_cudnn9_gqa.load(Ordering::Relaxed),
        attn_cudnn9_causal: GLOBAL.attn_cudnn9_causal.load(Ordering::Relaxed),
        attn_cudnn9_fallback_fa2: GLOBAL.attn_cudnn9_fallback_fa2.load(Ordering::Relaxed),
        attn_fa2_mma: GLOBAL.attn_fa2_mma.load(Ordering::Relaxed),
        attn_fa2_fp16: GLOBAL.attn_fa2_fp16.load(Ordering::Relaxed),
        attn_fa2_scalar: GLOBAL.attn_fa2_scalar.load(Ordering::Relaxed),
        attn_tiled_single_head: GLOBAL.attn_tiled_single_head.load(Ordering::Relaxed),
        attn_conv_vae_sdpa: GLOBAL.attn_conv_vae_sdpa.load(Ordering::Relaxed),
        attn_int8_dense: GLOBAL.attn_int8_dense.load(Ordering::Relaxed),
        attn_sage2_fp8: GLOBAL.attn_sage2_fp8.load(Ordering::Relaxed),
        attn_fp8_dense: GLOBAL.attn_fp8_dense.load(Ordering::Relaxed),
        attn_sol_int8: GLOBAL.attn_sol_int8.load(Ordering::Relaxed),
        attn_sol_wgmma: GLOBAL.attn_sol_wgmma.load(Ordering::Relaxed),
        attn_sol_fp8: GLOBAL.attn_sol_fp8.load(Ordering::Relaxed),
        attn_attn4: GLOBAL.attn_attn4.load(Ordering::Relaxed),
        attn_na3d: GLOBAL.attn_na3d.load(Ordering::Relaxed),
        attn_exact_layer_overrides: GLOBAL.attn_exact_layer_overrides.load(Ordering::Relaxed),
        attn_prefix_exact_calls: GLOBAL.attn_prefix_exact_calls.load(Ordering::Relaxed),
        attn_policy_fallbacks: GLOBAL.attn_policy_fallbacks.load(Ordering::Relaxed),
        gemm_int8_mma_sync: GLOBAL.gemm_int8_mma_sync.load(Ordering::Relaxed),
        gemm_int8_tma_wgmma: GLOBAL.gemm_int8_tma_wgmma.load(Ordering::Relaxed),
        gemm_int8_tma_tcgen05: GLOBAL.gemm_int8_tma_tcgen05.load(Ordering::Relaxed),
        gemm_int8_gemv: GLOBAL.gemm_int8_gemv.load(Ordering::Relaxed),
        gemm_fp8_rowwise_tma: GLOBAL.gemm_fp8_rowwise_tma.load(Ordering::Relaxed),
        gemm_fp8_rowwise_mma: GLOBAL.gemm_fp8_rowwise_mma.load(Ordering::Relaxed),
        gemm_fp8_rowwise_cublas: GLOBAL.gemm_fp8_rowwise_cublas.load(Ordering::Relaxed),
        gemm_fp8_tensorwise: GLOBAL.gemm_fp8_tensorwise.load(Ordering::Relaxed),
        gemm_svdq_nvfp4: GLOBAL.gemm_svdq_nvfp4.load(Ordering::Relaxed),
        gemm_nvfp4: GLOBAL.gemm_nvfp4.load(Ordering::Relaxed),
        gemm_w4a8_fused: GLOBAL.gemm_w4a8_fused.load(Ordering::Relaxed),
        gemm_cublas_bf16: GLOBAL.gemm_cublas_bf16.load(Ordering::Relaxed),
        gemm_cublas_fp16: GLOBAL.gemm_cublas_fp16.load(Ordering::Relaxed),
        gemm_cublas_f32: GLOBAL.gemm_cublas_f32.load(Ordering::Relaxed),
        graph_warmups: GLOBAL.graph_warmups.load(Ordering::Relaxed),
        graph_captures: GLOBAL.graph_captures.load(Ordering::Relaxed),
        graph_replays: GLOBAL.graph_replays.load(Ordering::Relaxed),
        graph_eager_runs: GLOBAL.graph_eager_runs.load(Ordering::Relaxed),
        graph_invalidations: GLOBAL.graph_invalidations.load(Ordering::Relaxed),
        graph_capture_fallbacks: GLOBAL.graph_capture_fallbacks.load(Ordering::Relaxed),
        stepcache_hits: GLOBAL.stepcache_hits.load(Ordering::Relaxed),
        stepcache_misses: GLOBAL.stepcache_misses.load(Ordering::Relaxed),
    }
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
            attn_attn4: self.attn_attn4.saturating_sub(before.attn_attn4),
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
        }
    }

    /// Return all non-zero `(name, count)` attention kernel counts in canonical order.
    pub fn attention_counts(&self) -> Vec<(&'static str, u64)> {
        [
            ("cudnn9", self.attn_cudnn9),
            ("cudnn9-gqa", self.attn_cudnn9_gqa),
            ("cudnn9-causal", self.attn_cudnn9_causal),
            ("fa2-mma", self.attn_fa2_mma),
            ("fa2-fp16", self.attn_fa2_fp16),
            ("fa2-scalar", self.attn_fa2_scalar),
            ("tiled-single-head", self.attn_tiled_single_head),
            ("conv-vae-sdpa", self.attn_conv_vae_sdpa),
            ("int8-dense", self.attn_int8_dense),
            ("sage2-fp8", self.attn_sage2_fp8),
            ("fp8-dense", self.attn_fp8_dense),
            ("sol-int8", self.attn_sol_int8),
            ("sol-wgmma", self.attn_sol_wgmma),
            ("sol-fp8", self.attn_sol_fp8),
            ("attn4", self.attn_attn4),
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
            + self.attn_attn4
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
            + self.attn_fa2_fp16
            + self.attn_fa2_scalar
            + self.attn_tiled_single_head
            + self.attn_conv_vae_sdpa
            + self.attn_na3d
    }

    /// Verify whether an explicit `attention_kernel` pin string (e.g. `"profile=fast"`,
    /// `"profile=quality"`, `"cudnn9"`, `"fa2"`, `"int8-dense"`, `"sol-int8"`, `"transformer=sol"`)
    /// was actually served by at least one executed GPU attention call in this delta.
    pub fn pin_was_applied(&self, pin: &str) -> bool {
        let pin = pin.trim();
        if pin.is_empty() || self.total_attention_calls() == 0 {
            return false;
        }
        let (scope, val) = match pin.split_once('=') {
            Some((s, v)) => (s.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase().replace('_', "-")),
            None => (String::new(), pin.to_ascii_lowercase().replace('_', "-")),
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
            "cudnn9" | "cudnn" => {
                (self.attn_cudnn9 + self.attn_cudnn9_gqa + self.attn_cudnn9_causal) > 0
            }
            "fa2" | "flash-attn2" => (self.attn_fa2_mma + self.attn_fa2_scalar) > 0,
            "fp16-accum" | "fa2-fp16" | "fa2-fp16acc" | "fp16acc" => self.attn_fa2_fp16 > 0,
            "int8-dense" | "int8" => self.attn_int8_dense > 0,
            "sage2-fp8" | "sage2" | "sageattention" => self.attn_sage2_fp8 > 0,
            "fp8-dense" | "fp8" => self.attn_fp8_dense > 0,
            "sol" | "sol-attn" => (self.attn_sol_int8 + self.attn_sol_wgmma + self.attn_sol_fp8) > 0,
            "sol-int8" => self.attn_sol_int8 > 0,
            "sol-wgmma" | "sol-sage2" => self.attn_sol_wgmma > 0,
            "sol-fp8" => self.attn_sol_fp8 > 0,
            "attn4" | "int4" => self.attn_attn4 > 0,
            "na3d" => self.attn_na3d > 0,
            _ => false,
        }
    }
}

// Crate-internal fast atomic increment helpers
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_cudnn9() {
    GLOBAL.attn_cudnn9.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_cudnn9_gqa() {
    GLOBAL.attn_cudnn9_gqa.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_cudnn9_causal() {
    GLOBAL.attn_cudnn9_causal.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_cudnn9_fallback_fa2() {
    GLOBAL.attn_cudnn9_fallback_fa2.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fa2_mma() {
    GLOBAL.attn_fa2_mma.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fa2_fp16() {
    GLOBAL.attn_fa2_fp16.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fa2_scalar() {
    GLOBAL.attn_fa2_scalar.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_tiled_single_head() {
    GLOBAL.attn_tiled_single_head.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_conv_vae_sdpa() {
    GLOBAL.attn_conv_vae_sdpa.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_int8_dense() {
    GLOBAL.attn_int8_dense.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_sage2_fp8() {
    GLOBAL.attn_sage2_fp8.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_fp8_dense() {
    GLOBAL.attn_fp8_dense.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_sol_int8() {
    GLOBAL.attn_sol_int8.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_sol_wgmma() {
    GLOBAL.attn_sol_wgmma.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_sol_fp8() {
    GLOBAL.attn_sol_fp8.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_attn4() {
    GLOBAL.attn_attn4.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_na3d() {
    GLOBAL.attn_na3d.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_exact_layer_override() {
    GLOBAL.attn_exact_layer_overrides.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_prefix_exact() {
    GLOBAL.attn_prefix_exact_calls.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_attn_policy_fallback() {
    GLOBAL.attn_policy_fallbacks.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_int8_mma_sync() {
    GLOBAL.gemm_int8_mma_sync.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_int8_tma_wgmma() {
    GLOBAL.gemm_int8_tma_wgmma.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_int8_tma_tcgen05() {
    GLOBAL.gemm_int8_tma_tcgen05.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_int8_gemv() {
    GLOBAL.gemm_int8_gemv.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_fp8_rowwise_tma() {
    GLOBAL.gemm_fp8_rowwise_tma.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_fp8_rowwise_mma() {
    GLOBAL.gemm_fp8_rowwise_mma.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_fp8_rowwise_cublas() {
    GLOBAL.gemm_fp8_rowwise_cublas.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_fp8_tensorwise() {
    GLOBAL.gemm_fp8_tensorwise.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_svdq_nvfp4() {
    GLOBAL.gemm_svdq_nvfp4.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_nvfp4() {
    GLOBAL.gemm_nvfp4.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_w4a8_fused() {
    GLOBAL.gemm_w4a8_fused.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_cublas_bf16() {
    GLOBAL.gemm_cublas_bf16.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_cublas_fp16() {
    GLOBAL.gemm_cublas_fp16.fetch_add(1, Ordering::Relaxed);
}
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[inline]
pub(crate) fn inc_gemm_cublas_f32() {
    GLOBAL.gemm_cublas_f32.fetch_add(1, Ordering::Relaxed);
}
#[inline]
pub(crate) fn inc_graph_warmup() {
    GLOBAL.graph_warmups.fetch_add(1, Ordering::Relaxed);
}
#[inline]
pub(crate) fn inc_graph_capture() {
    GLOBAL.graph_captures.fetch_add(1, Ordering::Relaxed);
}
#[inline]
pub(crate) fn inc_graph_replay() {
    GLOBAL.graph_replays.fetch_add(1, Ordering::Relaxed);
}
#[inline]
pub(crate) fn inc_graph_eager() {
    GLOBAL.graph_eager_runs.fetch_add(1, Ordering::Relaxed);
}
#[inline]
pub(crate) fn inc_graph_invalidation(n: u64) {
    if n > 0 {
        GLOBAL.graph_invalidations.fetch_add(n, Ordering::Relaxed);
    }
}
#[inline]
pub(crate) fn inc_graph_capture_fallback() {
    GLOBAL.graph_capture_fallbacks.fetch_add(1, Ordering::Relaxed);
}
#[inline]
pub(crate) fn inc_stepcache_hit() {
    GLOBAL.stepcache_hits.fetch_add(1, Ordering::Relaxed);
}
#[inline]
pub(crate) fn inc_stepcache_miss() {
    GLOBAL.stepcache_misses.fetch_add(1, Ordering::Relaxed);
}
