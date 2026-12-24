//! Progress, preview and cancellation callbacks for inference loops (`strassen::author::callbacks`).
//!
//! Owner decisions (`cr-362` & `cr-410` Wave 5): legacy `Pipeline`, `GenerateRequest`,
//! `TaskKind`, `ReferenceRole`, `ReferenceMedia`, `LoraSpec`, and `GenerateOutput` were deleted
//! in favour of strongly-typed per-model `ModelPlugin` / `#[derive(ModelInputs)]` contracts.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::v1::tensor::Tensor;
use crate::yield_gate::StepYieldGate;

/// Progress, preview, and cooperative cancellation hooks passed into model inference loops.
///
/// `step` is **1-based** (`1..=total_steps`, i.e., `step_idx + 1` after completing zero-based
/// denoising iteration `step_idx`).
pub trait RunCallbacks: Send {
    fn on_progress(&mut self, step: usize, total_steps: usize, sigma: f64);

    fn on_preview(&mut self, _step: usize, _preview: &Tensor) {}

    fn cancel_token(&self) -> Arc<AtomicBool>;

    /// Optional Tier 2 step-boundary VMM yield gate (`xs-262`). Returns `None` when preemption
    /// is not attached for this invocation (0 ns fast path).
    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        None
    }
}

/// Default no-op [`RunCallbacks`] implementation carrying a fresh cancellation token.
#[derive(Debug, Clone)]
pub struct NoopCallbacks {
    cancel: Arc<AtomicBool>,
    yield_gate: Option<Arc<StepYieldGate>>,
}

impl Default for NoopCallbacks {
    fn default() -> Self {
        Self::new()
    }
}

impl NoopCallbacks {
    pub fn new() -> Self {
        Self {
            cancel: Arc::new(AtomicBool::new(false)),
            yield_gate: None,
        }
    }

    pub fn with_cancel(cancel: Arc<AtomicBool>) -> Self {
        Self {
            cancel,
            yield_gate: None,
        }
    }

    pub fn with_yield_gate(mut self, gate: Arc<StepYieldGate>) -> Self {
        self.yield_gate = Some(gate);
        self
    }
}

impl RunCallbacks for NoopCallbacks {
    fn on_progress(&mut self, _step: usize, _total_steps: usize, _sigma: f64) {}

    fn cancel_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    fn yield_gate(&self) -> Option<Arc<StepYieldGate>> {
        self.yield_gate.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v1::ctx::StepCtx;

    #[test]
    fn noop_callbacks_cancel_token_and_step_ctx_contract() {
        let mut cb = NoopCallbacks::new();
        let ctx = StepCtx::new(64 * 1024).with_cancel(cb.cancel_token());
        for step_idx in 0..4 {
            ctx.check_cancelled().unwrap();
            let sigma = 1.0 - (step_idx as f64 / 4.0);
            cb.on_progress(step_idx + 1, 4, sigma);
        }
        assert!(cb.yield_gate().is_none());
    }
}
