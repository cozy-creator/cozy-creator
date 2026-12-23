//! Shared warm-session graph capture state.

#![forbid(unsafe_code)]

use std::sync::Arc;
use strassen::{Engine, adapter::LoraSet, graph::StepGraph};

use crate::SlotPool;

/// Captures must be retired before replacing LoRAs or releasing their fixed-VA
/// slots. Own the engine until after both have been destroyed.
pub struct GraphSessionState {
    pub graph: StepGraph,
    pub slots: SlotPool,
    loras: Arc<LoraSet>,
    epoch: u64,
    engine: Arc<Engine>,
}

impl GraphSessionState {
    pub fn new(engine: Arc<Engine>, enabled: bool) -> Self {
        Self {
            graph: StepGraph::new(enabled),
            slots: SlotPool::new(),
            loras: LoraSet::empty_arc(),
            epoch: 0,
            engine,
        }
    }

    pub fn loras(&self) -> &Arc<LoraSet> {
        &self.loras
    }
    pub fn lora_epoch(&self) -> u64 {
        self.epoch
    }

    pub fn set_loras(&mut self, next: Arc<LoraSet>) -> strassen::Result<()> {
        self.invalidate()?;
        self.loras = next;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    pub fn invalidate(&mut self) -> strassen::Result<()> {
        self.engine.sync_compute()?;
        self.graph.clear_and_destroy(&self.engine);
        Ok(())
    }

    pub fn release_scratch(&mut self) -> strassen::Result<()> {
        self.invalidate()?;
        self.slots.clear();
        self.engine.release_ephemeral_buffers();
        Ok(())
    }
}

impl Drop for GraphSessionState {
    fn drop(&mut self) {
        let _ = self.engine.sync_compute();
        self.graph.clear_and_destroy(&self.engine);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LocalRunHarness;

    #[test]
    fn warm_swap_and_release_retire_resources_in_order() {
        let mut harness = LocalRunHarness::new();
        let ctx = harness.ctx().unwrap();
        let mut state = GraphSessionState::new(Arc::clone(ctx.engine()), false);
        state
            .slots
            .allocate_or_reuse(ctx.step_ctx(), "z", &[2, 2], strassen::DType::F32)
            .unwrap();
        let next = LoraSet::empty_arc();
        state.set_loras(Arc::clone(&next)).unwrap();
        assert!(Arc::ptr_eq(state.loras(), &next));
        assert_eq!(state.lora_epoch(), 1);
        assert!(state.slots.get("z").is_some());
        state.release_scratch().unwrap();
        assert!(state.slots.get("z").is_none());
    }
}
