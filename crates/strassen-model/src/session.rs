//! Shared warm-session resources and denoise yield callbacks.
use crate::{ModelSession, RunCtx, SlotPool};
use std::sync::Arc;
use strassen::{Engine, Error, adapter::LoraSet, graph::StepGraph};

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

/// DenoiseLoop callbacks for models streaming one or more block groups.
pub trait VmmDenoiseSession: ModelSession + Sized {
    fn suspend_vmm_plans(&mut self);
    fn resume_vmm_plans(&mut self, loras: &Arc<LoraSet>, allow: bool) -> strassen::Result<()>;

    fn suspend(ctx: &mut RunCtx<'_>) -> strassen::Result<u64> {
        let engine = Arc::clone(ctx.engine());
        engine.sync_compute()?;
        ctx.session_as_mut::<Self>()?.suspend_vmm_plans();
        Ok(engine.reclaim_own_vmm_weights() as u64)
    }

    fn resume(ctx: &mut RunCtx<'_>, loras: &Arc<LoraSet>, allow: bool) -> strassen::Result<()> {
        ctx.session_as_mut::<Self>()?.resume_vmm_plans(loras, allow)
    }
}

impl RunCtx<'_> {
    pub fn session_as_mut<S: ModelSession>(&mut self) -> strassen::Result<&mut S> {
        self.session_mut()
            .and_then(|s| s.as_any_mut().downcast_mut::<S>())
            .ok_or_else(|| {
                Error::Runtime(format!("missing session {}", std::any::type_name::<S>()))
            })
    }

    pub fn ensure_session<S: ModelSession>(
        &mut self,
        plugin: &impl crate::ModelPlugin,
    ) -> crate::Result<&mut S> {
        if self.session_mut().is_none() {
            let session = plugin.load_session(Arc::clone(self.engine()), self.weights())?;
            self.set_local_session(session);
        }
        Ok(self.session_as_mut::<S>()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LocalRunHarness, StatelessSession};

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

    struct Session(bool);
    impl ModelSession for Session {
        fn release_scratch(&mut self) {}
        fn engines(&self) -> Vec<Arc<Engine>> {
            vec![]
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }
    impl VmmDenoiseSession for Session {
        fn suspend_vmm_plans(&mut self) {
            self.0 = true;
        }
        fn resume_vmm_plans(&mut self, _: &Arc<LoraSet>, allow: bool) -> strassen::Result<()> {
            assert!(self.0 && !allow);
            self.0 = false;
            Ok(())
        }
    }

    #[test]
    fn callbacks_fail_on_wrong_session_and_forward_activation_policy() {
        let mut harness = LocalRunHarness::new().with_session(Box::new(Session(false)));
        let mut ctx = harness.ctx().unwrap();
        assert!(ctx.session_as_mut::<StatelessSession>().is_err());
        Session::suspend(&mut ctx).unwrap();
        Session::resume(&mut ctx, &LoraSet::empty_arc(), false).unwrap();
        assert!(!ctx.session_as_mut::<Session>().unwrap().0);
    }
}
