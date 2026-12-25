//! Reads the next queued GPU job's checkpoint chunks into the OS page cache while the active job
//! is past its own weight load and stepping (`!Pool::active_gpu_loading()`), so the swap reads RAM
//! instead of a cold disk.

use super::*;
use crate::sealed_vault::RunKey;
use std::collections::BTreeSet;

/// Calls on a GPU whose function Engine has invoked (built, and into their own code) and those
/// that have reported a step (past their loads). Kept in one lock on [`StageNext`] so there is no
/// process-global state or lock-order inversion.
#[derive(Default)]
struct ActiveCalls {
    /// The calls on a GPU whose function Engine has invoked (`invoked`): built, and into their own code. A construction's legs
    /// come timed and counted like steps (a stage restarted 0.4 s into SDXL's, 44655831537), so a step is only one of an invoked call's.
    invoked: BTreeSet<RunKey>,
    /// The calls on a GPU that reported a step, by run (`stepped`): past their loads. Until its first step a call reads its weights,
    /// and a stage shares the disk with none (cl-1318: a stage that went on beside a call's cold load slowed the load it was for).
    stepped: BTreeSet<RunKey>,
}

/// Next-job staging state owned by [`Pool`].
#[derive(Default)]
pub(super) struct StageNext {
    /// Calls on a GPU whose function was invoked and which have reported their first step.
    calls: Mutex<ActiveCalls>,
    /// Overlapped background page-cache staging for the next queued GPU job (`P1 #4`) while the
    /// active GPU job is past its weight load and actively denoising.
    queued_stage: Mutex<Option<QueuedStage>>,
}

struct QueuedStage {
    construction: String,
    stage: Arc<crate::stage::Stage>,
}

impl Pool {

    /// Run `key`'s function is invoked now.
    pub(super) fn invoked(&self, key: RunKey) {
        self.stage_next.calls.lock().unwrap().invoked.insert(key);
    }

    /// Run `id` reported a step (`calls::observe`): once invoked, it is past its loads, a stage may read beside it now, and the load
    /// step looks again.
    pub(crate) fn stepped(&self, engine: &Engine, id: &str, frame: &crate::device_executor::Frame) {
        let key = engine.run_key(id);
        let mut calls = self.stage_next.calls.lock().unwrap();
        if !calls.invoked.contains(&key) || !calls.stepped.insert(key) {
            return;
        }
        drop(calls);
        tracing::info!(run = %id, "its first step: {} {:?}/{:?}, {:?} ms: a stage may read beside it", frame.stage, frame.position, frame.total, frame.step_ms);
        engine.notify_activity();
    }

    /// Run `key` left its GPU: whether it had taken a step.
    pub(super) fn unstepped(&self, key: &RunKey) -> bool {
        let mut calls = self.stage_next.calls.lock().unwrap();
        calls.invoked.remove(key);
        calls.stepped.remove(key)
    }

    /// Whether any active GPU call has not yet reported its first compute step (still reading
    /// weights from disk). Once every active GPU call has stepped, the disk is free to pre-stage
    /// the next queued job's weights in parallel with active GPU denoising.
    pub(super) fn active_gpu_loading(&self) -> bool {
        let active: BTreeSet<RunKey> = self
            .scheduler
            .gpu_occupancy()
            .into_iter()
            .filter_map(|o| o.busy.then_some(o.run_key).flatten())
            .collect();
        let mut calls = self.stage_next.calls.lock().unwrap();
        // A run off any GPU here (a CPU call's) is no one's to keep.
        calls.stepped.retain(|key| active.contains(key));
        calls.invoked.retain(|key| active.contains(key));
        active.iter().any(|key| !calls.stepped.contains(key))
    }

    /// Overlapped next-model staging (Owner decision 2026-12-10, P1 #4): while the active GPU job
    /// is past its weight load and actively denoising (`!active_gpu_loading()`), pre-stage the
    /// next queued GPU job's local TensorFS checkpoint chunks into host RAM page cache in the
    /// background so the GPU swap boundary reads RAM over PCIe instead of cold disk.
    pub(super) fn stage_queued_next(
        self: &Arc<Self>,
        engine: &Arc<Engine>,
        next: Option<(&RunKey, &Execution, &Plan)>,
    ) {
        let Some((next_key, record, plan)) = next else {
            if let Some(prev) = self.stage_next.queued_stage.lock().unwrap().take() {
                prev.stage.stop();
            }
            return;
        };

        let already_loaded = self.loaded(plan);
        let active_loading = self.active_gpu_loading();
        let decision = {
            let slot = self.stage_next.queued_stage.lock().unwrap();
            decide_queued_stage(
                slot.as_ref().map(|q| (q.construction.as_str(), q.stage.ended(), q.stage.stopped())),
                Some(plan.construction.as_str()),
                already_loaded,
                active_loading,
            )
        };

        match decision {
            QueuedStageDecision::Keep => return,
            QueuedStageDecision::Stop => {
                if let Some(prev) = self.stage_next.queued_stage.lock().unwrap().take() {
                    prev.stage.stop();
                }
                return;
            }
            QueuedStageDecision::Start => {}
        }

        // Stop any previous stage targeting a different construction before starting the new one.
        if let Some(prev) = self.stage_next.queued_stage.lock().unwrap().take() {
            prev.stage.stop();
        }

        let selected: Vec<(String, Vec<String>)> = merged(plan.slots.iter().filter(|slot| !slot.on_demand))
            .into_iter()
            .map(|sel| (sel.manifest, sel.components))
            .collect();
        let chunks = crate::stage::ordered(&self.store, &selected);
        if chunks.is_empty() {
            return;
        }

        let caller = crate::sealed_vault::within_scope_opt(next_key.scope.as_deref(), || {
            engine.caller_id(&record.id)
        });
        let construction = plan.construction.clone();
        let room = |cached: u64| {
            varena::ledger::host::budget()
                .room()
                .saturating_sub(i64::try_from(cached).unwrap_or(i64::MAX))
        };
        let (pool_live, engine_live, live_key) = (Arc::downgrade(self), Arc::downgrade(engine), next_key.clone());
        let live = move || {
            let Some(pool) = pool_live.upgrade() else { return false };
            let Some(engine) = engine_live.upgrade() else { return false };
            !pool.active_gpu_loading()
                && engine
                    .get_in_scope(&live_key)
                    .is_ok_and(|now| now.state == State::Queued && now.cancel_actor.is_none())
        };
        let (pool_end, caller_end, construction_end) = (Arc::downgrade(self), caller.clone(), construction.clone());
        let ended = move |stage: &crate::stage::Stage| {
            let (read, ms) = (stage.read(), stage.took_ms());
            let why = match (stage.stopped(), stage.short()) {
                (true, _) => "; stopped",
                (false, true) => "; the rest didn't fit in the host's room",
                _ => "",
            };
            tracing::info!(
                run = %caller_end,
                construction = %construction_end,
                "stage queued next: {} of {} in RAM in {ms} ms ({} cached, {} read from disk at {:.2} GB/s){why}",
                load_ahead::gib(stage.done()),
                load_ahead::gib(stage.total()),
                load_ahead::gib(stage.cached()),
                load_ahead::gib(read),
                read as f64 / (ms.max(1) as f64 * 1e6),
            );
            if let Some(pool) = pool_end.upgrade() {
                pool.notes.note(serde_json::json!({
                    "event": "stage_queued_next",
                    "run": caller_end,
                    "plan": construction_end,
                    "total": stage.total(),
                    "cached": stage.cached(),
                    "read": read,
                    "ms": ms,
                    "stopped": stage.stopped(),
                    "short": stage.short(),
                }));
            }
        };

        tracing::info!(
            run = %caller,
            construction = %construction,
            chunks = chunks.len(),
            "stage queued next: pre-staging next model weights into host RAM while active GPU job steps"
        );
        let stage = crate::stage::start(&self.store, chunks, room, live, true, ended);
        *self.stage_next.queued_stage.lock().unwrap() = Some(QueuedStage {
            construction,
            stage,
        });
    }

}

/// Decision for overlapped background staging of the next queued GPU job (`P1 #4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueuedStageDecision {
    /// Keep existing staging state (already staging/staged for this construction).
    Keep,
    /// Stop any in-flight staging (no queued job, model already on GPU, or active GPU call is
    /// still reading its own weights from disk).
    Stop,
    /// Start (or restart after interruption) background page-cache staging for `next_construction`.
    Start,
}

fn decide_queued_stage(
    current: Option<(&str, bool, bool)>,
    next_construction: Option<&str>,
    already_loaded_on_gpu: bool,
    active_gpu_loading: bool,
) -> QueuedStageDecision {
    let Some(target) = next_construction else {
        return QueuedStageDecision::Stop;
    };
    if already_loaded_on_gpu || active_gpu_loading {
        return QueuedStageDecision::Stop;
    }
    if let Some((cur_construction, ended, stopped)) = current {
        if cur_construction == target && (!ended || !stopped) {
            return QueuedStageDecision::Keep;
        }
    }
    QueuedStageDecision::Start
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Tensor};

    #[test]
    fn queued_stage_decision_respects_active_load_gpu_residency_and_dedup() {
        // Active GPU job still loading weights from disk -> must NOT contend on disk.
        assert_eq!(
            decide_queued_stage(None, Some("model-b"), false, true),
            QueuedStageDecision::Stop
        );
        // Active GPU job stepped (!active_gpu_loading) and model-b not on GPU -> start staging!
        assert_eq!(
            decide_queued_stage(None, Some("model-b"), false, false),
            QueuedStageDecision::Start
        );
        // Already running for model-b -> keep without restarting.
        assert_eq!(
            decide_queued_stage(Some(("model-b", false, false)), Some("model-b"), false, false),
            QueuedStageDecision::Keep
        );
        // Already finished cleanly for model-b -> keep without re-reading.
        assert_eq!(
            decide_queued_stage(Some(("model-b", true, false)), Some("model-b"), false, false),
            QueuedStageDecision::Keep
        );
        // Previously stopped early -> resume once active GPU job steps again.
        assert_eq!(
            decide_queued_stage(Some(("model-b", true, true)), Some("model-b"), false, false),
            QueuedStageDecision::Start
        );
        // Next queued job changed to model-c -> start staging model-c.
        assert_eq!(
            decide_queued_stage(Some(("model-b", false, false)), Some("model-c"), false, false),
            QueuedStageDecision::Start
        );
        // Model already resident on GPU -> stop/skip staging.
        assert_eq!(
            decide_queued_stage(None, Some("model-a"), true, false),
            QueuedStageDecision::Stop
        );
        // No next queued job -> stop.
        assert_eq!(
            decide_queued_stage(Some(("model-b", false, false)), None, false, false),
            QueuedStageDecision::Stop
        );
    }

    #[test]
    fn overlapped_stage_reads_next_model_chunks_into_page_cache_and_stops_when_active_loads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = crate::storage::Store::shared(dir.path()).expect("open store");
        let payload = vec![0x5Au8; 64 * 1024];
        let chunk = store.put_bytes(&payload).expect("put chunk");
        let header = Header::new(
            vec![chunk.clone()],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("cozy", "0", "strassen"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "w".into(),
                    dtype: Dtype::U8,
                    shape: vec![payload.len() as u64],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: payload.len() as u64,
                    }),
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .expect("header");
        let header_ref = store
            .put_bytes(&header.to_cbor().expect("cbor"))
            .expect("put header");

        let selected = vec![(header_ref.id(), vec!["transformer".to_owned()])];
        let chunks = crate::stage::ordered(&store, &selected);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].object.length, payload.len() as u64);

        // 1. Happy path: active GPU job has stepped (`live == true`) and host RAM has room ->
        //    stages full checkpoint chunk into RAM page cache cleanly.
        let done_flag = Arc::new(AtomicBool::new(false));
        let done_cb = Arc::clone(&done_flag);
        let stage = crate::stage::start(
            &store,
            chunks.clone(),
            |_| 64 * 1024 * 1024,
            || true,
            true,
            move |_| done_cb.store(true, Ordering::Release),
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while !stage.ended() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(stage.ended(), "overlapped stage must finish cleanly");
        assert!(done_flag.load(Ordering::Acquire));
        assert!(!stage.stopped());
        assert!(!stage.short());
        assert_eq!(stage.done(), payload.len() as u64);

        // 2. Host-RAM budget tight (`room == 0`) -> ends short without exceeding host budget
        //    (if chunk wasn't already cached) or completes cleanly with 0 disk read.
        let short_stage = crate::stage::start(
            &store,
            chunks.clone(),
            |_| 0,
            || true,
            true,
            |_| {},
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while !short_stage.ended() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(short_stage.ended());
        assert_eq!(short_stage.read(), 0, "room=0 must not read new bytes from disk");

        // 3. Yield immediately when `live()` turns false (e.g., active GPU call began loading).
        let live_flag = Arc::new(AtomicBool::new(false));
        let live_cb = Arc::clone(&live_flag);
        let yielded = crate::stage::start(
            &store,
            chunks,
            |_| 64 * 1024 * 1024,
            move || live_cb.load(Ordering::Acquire),
            true,
            |_| {},
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while !yielded.ended() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(yielded.ended());
        assert!(yielded.stopped(), "stage must stop immediately when live() is false");
        assert_eq!(yielded.read(), 0);
    }

}
