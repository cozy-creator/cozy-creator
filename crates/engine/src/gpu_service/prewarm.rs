//! Active-queue overlapped pre-staging and out-of-band weight prewarm/handover (`#4301`, `P1 #4`).
//!
//! While an active GPU job is past its own weight load and actively denoising
//! (`!Pool::active_gpu_loading()`), this module coordinates:
//! - background OS page-cache staging of the next queued GPU job's checkpoint chunks (`stage_queued_next`),
//! - out-of-band `Command::Prewarm` hints (`Ram` host pre-pack or `Gpu` secondary-stream async H2D
//!   pre-upload) sent to the active unified `cozy-runtime` leader (`prewarm_queued_next`), and
//! - handover preservation when the prewarmed job is admitted onto the GPU (`cancel_queued_prewarm_unless_handed_over`).

use super::*;
use crate::sealed_vault::RunKey;
use std::collections::BTreeSet;

/// Calls on a GPU whose function Engine has invoked (built, and into their own code) and those
/// that have reported a step (past their loads). Kept in one lock on [`Prewarm`] so there is no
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

/// Active-queue staging and out-of-band prewarm state owned by [`Pool`].
#[derive(Default)]
pub(super) struct Prewarm {
    /// Calls on a GPU whose function was invoked and which have reported their first step.
    calls: Mutex<ActiveCalls>,
    /// Overlapped background page-cache staging for the next queued GPU job (`P1 #4`) while the
    /// active GPU job is past its weight load and actively denoising.
    queued_stage: Mutex<Option<QueuedStage>>,
    /// Overlapped background weight pre-pack + optional secondary-stream H2D pre-upload hint sent
    /// out-of-band to the active unified `cozy-runtime` process (`#4301`).
    queued_prewarm: Mutex<Option<QueuedPrewarm>>,
}

struct QueuedStage {
    construction: String,
    stage: Arc<crate::stage::Stage>,
}

/// Safety headroom (bytes) reserved for active Model A before issuing secondary-stream async H2D
/// pre-upload for the next queued Model B (`#4301`).
const PREWARM_VRAM_SAFETY_MARGIN: u64 = 2 << 30;

struct QueuedPrewarm {
    run_key: RunKey,
    pid: u32,
    start: usize,
    construction: String,
    level: executor_api::Level,
    line: device_executor::Line,
}

impl Pool {
    /// Cancel any out-of-band background prewarm only when the next waiting GPU job does not
    /// target that prewarmed construction (SC-11: avoid thrashing cancel/prewarm when a second
    /// waiting job targets a different model behind the prewarmed next-in-line job).
    pub(super) fn yield_queued_prewarm(&self, waiting: &[String]) {
        let mut slot = self.prewarm.queued_prewarm.lock().unwrap();
        let should_cancel = slot
            .as_ref()
            .is_some_and(|prev| waiting.first() != Some(&prev.construction));
        if should_cancel {
            if let Some(prev) = slot.take() {
                prev.line
                    .send(&Command::Prewarm(Box::new(executor_api::Prewarm::default())));
            }
        }
    }

    /// Run `key`'s function is invoked now.
    pub(super) fn invoked(&self, key: RunKey) {
        self.prewarm.calls.lock().unwrap().invoked.insert(key);
    }

    /// Run `id` reported a step (`calls::observe`): once invoked, it is past its loads, a stage may read beside it now, and the load
    /// step looks again.
    pub(crate) fn stepped(&self, engine: &Engine, id: &str, frame: &crate::device_executor::Frame) {
        let key = engine.run_key(id);
        let mut calls = self.prewarm.calls.lock().unwrap();
        if !calls.invoked.contains(&key) || !calls.stepped.insert(key) {
            return;
        }
        drop(calls);
        tracing::info!(run = %id, "its first step: {} {:?}/{:?}, {:?} ms: a stage may read beside it", frame.stage, frame.position, frame.total, frame.step_ms);
        engine.notify_activity();
    }

    /// Run `key` left its GPU.
    pub(super) fn unstepped(&self, key: &RunKey) {
        let mut calls = self.prewarm.calls.lock().unwrap();
        calls.invoked.remove(key);
        calls.stepped.remove(key);
    }

    /// Whether any active GPU call has not yet reported its first compute step (still reading
    /// weights from disk). Once every active GPU call has stepped, the disk is free to pre-stage
    /// the next queued job's weights in parallel with active GPU denoising.
    pub(super) fn active_gpu_loading(&self) -> bool {
        let lanes = self.lanes.lock().unwrap();
        let mut calls = self.prewarm.calls.lock().unwrap();
        // A run off any GPU here (a CPU call's) is no one's to keep.
        calls.stepped.retain(|key| lanes.contains_key(key));
        calls.invoked.retain(|key| lanes.contains_key(key));
        lanes.keys().any(|key| !calls.stepped.contains(key))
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
            if let Some(prev) = self.prewarm.queued_stage.lock().unwrap().take() {
                prev.stage.stop();
            }
            self.cancel_queued_prewarm_unless_handed_over(engine);
            return;
        };

        let already_loaded = self.loaded(plan);
        let active_loading = self.active_gpu_loading();
        // Coordinate out-of-band background weight pre-pack + secondary-stream async H2D pre-upload
        // inside the unified `cozy-runtime` process once active Model A has stepped (`#4301`).
        self.prewarm_queued_next(engine, next_key, record, plan, already_loaded, active_loading);

        let decision = {
            let slot = self.prewarm.queued_stage.lock().unwrap();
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
                if let Some(prev) = self.prewarm.queued_stage.lock().unwrap().take() {
                    prev.stage.stop();
                }
                return;
            }
            QueuedStageDecision::Start => {}
        }

        // Stop any previous stage targeting a different construction before starting the new one.
        if let Some(prev) = self.prewarm.queued_stage.lock().unwrap().take() {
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
        *self.prewarm.queued_stage.lock().unwrap() = Some(QueuedStage {
            construction,
            stage,
        });
    }

    fn cancel_queued_prewarm(&self) {
        if let Some(prev) = self.prewarm.queued_prewarm.lock().unwrap().take() {
            // Non-zero `vram_margin_bytes` on an empty cancel signals an explicit resource/loading
            // cancellation (rather than a racing queue-empty notice), clearing handover grace.
            prev.line.send(&Command::Prewarm(Box::new(
                executor_api::Prewarm {
                    vram_margin_bytes: PREWARM_VRAM_SAFETY_MARGIN,
                    ..executor_api::Prewarm::default()
                },
            )));
        }
    }

    /// Clear `queued_prewarm` when the waiting queue becomes empty (`next = None`), suppressing
    /// the out-of-band cancel frame when the queue drained ONLY because the prewarmed run itself
    /// was just admitted/dispatched onto a GPU (Codex §8 handover protection).
    fn cancel_queued_prewarm_unless_handed_over(&self, engine: &Engine) {
        let Some(prev) = self.prewarm.queued_prewarm.lock().unwrap().take() else {
            return;
        };
        let handed_over = self.lanes.lock().unwrap().contains_key(&prev.run_key)
            || engine
                .get_in_scope(&prev.run_key)
                .is_ok_and(|now| now.state == State::Running && now.cancel_actor.is_none());
        if handed_over {
            tracing::debug!(
                run = %prev.run_key.id,
                construction = %prev.construction,
                pid = prev.pid,
                start = prev.start,
                "prewarm queued next: preserving retained slabs for admitted run handover"
            );
            return;
        }
        prev.line
            .send(&Command::Prewarm(Box::new(executor_api::Prewarm::default())));
    }

    /// Issue, maintain, or cancel an out-of-band `Command::Prewarm` hint on the active unified
    /// `cozy-runtime` leader while Model A is mid-denoising (`!active_loading`, `#4301`).
    fn prewarm_queued_next(
        &self,
        engine: &Arc<Engine>,
        next_key: &RunKey,
        record: &Execution,
        plan: &Plan,
        already_loaded: bool,
        active_loading: bool,
    ) {
        let already_warm_gpu = self.level(&plan.construction) == Some(Level::Gpu);
        // Find a live unified active leader matching `plan.executor` that advertises `prewarms`.
        let candidate = {
            let leaders = self.leaders.lock().unwrap();
            let lane_leaders = self.lane_leaders.lock().unwrap();
            leaders
                .values()
                .chain(lane_leaders.values())
                .filter(|leader| {
                    leader.env == plan.executor
                        && !leader.birth.ended().unwrap_or(true)
                        && leader.prewarm.is_some()
                        && leader.lookahead.as_ref().is_some_and(device_executor::Lookahead::active)
                })
                .min_by_key(|leader| leader.start)
                .map(|leader| (leader.birth.pid, leader.start, leader.prewarm.clone().unwrap()))
        };

        let Some((pid, start, line)) = candidate else {
            // Codex §8: During the brief handover window after Model A finishes `Invoke`
            // (`lookahead.active() == false`) and before Model B begins executing, keep a matching
            // prewarm alive while its leader process is still running.
            let prev_match = {
                let slot = self.prewarm.queued_prewarm.lock().unwrap();
                slot.as_ref()
                    .filter(|prev| prev.construction == plan.construction)
                    .map(|prev| (prev.pid, prev.start))
            };
            let leader_alive = prev_match.is_some_and(|(prev_pid, prev_start)| {
                let leaders = self.leaders.lock().unwrap();
                let lane_leaders = self.lane_leaders.lock().unwrap();
                leaders.values().chain(lane_leaders.values()).any(|l| {
                    l.birth.pid == prev_pid
                        && l.start == prev_start
                        && !l.birth.ended().unwrap_or(true)
                })
            });
            if !leader_alive {
                self.cancel_queued_prewarm();
            }
            return;
        };

        let need_bytes: u64 = plan
            .slots
            .iter()
            .filter(|slot| !slot.on_demand)
            .map(|slot| slot.selected_encoded_bytes)
            .sum();
        let free_vram = self.free(&(start..start + plan.degree.max(1) as usize));
        let desired = {
            let slot = self.prewarm.queued_prewarm.lock().unwrap();
            // On a multi-lane node-wide daemon, lanes share one `pid` with distinct `start` GPUs:
            // treat a different lane `(pid, start)` as a distinct prewarm target rather than a hit.
            let matching_lane = slot
                .as_ref()
                .filter(|q| q.pid == pid && q.start == start)
                .map(|q| (q.pid, q.construction.as_str(), q.level));
            decide_queued_prewarm(
                matching_lane,
                Some((pid, plan.construction.as_str())),
                already_loaded && already_warm_gpu,
                active_loading,
                need_bytes,
                free_vram,
                PREWARM_VRAM_SAFETY_MARGIN,
            )
        };

        match desired {
            QueuedPrewarmDecision::Keep => {
                if let Some(prev) = self.prewarm.queued_prewarm.lock().unwrap().as_mut() {
                    if prev.pid == pid && prev.start == start && prev.construction == plan.construction {
                        prev.run_key = next_key.clone();
                    }
                }
            }
            QueuedPrewarmDecision::Cancel => {
                self.cancel_queued_prewarm();
            }
            QueuedPrewarmDecision::Send(target_level) => {
                let store = self.store.root().to_string_lossy().into_owned();
                let models: Vec<Binding> = plan
                    .slots
                    .iter()
                    .filter(|slot| !slot.on_demand)
                    .map(|slot| {
                        let mut binding = slot.binding.clone();
                        binding.store = store.clone();
                        binding.view = view(&binding);
                        binding
                    })
                    .collect();
                if models.is_empty() {
                    self.cancel_queued_prewarm();
                    return;
                }
                // Cancel any previous prewarm on a different executor or GPU lane before switching.
                {
                    let mut slot = self.prewarm.queued_prewarm.lock().unwrap();
                    if let Some(prev) = slot.take() {
                        if (prev.pid, prev.start) != (pid, start) {
                            prev.line.send(&Command::Prewarm(Box::new(
                                executor_api::Prewarm::default(),
                            )));
                        }
                    }
                }
                let caller = crate::sealed_vault::within_scope_opt(next_key.scope.as_deref(), || {
                    engine.caller_id(&record.id)
                });
                let cmd = Command::Prewarm(Box::new(executor_api::Prewarm {
                    construction: plan.construction.clone(),
                    models,
                    level: target_level,
                    vram_margin_bytes: PREWARM_VRAM_SAFETY_MARGIN,
                }));
                if line.send(&cmd) {
                    tracing::info!(
                        run = %caller,
                        construction = %plan.construction,
                        pid,
                        start,
                        level = ?target_level,
                        need_mib = need_bytes >> 20,
                        free_vram_mib = free_vram.unwrap_or(0) >> 20,
                        "prewarm queued next: dispatched out-of-band background pre-pack/H2D hint to unified cozy-runtime"
                    );
                    *self.prewarm.queued_prewarm.lock().unwrap() = Some(QueuedPrewarm {
                        run_key: next_key.clone(),
                        pid,
                        start,
                        construction: plan.construction.clone(),
                        level: target_level,
                        line,
                    });
                }
            }
        }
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

/// Decision for out-of-band background weight pre-pack + secondary-stream async H2D pre-upload
/// dispatched to the unified `cozy-runtime` process while Model A is mid-denoising (`#4301`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueuedPrewarmDecision {
    /// Already prewarming this `(pid, construction, level)` — do not resend.
    Keep,
    /// Cancel any in-flight background prewarm (active model still loading, model already warm
    /// on GPU, or queue became empty).
    Cancel,
    /// Send out-of-band `Command::Prewarm` at the chosen residency level (`Ram` = host-RAM
    /// pre-pack only; `Gpu` = host-RAM pre-pack + secondary-stream async H2D pre-upload).
    Send(executor_api::Level),
}

fn decide_queued_prewarm(
    current: Option<(u32, &str, executor_api::Level)>,
    target: Option<(u32, &str)>,
    already_warm_on_gpu: bool,
    active_gpu_loading: bool,
    need_bytes: u64,
    free_vram_bytes: Option<u64>,
    vram_safety_margin: u64,
) -> QueuedPrewarmDecision {
    let Some((pid, construction)) = target else {
        return QueuedPrewarmDecision::Cancel;
    };
    if already_warm_on_gpu || active_gpu_loading {
        return QueuedPrewarmDecision::Cancel;
    }
    // SC-4: Hysteresis once a `(pid, construction)` prewarm has already been dispatched at
    // `Level::Gpu`: its own pre-uploaded GPU slabs reduce live `free_vram_bytes` by up to
    // `need_bytes`. Re-evaluating against `need_bytes + vram_safety_margin` would immediately
    // downgrade `Gpu -> Ram`, drop the slabs, see free rise again, and oscillate every wake.
    // Keep `Level::Gpu` unless live remaining free VRAM actually breaches `vram_safety_margin`.
    if let Some((cur_pid, cur_construction, cur_level)) = current {
        if cur_pid == pid
            && cur_construction == construction
            && cur_level == executor_api::Level::Gpu
        {
            return match free_vram_bytes {
                Some(free) if free >= vram_safety_margin => QueuedPrewarmDecision::Keep,
                _ => QueuedPrewarmDecision::Send(executor_api::Level::Ram),
            };
        }
    }
    let desired_level = match free_vram_bytes {
        Some(free) if free >= need_bytes.saturating_add(vram_safety_margin) => {
            executor_api::Level::Gpu
        }
        _ => executor_api::Level::Ram,
    };
    if let Some((cur_pid, cur_construction, cur_level)) = current {
        if cur_pid == pid && cur_construction == construction && cur_level == desired_level {
            return QueuedPrewarmDecision::Keep;
        }
    }
    QueuedPrewarmDecision::Send(desired_level)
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
        let store = crate::storage::Store::open(dir.path()).expect("open store");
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
        assert_eq!(chunks[0].length, payload.len() as u64);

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

    #[test]
    fn queued_prewarm_decision_selects_ram_vs_gpu_headroom_and_cancels_on_pressure() {
        let gib = 1u64 << 30;
        let margin = 2 * gib;

        // Active GPU job still loading -> cancel/suppress prewarm.
        assert_eq!(
            decide_queued_prewarm(None, Some((100, "model-b")), false, true, 8 * gib, Some(40 * gib), margin),
            QueuedPrewarmDecision::Cancel
        );

        // Model B already warm on GPU -> cancel/skip.
        assert_eq!(
            decide_queued_prewarm(None, Some((100, "model-b")), true, false, 8 * gib, Some(40 * gib), margin),
            QueuedPrewarmDecision::Cancel
        );

        // Tight VRAM (free < need + margin) -> background host-RAM pre-pack ONLY (zero VRAM risk!).
        assert_eq!(
            decide_queued_prewarm(None, Some((100, "model-b")), false, false, 16 * gib, Some(10 * gib), margin),
            QueuedPrewarmDecision::Send(executor_api::Level::Ram)
        );

        // Plenty of VRAM headroom (free >= need + margin) -> secondary-stream async H2D pre-upload!
        assert_eq!(
            decide_queued_prewarm(None, Some((100, "model-b")), false, false, 16 * gib, Some(24 * gib), margin),
            QueuedPrewarmDecision::Send(executor_api::Level::Gpu)
        );

        // Same `(pid, model-b, Gpu)` already dispatched -> Keep (no duplicate spam).
        assert_eq!(
            decide_queued_prewarm(
                Some((100, "model-b", executor_api::Level::Gpu)),
                Some((100, "model-b")),
                false,
                false,
                16 * gib,
                Some(24 * gib),
                margin
            ),
            QueuedPrewarmDecision::Keep
        );

        // Upgraded headroom (was Ram, now Gpu fits) -> upgrade to Gpu secondary-stream H2D!
        assert_eq!(
            decide_queued_prewarm(
                Some((100, "model-b", executor_api::Level::Ram)),
                Some((100, "model-b")),
                false,
                false,
                16 * gib,
                Some(24 * gib),
                margin
            ),
            QueuedPrewarmDecision::Send(executor_api::Level::Gpu)
        );

        // SC-4 hysteresis: once `model-b` is already dispatched at `Level::Gpu`, its own 16 GiB
        // upload reduces live free VRAM from 26 GiB -> 10 GiB (>= margin 2 GiB). Must Keep
        // without oscillating `Gpu -> Ram -> Gpu`!
        assert_eq!(
            decide_queued_prewarm(
                Some((100, "model-b", executor_api::Level::Gpu)),
                Some((100, "model-b")),
                false,
                false,
                16 * gib,
                Some(10 * gib),
                margin
            ),
            QueuedPrewarmDecision::Keep
        );

        // True rising VRAM pressure (was Gpu, now free < margin) -> downgrade Gpu -> Ram so
        // the worker cancels/drops GPU pre-upload slabs immediately!
        assert_eq!(
            decide_queued_prewarm(
                Some((100, "model-b", executor_api::Level::Gpu)),
                Some((100, "model-b")),
                false,
                false,
                16 * gib,
                Some(gib),
                margin
            ),
            QueuedPrewarmDecision::Send(executor_api::Level::Ram)
        );

        // Queue order changed to model-c -> immediately switch prewarm to model-c.
        assert_eq!(
            decide_queued_prewarm(
                Some((100, "model-b", executor_api::Level::Gpu)),
                Some((100, "model-c")),
                false,
                false,
                12 * gib,
                Some(24 * gib),
                margin
            ),
            QueuedPrewarmDecision::Send(executor_api::Level::Gpu)
        );

        // Queued job cancelled / empty queue -> Cancel immediately!
        assert_eq!(
            decide_queued_prewarm(
                Some((100, "model-b", executor_api::Level::Gpu)),
                None,
                false,
                false,
                0,
                Some(24 * gib),
                margin
            ),
            QueuedPrewarmDecision::Cancel
        );
    }
}
