//! Predicted-request pre-staging and speculative background GPU preloading (`cl-1123`, `cl-1318`).
//!
//! Submits speculative GPU loads as `Priority::Batch` into `Engine::NodeScheduler` so
//! `Core` enforces fairness, VRAM/host-RAM limits, and immediate preemption on foreground demand.

use super::*;
use crate::scheduler::shell::{JobAction, JobMeta};
use crate::scheduler::types::{JobSpec, Priority};
use std::collections::BTreeSet;
use std::sync::mpsc;

/// A predicted request the machine may load: its list item's run, and the call it plans.
pub(crate) struct Predicted {
    /// Sent as `cozy:upcoming:<key>` or `cozy:prepare:<key>`.
    pub caller: crate::execution::RunName,
    pub actor: String,
    /// Its local private project.
    pub project: Option<String>,
    pub held: HeldGeneration,
    pub plan: Plan,
    /// Its on-demand models its request reads (by parameter).
    pub build: Vec<String>,
    /// `api::machine::Predicted::soon`.
    pub soon: bool,
}

/// Why nothing goes on the GPU ahead on a person's own computer.
pub(super) const SHARED: &str = "other programs use this computer's GPU as well";

#[derive(Default)]
pub(super) struct Ahead {
    items: Mutex<Vec<Arc<Item>>>,
    /// Each item planned (by actor and caller id) since this machine started, or since its list last named it.
    planned: Mutex<BTreeSet<(String, String)>>,
    loading: Mutex<Option<Loading>>,
    /// Its thread, started with the first item.
    serving: std::sync::OnceLock<()>,
}

struct Item {
    predicted: Predicted,
    /// What its call reads up front, in bytes.
    need: u64,
    /// On a computer it shares: the swap that was free as this was listed.
    swap: Option<u64>,
    swapped: std::sync::atomic::AtomicBool,
    state: Mutex<ItemState>,
}

#[derive(Default)]
struct ItemState {
    held_back: String,
    failed: bool,
    settled: bool,
    staged: Option<Arc<crate::stage::Stage>>,
}

struct Loading {
    actor: String,
    caller: crate::execution::RunName,
    construction: String,
    job_id: crate::scheduler::JobId,
    gpus: Vec<u32>,
    halted: Option<Instant>,
}

/// Swap that may fill while an item is read ahead, as any computer writes a little.
const SWAPPED: u64 = 64 << 20;

impl Item {
    /// The computer has swapped other programs out since this was listed: nothing more is read for it.
    fn swaps(&self) -> bool {
        if self.swap.is_some_and(|free| host_memory::swap().1 + SWAPPED < free) {
            self.swapped.store(true, Ordering::Relaxed);
        }
        self.swapped.load(Ordering::Relaxed)
    }

    fn selected(&self) -> Vec<(String, Vec<String>)> {
        let predicted = &self.predicted;
        let built = |slot: &&PlanSlot| {
            !slot.on_demand || predicted.build.contains(&slot.binding.model_parameter_name)
        };
        merged(predicted.plan.slots.iter().filter(built))
            .into_iter()
            .map(|selected| (selected.manifest, selected.components))
            .collect()
    }

    fn hold_back(&self, why: &str) -> bool {
        let mut state = self.state.lock().unwrap();
        let changed = state.held_back != why;
        if changed {
            why.clone_into(&mut state.held_back);
        }
        changed
    }
}

pub(super) fn gib(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

impl Pool {
    /// On a computer it shares, the machine gets only that ready which somebody is about to ask for (`soon`), and in RAM alone: its GPU's memory
    /// is the other programs' as well.
    fn loads_ahead(&self, soon: bool) -> bool { soon || self.config.host.mode == HostMode::Dedicated }

    /// `predicted`'s weights are here: schedule background staging and GPU preload via `NodeScheduler`.
    pub(crate) fn predict(self: &Arc<Self>, engine: &Arc<Engine>, predicted: Predicted) {
        if !self.loads_ahead(predicted.soon)
            || predicted.plan.degree == 0
            || predicted.plan.slots.is_empty()
        {
            return;
        }
        let built = |slot: &&PlanSlot| {
            !slot.on_demand || predicted.build.contains(&slot.binding.model_parameter_name)
        };
        let need = predicted
            .plan
            .slots
            .iter()
            .filter(built)
            .map(|slot| slot.selected_encoded_bytes)
            .sum();
        self.ahead
            .planned
            .lock()
            .unwrap()
            .insert((predicted.actor.clone(), predicted.caller.sent_as().to_owned()));
        {
            let mut items = self.ahead.items.lock().unwrap();
            items.retain(|item| {
                !(item.predicted.actor == predicted.actor
                    && item.predicted.caller.sent_as() == predicted.caller.sent_as())
            });
            items.push(Arc::new(Item {
                predicted,
                need,
                swap: (self.config.host.mode == HostMode::Shared).then(|| host_memory::swap().1),
                swapped: false.into(),
                state: Mutex::default(),
            }));
        }
        let (pool, woken) = (Arc::downgrade(self), Arc::downgrade(engine));
        self.ahead.serving.get_or_init(|| {
            let started = std::thread::Builder::new()
                .name("load-ahead".into())
                .spawn(move || serve(&pool, &woken));
            if let Err(error) = started {
                tracing::warn!("predicted requests won't load ahead: {error}");
            }
        });
        engine.notify_activity();
    }

    /// `actor`'s lists changed: drop unlisted items.
    pub(crate) fn unlist(&self, actor: &str) {
        let named = |item: &Arc<Item>| {
            item.predicted.actor != actor
                || crate::ahead::rank(actor, item.predicted.caller.sent_as()).is_some()
        };
        self.ahead.items.lock().unwrap().retain(named);
        self.ahead
            .planned
            .lock()
            .unwrap()
            .retain(|(of, caller)| of != actor || crate::ahead::rank(actor, caller).is_some());
    }

    /// Halts any in-flight speculative `load_ahead` and staging reads and clears queued items
    /// (`POST /v1/evict`). Never touches active foreground runs.
    pub(crate) fn halt_all_ahead(&self) {
        let items = std::mem::take(&mut *self.ahead.items.lock().unwrap());
        self.ahead.planned.lock().unwrap().clear();
        for item in &items {
            if let Some(stage) = item.state.lock().unwrap().staged.clone() {
                if !stage.ended() && !stage.stopped() {
                    stage.stop();
                }
            }
        }
        let canceled = {
            let mut loading = self.ahead.loading.lock().unwrap();
            loading
                .as_mut()
                .filter(|l| l.halted.is_none())
                .map(|l| {
                    l.halted = Some(Instant::now());
                    (l.job_id, l.caller.clone())
                })
        };
        if let Some((job_id, caller)) = canceled {
            self.scheduler.cancel_job(job_id, "evict_idle");
            tracing::info!(run = %caller, "load ahead: halted by explicit GPU eviction");
        }
    }

    /// Whether `actor`'s `caller` has not yet been planned for load-ahead since boot or relist.
    pub(crate) fn plans_again(&self, actor: &str, caller: &str, soon: bool) -> bool {
        self.loads_ahead(soon)
            && self
                .ahead
                .planned
                .lock()
                .unwrap()
                .insert((actor.to_owned(), caller.to_owned()))
    }

    /// A predicted request is loading now, or its weights are being staged into RAM.
    pub(crate) fn loading_ahead(&self) -> bool {
        let loading = self.ahead.loading.lock().unwrap().is_some();
        loading
            || self.ahead.items.lock().unwrap().iter().any(|item| {
                item.state
                    .lock()
                    .unwrap()
                    .staged
                    .as_ref()
                    .is_some_and(|stage| !stage.ended())
            })
    }

    /// Foreground calls are waiting: stop mismatched speculative staging and cancel mismatched
    /// background loads in `NodeScheduler`.
    pub(crate) fn yield_to(&self, waiting: &[String]) {
        for item in self.ahead.items.lock().unwrap().iter() {
            let staged = item.state.lock().unwrap().staged.clone();
            if let Some(stage) = staged.filter(|stage| !stage.ended() && !stage.stopped()) {
                if waiting
                    .iter()
                    .any(|construction| *construction != item.predicted.plan.construction)
                {
                    stage.stop();
                    tracing::info!(
                        run = %item.predicted.caller,
                        "stage ahead: stopped for a run waiting for the GPU, {} of {} in RAM",
                        gib(stage.done()),
                        gib(stage.total())
                    );
                }
            }
        }
        let canceled = {
            let mut loading = self.ahead.loading.lock().unwrap();
            loading
                .as_mut()
                .filter(|l| {
                    l.halted.is_none()
                        && waiting.iter().any(|construction| *construction != l.construction)
                })
                .map(|l| {
                    l.halted = Some(Instant::now());
                    (l.job_id, l.caller.clone())
                })
        };
        if let Some((job_id, caller)) = canceled {
            self.scheduler.cancel_job(job_id, "foreground_demand");
            tracing::info!(run = %caller, "load ahead: yielded GPU to waiting foreground run");
        }
    }

    /// Readiness state for `actor`'s predicted item `caller` (`StatusFrame::ahead`).
    pub(crate) fn readiness(&self, actor: &str, caller: &str) -> Option<api::machine::Readiness> {
        let item = self
            .ahead
            .items
            .lock()
            .unwrap()
            .iter()
            .find(|item| item.predicted.actor == actor && item.predicted.caller.sent_as() == caller)
            .cloned()?;
        let at = |stage: &str, reason: String| {
            Some(api::machine::Readiness {
                stage: stage.into(),
                total: item.need,
                reason,
                ..Default::default()
            })
        };
        let loading = self
            .ahead
            .loading
            .lock()
            .unwrap()
            .as_ref()
            .filter(|loading| loading.actor == actor && loading.caller.sent_as() == caller)
            .map(|loading| loading.gpus.clone());
        if let Some(gpus) = loading {
            return Some(api::machine::Readiness {
                stage: "loading".into(),
                total: item.need,
                gpus,
                ..Default::default()
            });
        }
        let warm_on_gpu = self.level(&item.predicted.plan.construction) == Some(Level::Gpu);
        // Not held while files are looked at: a run that takes the GPU asks for it (`yield_to`).
        let (staged, held_back) = {
            let state = item.state.lock().unwrap();
            (state.staged.clone(), state.held_back.clone())
        };
        if warm_on_gpu {
            return at("loaded", String::new()).map(|loaded| api::machine::Readiness {
                done: item.need,
                ..loaded
            });
        }
        if let Some(stage) = staged.filter(|s| s.done() > 0 || !s.ended()) {
            let (name, done) = match stage.ended() {
                false => ("staging", stage.done()),
                true => ("staged", stage.resident()),
            };
            return Some(api::machine::Readiness {
                stage: name.into(),
                done,
                total: stage.total(),
                reason: held_back,
                ..Default::default()
            });
        }
        if !held_back.is_empty() {
            return at("ready", held_back);
        }
        None
    }

    fn ranked(&self) -> Vec<Arc<Item>> {
        let mut items = self.ahead.items.lock().unwrap();
        items.retain(|item| {
            crate::ahead::rank(&item.predicted.actor, item.predicted.caller.sent_as()).is_some()
        });
        let mut ranked = items.clone();
        ranked.sort_by_key(|item| crate::ahead::rank(&item.predicted.actor, item.predicted.caller.sent_as()));
        ranked
    }

    fn load_next(self: &Arc<Self>, engine: &Arc<Engine>) -> bool {
        let items = self.ranked();
        let mut changed = false;
        for item in &items {
            {
                let st = item.state.lock().unwrap();
                if st.failed || st.settled {
                    continue;
                }
            }
            if self.level(&item.predicted.plan.construction) == Some(Level::Gpu) {
                changed |= item.hold_back("");
                continue;
            }
            match self.try_load(engine, item) {
                Ok(()) => return true,
                Err((why, busy)) => {
                    changed |= item.hold_back(&why);
                    if busy {
                        break;
                    }
                }
            }
        }
        self.stage_next(engine, &items) || changed
    }

    pub(super) fn loading_call(&self, engine: &Engine) -> bool {
        gpu_request_queued(engine, None) || self.active_gpu_loading()
    }

    /// Whether nothing is read ahead now. On a computer it shares, neither while a call runs: that may take its weights from the page cache again
    /// and again, and what's read ahead would push them out.
    pub(super) fn gives_way(&self, engine: &Engine) -> bool {
        self.loading_call(engine) || (self.config.host.mode == HostMode::Shared && self.scheduler.gpu_occupancy().iter().any(|gpu| gpu.busy))
    }

    fn stage_next(self: &Arc<Self>, engine: &Arc<Engine>, items: &[Arc<Item>]) -> bool {
        if self.gives_way(engine) {
            return false;
        }
        let mut before = 0u64;
        for item in items {
            if self.level(&item.predicted.plan.construction) == Some(Level::Gpu) || item.swaps() {
                continue;
            }
            let held_back = {
                let state = item.state.lock().unwrap();
                match &state.staged {
                    _ if state.failed => continue,
                    Some(stage) if !stage.ended() => return false,
                    Some(stage) if !stage.stopped() => {
                        before += stage.done();
                        continue;
                    }
                    _ => state.held_back.clone(),
                }
            };
            let chunks = self.to_stage(&item.selected());
            if chunks.is_empty() {
                continue;
            }
            let room = move |cached: u64| {
                varena::ledger::host::budget()
                    .room()
                    .saturating_sub(i64::try_from(before.saturating_add(cached)).unwrap_or(i64::MAX))
            };
            let (listed, pool, woken) =
                (Arc::downgrade(item), Arc::downgrade(self), Arc::downgrade(engine));
            let (looks, wakes) = (Arc::downgrade(self), Arc::downgrade(engine));
            let live = move || {
                let calls = |pool: Arc<Pool>| {
                    wakes
                        .upgrade()
                        .is_some_and(|engine| !pool.gives_way(&engine))
                };
                listed.upgrade().is_some_and(|item| !item.swaps()) && looks.upgrade().is_some_and(calls)
            };
            let (caller, construction) = (
                item.predicted.caller.clone(),
                item.predicted.plan.construction.clone(),
            );
            let ended = move |stage: &crate::stage::Stage| {
                let (read, ms) = (stage.read(), stage.took_ms());
                let why = match (stage.stopped(), stage.short()) {
                    (true, _) => "; stopped",
                    (false, true) => "; the rest didn't fit in the host's room",
                    _ => "",
                };
                tracing::info!(
                    run = %caller,
                    "stage ahead: {} of {} in RAM in {ms} ms ({} cached, {} read at {:.2} GB/s){why}",
                    gib(stage.done()),
                    gib(stage.total()),
                    gib(stage.cached()),
                    gib(read),
                    read as f64 / (ms.max(1) as f64 * 1e6),
                );
                if let Some(pool) = pool.upgrade() {
                    pool.notes.note(serde_json::json!({
                        "event": "stage_ahead",
                        "run": caller.to_string(),
                        "plan": construction,
                        "total_mib": stage.total() >> 20,
                        "cached_mib": stage.cached() >> 20,
                        "read_mib": read >> 20,
                        "ms": ms,
                        "stopped": stage.stopped(),
                        "short": stage.short(),
                    }));
                }
                if let Some(engine) = woken.upgrade() {
                    engine.notify_activity();
                }
            };
            tracing::info!(
                run = %item.predicted.caller,
                "stage ahead: its weights into RAM ({held_back})"
            );
            item.state.lock().unwrap().staged =
                Some(crate::stage::start(&self.store, chunks, room, live, true, ended));
            return true;
        }
        false
    }

    /// Submit one speculative background GPU load (`Priority::Batch`) to `NodeScheduler`.
    fn try_load(self: &Arc<Self>, engine: &Arc<Engine>, item: &Arc<Item>) -> Result<(), (String, bool)> {
        if self.config.host.mode != HostMode::Dedicated {
            return Err((SHARED.into(), false));
        }
        let plan = &item.predicted.plan;
        let absent = merged(plan.slots.iter().filter(|slot| !slot.on_demand))
            .into_iter()
            .any(|selected| !crate::access::whole(&self.store, &selected.manifest, &selected.components));
        if absent {
            return Err(("its weights aren't all here".into(), false));
        }
        if !self.can_be_read(plan) {
            return Err((AWAY.into(), false));
        }
        if gpu_request_queued(engine, None) {
            return Err(("a run is waiting for the GPU".into(), true));
        }
        if !self.scheduler.gpu_occupancy().iter().any(|o| !o.out_of_service && !o.busy) {
            return Err(("a run holds the GPU".into(), true));
        }
        let job_id = self.host_budget.alloc_job_id();
        let (tx, rx) = mpsc::channel();
        let native = item.predicted.held.record.native_executor.as_ref();
        let min_activation = min_activation_vram_bytes_for(entrypoint_capabilities_for_plan(
            &item.predicted.held,
            None,
            &plan.entrypoint,
        ));
        let per_rank_vram_bytes = self.plan_per_rank_vram_bytes(plan, native, min_activation);
        let spec = JobSpec {
            id: job_id,
            priority: Priority::Batch,
            model_key: plan.construction.clone(),
            allowed_widths: vec![1],
            is_gang_capable: false,
            per_rank_vram_bytes,
            // Nobody waits for it: with less it isn't worth loading.
            needs_vram_bytes: Some(per_rank_vram_bytes),
            concurrent_vram_bytes: plan_concurrent_vram_bytes(plan, native, min_activation),
            per_rank_host_ram_bytes: self
                .plan_strassen_host_ram_bytes(plan)
                .min(self.host_budget.total_budget_bytes()),
            per_rank_host_ram_credit_bytes: self
                .plan_strassen_host_ram_credit_bytes(plan)
                .min(self.host_budget.total_budget_bytes()),
            ..JobSpec::default()
        };
        *self.ahead.loading.lock().unwrap() = Some(Loading {
            actor: item.predicted.actor.clone(),
            caller: item.predicted.caller.clone(),
            construction: plan.construction.clone(),
            job_id,
            gpus: Vec::new(),
            halted: None,
        });
        self.scheduler.submit_job(
            spec,
            JobMeta::default(),
            JobAction::OnDispatch(Box::new(move |res| {
                let _ = tx.send(res);
            })),
        );
        // Close the `yield_to`-vs-`submit_job` race window: if foreground demand already halted
        // this entry before `submit_job` reached the reactor, cancel it again now.
        if self
            .ahead
            .loading
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|l| l.job_id == job_id && l.halted.is_some())
        {
            self.scheduler.cancel_job(job_id, "foreground_demand");
        }
        let grant = match rx.recv() {
            Ok(Ok(grant)) => grant,
            Ok(Err(why)) => {
                self.ahead.loading.lock().unwrap().take();
                return Err((why, true));
            }
            Err(_) => {
                self.ahead.loading.lock().unwrap().take();
                return Err(("scheduler stopped".into(), true));
            }
        };
        if grant.yield_flag.load(Ordering::Acquire)
            || self
                .ahead
                .loading
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|l| l.job_id == job_id && l.halted.is_some())
        {
            grant.finish(false, "yielded");
            self.ahead.loading.lock().unwrap().take();
            item.hold_back("a run took the GPU; it loads again once the GPU is idle");
            return Ok(());
        }
        let primary_ordinal = grant.primary_ordinal() as usize;
        if let Some(loading) = self.ahead.loading.lock().unwrap().as_mut() {
            loading.gpus = vec![self.index(primary_ordinal)];
        }
        engine.notify_activity();
        let res = self.prewarm_on_gpu(
            engine,
            &item.predicted.held,
            plan.clone(),
            grant,
            &item.predicted.build,
        );
        let loading = self.ahead.loading.lock().unwrap().take();
        let halted = loading.as_ref().and_then(|l| l.halted);
        match res {
            Ok(()) => {
                let mut st = item.state.lock().unwrap();
                st.settled = true;
                st.held_back.clear();
            }
            Err(_) if halted.is_some() => {
                item.hold_back("a run took the GPU; it loads again once the GPU is idle");
            }
            Err(err) => {
                let mut st = item.state.lock().unwrap();
                st.failed = true;
                st.held_back = format!("its load failed: {err}");
            }
        }
        Ok(())
    }
}

fn serve(pool: &Weak<Pool>, woken: &Weak<Engine>) {
    loop {
        let (Some(this), Some(engine)) = (pool.upgrade(), woken.upgrade()) else {
            return;
        };
        if this.stopped.load(Ordering::Acquire) {
            return;
        }
        let epoch = engine.activity_epoch();
        if this.load_next(&engine) {
            engine.notify_activity();
        }
        drop(this);
        engine.wait_activity(epoch, None);
    }
}
