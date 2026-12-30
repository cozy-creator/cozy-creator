//! The machine's sole dispatch policy; the engine only journals/supervises. Every run takes
//! one path: its plan (journaled when it binds models, else weightless) on the pool.
use platform::process::Birth;
use crate::{
    catalog::{Catalog, HeldGeneration},
    execution::Engine,
    gpu_service::{Plan, Pool},
    journal::Execution,
    others::{Others, Read},
    sealed_vault::RunKey,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    io,
    path::Path,
    sync::{Arc, Mutex},
};

/// What one public submission calls on its generation.
#[derive(Default)]
pub(crate) struct Call {
    pub entrypoint: String,
    pub input: Value,
    pub attention_kernel: String,
    pub attention_capture: String,
    pub project_scope: Option<String>,
    pub gpus: u32,
    pub lane: String,
    pub priority: api::machine::Priority,
    pub inputs: Vec<crate::journal::InputFile>,
    /// GPUs its plan runs on: 0 deviceless.
    pub degree: u32,
    /// A root's widths here (`Invocation::widths`).
    pub widths: Vec<u32>,
    /// A child run's parent execution id.
    pub parent: String,
    /// The callee App a child run calls in its parent's environment; empty for the root's.
    pub application: String,
}

/// One GPU run tracked in `Service::submitted_gpu_jobs`: its scheduler submission and whether its
/// cancellation has already been forwarded to `NodeScheduler` (`cl-1599`).
struct TrackedGpuJob {
    sent: crate::gpu_service::Submitted,
    cancel_forwarded: bool,
}

pub(crate) struct Service {
    pub engine: Arc<Engine>,
    pub catalog: Catalog,
    /// Built-in package registry backed by `<runtime> [__cozy_runtime] --describe` (`cr-426`).
    builtins: std::sync::RwLock<crate::registry::Builtins>,
    parallelism: usize,
    stopped: Mutex<bool>,
    retained: Mutex<HashMap<RunKey, HeldGeneration>>,
    pool: Mutex<Option<Arc<Pool>>>,
    /// The child-call broker and weights grants.
    calls: Mutex<Option<Arc<crate::calls::Calls>>>,
    /// The TensorFS store's caches (`Publisher::reclaim`), swept with the machine's.
    publisher: Mutex<Option<Arc<crate::published::Publisher>>>,
    /// Single daemon-owned StoreWriter handle governing leases, reconciliation, and unified DiskBudget.
    store_writer: Mutex<Option<crate::storage::SharedStoreWriter>>,
    startup_gpu_births: Mutex<Vec<Birth>>,
    /// This machine's birth: a fenced leader's group members born before it are its
    /// previous incarnation's followers.
    started_ticks: u64,
    /// GPU runs already submitted to `Engine::NodeScheduler` (keyed by scope-qualified `RunKey`).
    submitted_gpu_jobs: Mutex<HashMap<RunKey, TrackedGpuJob>>,
    /// Each run left waiting by a dispatch pass: since when, and what for, as this machine's log said it (cl-1086).
    waits: Mutex<HashMap<RunKey, (std::time::Instant, String)>>,
    /// Join handle for the `machine-dispatch` thread so `force_stop` waits for it to exit before
    /// in-process locks (`owner.lock`, `store_claim`) are released.
    dispatch_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Join handle and stop flag for the `machine-reclaim` thread so `force_stop` wakes and joins
    /// it before in-process locks (`owner.lock`, `store_claim`) are released (eliminating
    /// use-after-unlock sweep races and shared-condvar lost-wakeup hangs).
    reclaim_stop: Arc<std::sync::atomic::AtomicBool>,
    reclaim_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

const SWEEP_EVERY: std::time::Duration = crate::reclaim::IDLE;

/// Whether an executor this machine run does not supervise still fences GPU dispatch: it, or a
/// member of its group born before `before`, is alive and not stuck in the kernel after its kill.
/// One stuck (D state) is shown in the machine's status and fences nothing: what it holds stays
/// held, its GPU memory included, as NVML reads it.
fn holds_gpus(birth: &Birth, before: u64) -> bool {
    let left = left(birth, before);
    !left.is_empty() && !platform::contain::all_stuck(&left)
}
/// `birth`'s group from before `before`, as far as it has not exited.
fn left(birth: &Birth, before: u64) -> Vec<Birth> {
    let mut left: Vec<Birth> = platform::process::group_members(birth)
        .into_iter()
        .filter(|m| m.start_ticks < before && m.state().is_ok_and(|s| s != platform::process::State::Gone))
        .collect();
    if !birth.ended().unwrap_or(false) {
        left.push(birth.clone());
    }
    left
}
impl Service {
    pub(crate) fn open(root: &Path, generations: &Path, parallelism: usize, store: Arc<crate::storage::Store>) -> io::Result<Arc<Self>> {
        Self::open_with_options(
            root,
            generations,
            parallelism,
            store,
            false,
            api::config::EncryptObjects::Off,
            false,
            crate::sealed_vault::no_swap,
            false,
        )
    }

    pub(crate) fn open_with_zero_trace(
        root: &Path,
        generations: &Path,
        parallelism: usize,
        store: Arc<crate::storage::Store>,
        zero_trace: bool,
        register_global_ephemeral: bool,
    ) -> io::Result<Arc<Self>> {
        let encrypt_objects = if zero_trace {
            api::config::EncryptObjects::Ephemeral
        } else {
            api::config::EncryptObjects::Off
        };
        Self::open_with_options(
            root,
            generations,
            parallelism,
            store,
            zero_trace,
            encrypt_objects,
            register_global_ephemeral,
            crate::sealed_vault::no_swap,
            false,
        )
    }

    pub(crate) fn open_with_options(
        root: &Path,
        generations: &Path,
        parallelism: usize,
        store: Arc<crate::storage::Store>,
        zero_trace: bool,
        encrypt_objects: api::config::EncryptObjects,
        register_global_ephemeral: bool,
        swap: fn() -> api::machine::Swap,
        keeps: bool,
    ) -> io::Result<Arc<Self>> {
        if parallelism == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CPU parallelism must be positive",
            ));
        }
        let engine = Engine::open_with_options(
            &root.join("execution"),
            store,
            zero_trace,
            encrypt_objects,
            register_global_ephemeral,
            swap,
        )?;
        // A machine that keeps projects runs nothing that lies in its folders: what's installed is in memory, and none is at each start.
        let in_memory = match (keeps, engine.sealed_vault()) {
            (false, _) => None,
            (true, None) => return Err(io::Error::new(io::ErrorKind::InvalidInput, "--identity needs encrypted projects (machine.encrypt_objects)")),
            // Without memory to keep files in it could run nothing of a project: it doesn't start.
            (true, Some(vault)) => {
                vault.keep();
                Some(vault.need_memory()?.join("generations"))
            }
        };
        let generations = in_memory.as_deref().unwrap_or(generations);
        // A completed request does not prove its retained CUDA context ended. A prior
        // machine's executor cannot be adopted (nothing can reach it), so it is ended now
        // and GPU admission stays fenced until its exit is observed.
        let mut cursor = 0;
        let mut seen = HashSet::new();
        let mut startup_gpu_births = vec![];
        let started_ticks = Birth::own()?.start_ticks;
        // Sealed-vault workers boot with zero keys in RAM (all scopes start locked), so there is
        // no unlocked journal at boot to scan prior GPU births.
        let skip_startup_journal = engine.sealed_vault().is_some();
        if !skip_startup_journal {
            loop {
                let page = engine.gpu_births_after(cursor, 256)?;
                if page.is_empty() {
                    break;
                }
                for (id, birth) in page {
                    cursor = id;
                    let alive = !birth.ended().unwrap_or(false)
                        || crate::process::group_outlives(&birth, started_ticks);
                    if alive && seen.insert((birth.pid, birth.boot_id.clone(), birth.start_ticks)) {
                        // A follower left behind by a leader that already ended is ended too.
                        for member in platform::process::group_members(&birth) {
                            if member.start_ticks < started_ticks {
                                if let Ok(Some(exact)) = platform::process::Exact::open(&member) {
                                    let _ = exact.kill();
                                }
                            }
                        }
                        if let Err(error) = engine.end_orphan(birth.clone()) {
                            tracing::warn!("GPU startup birth remains fenced: {error}");
                        }
                        startup_gpu_births.push(birth);
                    }
                }
            }
        }
        // Descendants of those executors (a setsid daemon, a compile worker) live on in the
        // executors' own scopes; every such scope of this machine is ended now.
        match platform::contain::Scope::sweep(&platform::contain::namespace(root)) {
            Ok(0) => (),
            Ok(held) => tracing::info!(target: crate::config::MACHINE, "ended {held} process(es) left in earlier executor scopes"),
            Err(error) if error.is_unsupported() => (),
            Err(error) => return Err(io::Error::other(error)),
        }
        // A project whose folder went while this machine wasn't running leaves nothing here (cl-1031). Its records said which processes
        // to end.
        engine.forget_gone_projects(None);
        let service = Arc::new(Self {
            catalog: Catalog::new(generations)?.with_private(engine.memory_root().map(|root| root.join("generations"))),
            engine,
            builtins: std::sync::RwLock::new(crate::registry::Builtins::shared().clone()),
            parallelism,
            stopped: Mutex::new(false),
            retained: Mutex::new(HashMap::new()),
            pool: Mutex::new(None),
            calls: Mutex::new(None),
            publisher: Mutex::new(None),
            store_writer: Mutex::new(None),
            startup_gpu_births: Mutex::new(startup_gpu_births),
            started_ticks,
            submitted_gpu_jobs: Default::default(),
            waits: Default::default(),
            dispatch_thread: Mutex::new(None),
            reclaim_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            reclaim_thread: Mutex::new(None),
        });
        if !skip_startup_journal {
            service.engine.reconcile()?;
            // Its first sweep is the reclaim thread's (`reclaim_loop`): a long one never delays serving.
            // Keep queued runs' generations alive, including a prior boot's. An encrypted project's run finds its own once that opens.
            for record in service.engine.nonterminal(usize::MAX)? {
                let closed = record.invocation.local_private.as_ref().is_some_and(|project| !project.ordinary);
                if let Some(held) = (!closed).then(|| service.catalog.resolve(&record.invocation.generation).ok()).flatten() {
                    service
                        .retained
                        .lock()
                        .unwrap()
                        .insert(service.engine.run_key(&record.id), held);
                }
                if let Some(pending) = record.held_outcome() {
                    for birth in pending.processes {
                        service.engine.end_orphan(birth)?;
                    }
                } else if let Some(birth) = record.process {
                    service.engine.end_orphan(birth)?;
                }
            }
            service.clear_unnamed_packages();
        }
        for old in ["gpu/interfaces", "execution/tmp/wasm-objects"] {
            let _ = std::fs::remove_dir_all(root.join(old)); // nothing uses it
        }
        let owner = service.clone();
        let dispatch = std::thread::Builder::new()
            .name("machine-dispatch".into())
            .spawn(move || owner.dispatch_loop())?;
        *service.dispatch_thread.lock().unwrap() = Some(dispatch);
        let weak = Arc::downgrade(&service);
        let reclaim_stop = service.reclaim_stop.clone();
        let reclaim = std::thread::Builder::new()
            .name("machine-reclaim".into())
            .spawn(move || Self::reclaim_loop(weak, reclaim_stop))?;
        *service.reclaim_thread.lock().unwrap() = Some(reclaim);
        Ok(service)
    }
    /// The executor pool every run runs on, once configured.
    pub(crate) fn pool(&self) -> Option<Arc<Pool>> {
        self.pool.lock().unwrap().clone()
    }
    /// Every package served by this machine's runtime registry (`GET /v1/packages`, `cr-426`).
    pub(crate) fn packages(&self) -> Result<Arc<api::registry::Registry>, String> {
        let builtins = self
            .builtins
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        builtins.packages()
    }
    #[cfg(test)]
    pub(crate) fn set_builtins(&self, builtins: crate::registry::Builtins) {
        *self.builtins.write().unwrap_or_else(|e| e.into_inner()) = builtins;
    }
    /// The pool when this machine has GPUs.
    pub(crate) fn gpu(&self) -> Option<Arc<Pool>> {
        self.pool().filter(|pool| pool.width() > 0)
    }
    pub(crate) fn calls(&self) -> Option<Arc<crate::calls::Calls>> {
        self.calls.lock().unwrap().clone()
    }
    pub(crate) fn publisher(&self) -> Option<Arc<crate::published::Publisher>> {
        self.publisher.lock().unwrap().clone()
    }
    pub(crate) fn configure_publisher(&self, publisher: Arc<crate::published::Publisher>) {
        if let Some(pool) = self.pool() { pool.set_machine(publisher.machine().clone()); }
        *self.publisher.lock().unwrap() = Some(publisher);
        // The first sweep, now its packages are configured, so the disk is measured early.
        crate::reclaim::ask();
    }
    pub(crate) fn configure_calls(&self, calls: Arc<crate::calls::Calls>) {
        *self.calls.lock().unwrap() = Some(calls);
        self.engine.notify_activity();
    }
    pub(crate) fn configure_store_writer(&self, writer: crate::storage::SharedStoreWriter) {
        writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .add_staging_dir(self.engine.run_data_root().join(if self.engine.sealed_vault().is_some() { "runs" } else { "staging" }));
        if let Some(pool) = self.pool() { pool.set_store_writer(writer.clone()); }
        *self.store_writer.lock().unwrap() = Some(writer);
    }
    pub(crate) fn complete_store_reconciliation(&self) -> io::Result<()> {
        let Some(writer) = self.store_writer.lock().unwrap().clone() else { return Ok(()) };
        let live = self.pool().map(|p| p.active_worker_leases()).unwrap_or_default();
        let rep = writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .complete_reconciliation(&live, &BTreeSet::new()).map_err(crate::storage::io_error)?;
        if !rep.released_leases.is_empty()
            || !rep.retained_leases.is_empty()
            || rep.preserved_resumable_partials > 0
            || rep.swept_orphan_partials > 0
            || rep.swept_orphan_staging > 0
        {
            tracing::info!(
                retained = rep.retained_leases.len(),
                released = rep.released_leases.len(),
                preserved_partials = rep.preserved_resumable_partials,
                swept_partials = rep.swept_orphan_partials,
                swept_staging = rep.swept_orphan_staging,
                "tensorfs: completed boot lease reconciliation -> Active"
            );
        }
        // The store deletes nothing before that. A vault's runs are looked at as it opens (`open_scope`).
        if self.engine.sealed_vault().is_none() { self.engine.finish_purges(); }
        Ok(())
    }
    /// Observation only. Unknown births stay reserved; CPU dispatch stays available.
    pub(crate) fn gpu_startup_fences(&self) -> usize {
        let mut births = self.startup_gpu_births.lock().unwrap();
        // A group's followers die with their leader (one group kill); each exit is observed.
        births.retain(|birth| holds_gpus(birth, self.started_ticks));
        births.len()
    }
    pub(crate) fn configure_pool(&self, pool: Arc<Pool>) -> io::Result<()> {
        let mut current = self.pool.lock().unwrap();
        if current.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "the executor pool is already configured",
            ));
        }
        if let Some(writer) = self.store_writer.lock().unwrap().clone() {
            pool.set_store_writer(writer);
        }
        if let Some(publisher) = self.publisher() { pool.set_machine(publisher.machine().clone()); }
        *current = Some(pool.clone());
        drop(current);
        pool.wake_on_freed(&self.engine);
        pool.watch_disks();
        if pool.width() > 0 {
            pool.watch_faults();
            pool.watch_stuck();
            pool.watch_free_memory();
            // Before this run's first GPU process: what is in use now isn't its own.
            pool.foreign_at_start();
        }
        self.changed_environment()
    }
    /// Brings restored warm sets up (`Runs::restore_warm_sets`) once a previous run's executors
    /// still exiting are gone: they fence it, as they fence requests.
    pub(crate) fn rewarm(&self, gpu: &Arc<Pool>) -> io::Result<()> {
        let (fence, started) = (self.startup_gpu_births.lock().unwrap().clone(), self.started_ticks);
        let (gpu, engine) = (gpu.clone(), self.engine.clone());
        std::thread::Builder::new().name("warm-set-restore".into()).spawn(move || {
            // An exit wakes it; each second it looks whether those left are stuck in the kernel, which `holds_gpus` gives up.
            while let Some(birth) = fence.iter().find(|birth| holds_gpus(birth, started)) {
                let exiting = left(birth, started).iter().find_map(|member| platform::process::Exact::open(member).ok().flatten());
                match exiting {
                    Some(exact) => drop(exact.wait_for(std::time::Duration::from_secs(1))),
                    None => std::thread::sleep(std::time::Duration::from_secs(1)),
                }
            }
            if !fence.is_empty() {
                gpu.ledgers_exited();
            }
            gpu.keep_all(&engine);
        })?;
        Ok(())
    }

    /// A run prepared inside itself (`runs`) names its generation, call and model plan, and how
    /// the machine memo met it; one the memo answered (`answer`) completes with that result.
    pub(crate) fn bind_prepared(
        &self,
        id: &str,
        generation: &str,
        call: Call,
        preparation: &str,
        memo: crate::journal::CallMemo,
        answer: Option<crate::journal::ResultRecord>,
    ) -> io::Result<Execution> {
        let held = self.catalog.resolve(generation)?;
        let mut invocation = held.invocation_of(&call.application, &call.entrypoint, call.input)?;
        invocation.attention_kernel = call.attention_kernel;
        invocation.attention_capture = call.attention_capture;
        invocation.project_scope = call.project_scope;
        invocation.gpus = call.gpus;
        invocation.lane = call.lane;
        invocation.priority = call.priority;
        invocation.inputs = call.inputs;
        invocation.degree = call.degree;
        invocation.widths = call.widths;
        invocation.parent = call.parent;
        // Before it's bound, as dispatch may take it at once.
        let mut retained = self.retained.lock().unwrap();
        // Waiting runs of a package share its record.
        let shared = retained.values().find(|other| other.is(&held)).cloned();
        let earlier = retained.insert(self.engine.run_key(id), shared.unwrap_or_else(|| held.clone()));
        drop(retained);
        drop((earlier, held));
        // A run doesn't fail because the journal can't take what it's bound to, or its known answer, just now: it says what it waits for,
        // and goes on once the journal takes a write. What other runs do meanwhile changes nothing, so it isn't woken by that.
        let bind = || self.engine.bind_prepared(id, invocation.clone(), preparation, memo.clone(), answer.clone());
        let (mut bound, mut said) = (bind(), None);
        while let Err(error) = &bound {
            let why = crate::journal::waits_for(error);
            if why.is_none() || self.stopping() { break; }
            if said != why {
                tracing::warn!(run = id, "a run that is ready to start is {}", why.unwrap_or_default());
                said = why;
            }
            // Refused too if this engine never observed the run: showing it takes a write then.
            let _ = self.engine.waiting_to_write(id, error);
            std::thread::sleep(std::time::Duration::from_secs(1));
            bound = self.engine.writable(id).and_then(|()| bind());
        }
        bound
    }
    /// Lets go of the packages of runs that have ended. One in a project's folder is closed by that project's own thread: a folder that
    /// doesn't answer holds up no other run.
    fn let_go_of_ended(&self) {
        let mut ended: Vec<RunKey> = self.retained.lock().unwrap().keys().cloned().collect();
        ended.retain(|key| match self.engine.state_in_scope(key) {
            Ok(state) => state.terminal(),
            Err(error) => error.kind() == io::ErrorKind::NotFound,
        });
        let mut retained = self.retained.lock().unwrap();
        let mut others = vec![];
        for package in ended.iter().filter_map(|key| retained.remove(key)) {
            match package.project.clone() {
                Some(project) => self.engine.later_by(project, move || drop(package)),
                None => others.push(package),
            }
        }
        drop(retained);
    }
    /// Before `project` closes: nothing holds a package in it for a run that has ended.
    pub(crate) fn let_go_in(&self, project: &str) {
        self.let_go_of_ended();
        self.engine.caught_up(project);
    }
    /// An install or GPU configuration changed what can dispatch.
    pub(crate) fn changed_environment(&self) -> io::Result<()> {
        self.engine.notify_activity();
        Ok(())
    }
    /// A package installed: updates reclaim accounting and notifies activity.
    pub(crate) fn installed(&self, _held: &HeldGeneration) {
        crate::reclaim::environments_changed();
        self.engine.notify_activity();
    }
    /// No job: a run waiting for its sender's access is kept in the journal, not held up here.
    pub(crate) fn idle(&self) -> io::Result<bool> {
        Ok(!self.engine.jobs(i64::MAX)?.0)
    }
    /// While `held` (an update activating), no new root run starts: queued runs are journaled and start after the restart.
    pub(crate) fn hold_while(&self, held: impl Fn() -> bool + Send + Sync + 'static) {
        self.engine.hold_while(held);
    }
    /// This computer's machine idle a while: every idle executor outside the warm sets ends, and
    /// what it held goes back.
    pub(crate) fn release_idle(&self) {
        if let Some(pool) = self.pool() {
            pool.release_idle();
        }
    }
    /// A warm set member is kept in memory here: this computer's machine stays up for it.
    pub(crate) fn keeps_warm(&self) -> bool {
        self.pool().is_some_and(|pool| pool.keeps_warm())
    }
    /// [`Self::stop`] for a machine that nobody uses. A thread may work for a project just then, as one that the lease's return woke:
    /// it's waited for. A job, or a thread that doesn't move any more, ends that.
    pub(crate) fn stop_unused(&self) -> io::Result<bool> {
        loop {
            let projects = self.engine.projects();
            let left = crate::private_io::wait_out(&projects, || !crate::private_io::working(&projects) || !self.idle().unwrap_or(false));
            if self.stop()? {
                return Ok(true);
            }
            if !left.is_empty() || !self.idle()? {
                return Ok(false);
            }
        }
    }
    pub(crate) fn stop(&self) -> io::Result<bool> {
        let mut stopped = self.stopped.lock().unwrap();
        // Whoever still waits for a project's folder keeps the store open, so the next start would find it taken.
        if !self.idle()? || crate::private_io::working(&self.engine.projects()) {
            return Ok(false);
        }
        *stopped = true;
        self.reclaim_stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(pool) = self.pool() {
            pool.stop()?;
        }
        self.engine.write_last();
        self.engine.flush_and_lock_sealed();
        self.engine.notify_activity();
        crate::reclaim::wake_all();
        Ok(true)
    }
    #[cfg(test)]
    pub(crate) fn job(&self, run: &RunKey) -> Option<crate::scheduler::JobId> {
        self.submitted_gpu_jobs.lock().unwrap().get(run).map(|entry| entry.sent.job)
    }
    /// Stops the dispatch loop and executor pool unconditionally (used during in-process
    /// host shutdown). Always wakes waiters and joins `machine-dispatch` even if `pool.stop()`
    /// returns an error, so no thread touches the journal or store after locks are dropped.
    #[cfg(test)]
    pub(crate) fn threads_joined(&self) -> bool {
        self.dispatch_thread.lock().unwrap().is_none()
            && self.reclaim_thread.lock().unwrap().is_none()
    }

    /// Whether this machine is stopping, or stopped.
    pub(crate) fn stopping(&self) -> bool {
        *self.stopped.lock().unwrap()
    }

    pub(crate) fn force_stop(&self) -> io::Result<()> {
        {
            let mut stopped = self.stopped.lock().unwrap();
            *stopped = true;
        }
        self.reclaim_stop.store(true, std::sync::atomic::Ordering::Release);
        let pool_result = match self.pool() {
            Some(pool) => pool.stop(),
            None => Ok(()),
        };
        self.engine.notify_activity();
        crate::reclaim::wake_all();
        if let Some(handle) = self.dispatch_thread.lock().unwrap().take() {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
        if let Some(handle) = self.reclaim_thread.lock().unwrap().take() {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
        if let Some(calls) = self.calls.lock().unwrap().take() {
            calls.stop(&self.engine);
        }
        self.engine.write_last();
        self.engine.flush_and_lock_sealed();
        self.store_writer.lock().unwrap().take();
        pool_result
    }
    /// One pass, for every run: it asks no project's folder, which may never answer.
    fn dispatch(&self) -> Vec<io::Error> {
        let scopes = self.engine.dispatch_scopes();
        let mut errors = vec![];
        for scope in &scopes {
            crate::sealed_vault::within_scope_opt(scope.as_deref(), || {
                errors.extend(self.engine.reconcile_if_needed().err());
            });
        }
        self.let_go_of_ended();
        errors.extend(self.dispatch_ready(&scopes).err());
        // A project closed meanwhile.
        errors.retain(|error| crate::sealed_vault::downcast_locked(error).is_none());
        errors
    }
    fn dispatch_loop(self: Arc<Self>) {
        let mut said = String::new();
        loop {
            let epoch = self.engine.activity_epoch();
            if *self.stopped.lock().unwrap() {
                return;
            }
            let errors = crate::private_journal::for_all(|| self.dispatch());
            self.engine.look_for_folders();
            let says = errors.iter().map(crate::private_io::kind).collect::<Vec<_>>().join("; ");
            if says != said && !says.is_empty() {
                tracing::warn!("dispatch: {says}");
            }
            said = says;
            // Dispatch wakes on events: arrival, exit, cancel, freed room, or scheduler transitions.
            // GPU fence lifts on process exit or `all_stuck` evidence (cl-1376), never a magic timeout.
            // Nothing says when a journal takes writes again, so while one doesn't, the pass looks each second.
            let unwritten = errors.iter().any(crate::journal::unwritten);
            self.engine.wait_activity(epoch, unwritten.then_some(std::time::Duration::from_secs(1)));
        }
    }
    /// Sweep disk caches each `SWEEP_EVERY` (what each keeps goes once unused that long), the first once its packages are
    /// configured; and measure what fills the disk after a sweep or when a reader saw it move (`reclaim::seen_free`).
    /// Native Varena owns GPU pressure service.
    fn reclaim_loop(weak: std::sync::Weak<Self>, stop: Arc<std::sync::atomic::AtomicBool>) {
        platform::process::background_thread(); // nice 19, idle I/O: a big cleanup never crowds out work
        let mut swept: Option<std::time::Instant> = None;
        loop {
            if stop.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            let wait = swept.map(|at| SWEEP_EVERY.saturating_sub(at.elapsed()));
            let mut asked = crate::reclaim::wait_asked_or_stopped(wait, &stop);
            if stop.load(std::sync::atomic::Ordering::Acquire)
                || weak.upgrade().is_none_or(|service| *service.stopped.lock().unwrap())
            {
                return;
            }
            if !asked.whole && asked.reclaimable > 0 {
                // Asks for `reclaimable` alone settle a moment: a busy executor's calls back to back are one measure.
                let more = crate::reclaim::wait_asked_or_stopped(Some(crate::reclaim::SETTLE), &stop);
                if stop.load(std::sync::atomic::Ordering::Acquire) {
                    return;
                }
                asked = crate::reclaim::Asked { whole: more.whole, reclaimable: asked.reclaimable.saturating_add(more.reclaimable) };
            }
            match weak.upgrade() {
                Some(service) if !*service.stopped.lock().unwrap() => {
                    let due = swept.map_or_else(|| service.publisher.lock().unwrap().is_some(), |at| at.elapsed() >= SWEEP_EVERY);
                    if due {
                        service.reclaim();
                        swept = Some(std::time::Instant::now());
                        // What no event says (a kernel compiled, an update's Runtime) is walked again each sweep.
                        crate::reclaim::environments_changed();
                    }
                    let light = !due && !asked.whole && asked.reclaimable > 0 && service.measure_reclaimable(asked.reclaimable);
                    if (due || asked.whole || asked.reclaimable > 0) && !light {
                        service.measure_usage();
                    }
                }
                _ => return,
            }
        }
    }
    fn measure_usage(&self) {
        let publisher = self.publisher.lock().unwrap().clone();
        if let Some(publisher) = publisher {
            // Installations that lie in memory take none of the disk.
            let engine = self.engine.root.parent().unwrap_or(&self.engine.root);
            let (idle, loaded) = self.letting();
            let released = crate::reclaim::every_idle(&loaded);
            let letting = crate::reclaim::Letting { ended: &idle, loaded: &loaded, released: &released };
            let writer = self.store_writer.lock().unwrap().clone();
            crate::reclaim::measure_usage(publisher.store(), writer.as_ref(), engine, &letting);
        }
    }
    /// Status's `reclaimable` alone, for `asks` asks (`reclaim::ask_reclaimable`); false when a whole measure must come first.
    fn measure_reclaimable(&self, asks: u32) -> bool {
        let Some(publisher) = self.publisher.lock().unwrap().clone() else { return true };
        let (idle, loaded) = self.letting();
        let released = crate::reclaim::every_idle(&loaded);
        let letting = crate::reclaim::Letting { ended: &idle, loaded: &loaded, released: &released };
        crate::reclaim::measure_reclaimable(publisher.store(), &letting, asks)
    }
    /// The processes of the machine's idle executors, and what each executor that takes `release` has loaded: what a download
    /// may let go (`reclaim::frees`).
    fn letting(&self) -> (BTreeSet<u32>, BTreeMap<u32, crate::gpu_service::LoadedModels>) {
        let idle = self.pool().map(|pool| pool.idle_executors().into_iter().flat_map(|(pids, _)| pids).collect()).unwrap_or_default();
        (idle, self.pool().map(|pool| pool.idle_models()).unwrap_or_default())
    }
    /// Whether what's installed here is gone with each start.
    pub(crate) fn begins_empty(&self) -> bool {
        self.engine.sealed_vault().is_some_and(|vault| vault.keeps())
    }

    /// Keeps the installation `identity` with the project that has it now, encrypted, where installations are gone with each start.
    pub(crate) fn keep_installed(&self, identity: &str) {
        let kept = || -> io::Result<()> {
            let at = self.catalog.directory(identity)?;
            let mut files = vec![];
            for name in crate::published::INSTALLED {
                match std::fs::read(at.join(name)) {
                    Err(error) if error.kind() == io::ErrorKind::NotFound => (),
                    read => files.push((name.to_owned(), read?)),
                }
            }
            self.engine.active_scope()?.keep_package(identity, &files)
        };
        if self.begins_empty() {
            if let Err(error) = kept() {
                tracing::warn!("a package isn't kept for the next start, and is installed again then: {}", crate::private_io::kind(&error));
            }
        }
    }

    /// Puts back what the project that just opened had installed, before anything of it goes on. What nothing of it names any more goes.
    pub(crate) fn bring_back_installed(&self) -> io::Result<()> {
        if !self.begins_empty() {
            return Ok(());
        }
        for identity in self.engine.active_scope()?.keep_only_packages(|| self.engine.read_journal(|journal| journal.bound_generations()))? {
            if let Err(error) = self.put_back(&identity) {
                tracing::warn!("a package kept for the next start doesn't open, and has to be installed again: {}", crate::private_io::kind(&error));
            }
        }
        Ok(())
    }

    /// Puts back the installation `identity`, if the project that's open keeps it.
    fn put_back(&self, identity: &str) -> io::Result<()> {
        match self.engine.active_scope()?.kept_package(identity)? {
            Some(files) => crate::published::put_back(&self.catalog, identity, &files),
            None => Ok(()),
        }
    }

    /// Deletes projects' own packages that nothing here names any more. One that can't be deleted is the sweep's (`reclaim`).
    fn clear_unnamed_packages(&self) {
        let unnamed = || {
            let named = self.engine.read_journal(|journal| Ok(&journal.shared_generations()? | &journal.unsettled_generations()?))?;
            Ok::<_, io::Error>(&self.catalog.of_projects()? - &named)
        };
        let deleted = unnamed().and_then(|unnamed| each(unnamed, |own| crate::reclaim::remove_generation(self.catalog.root().join(own)).map(drop)));
        if let Err(error) = deleted {
            tracing::warn!("projects' own packages that nothing uses weren't all deleted: {}", crate::private_io::kind(&error));
        }
    }
    /// Sees to it that the current encrypted project's own packages are in it, and nowhere else once that holds for each project that has them.
    pub(crate) fn own_packages_in_project(&self, actor: &str) -> io::Result<()> {
        let Some(packages) = crate::private_io::packages()? else { return Ok(()) };
        let shared = self.catalog.of_projects()?;
        each(self.engine.installations(actor)?.into_iter().map(|installed| installed.generation).filter(|own| shared.contains(own)), |own| {
            self.catalog.copy_into(&packages, &own)?;
            if self.engine.with_journal(|journal| journal.has_its_own(actor, &own))? {
                crate::reclaim::remove_generation(self.catalog.root().join(&own))?;
            }
            Ok(())
        })
    }
    /// `actor`'s installations `named` leave the journal, their warm set members and the GPU
    /// pool. Each environment no installation or unfinished run names any more is deleted,
    /// its idle executors ended first; one a process still holds is `retained` for reclaim.
    pub(crate) fn uninstall(
        &self,
        actor: &str,
        named: impl Fn(&crate::journal::Installation) -> bool,
    ) -> io::Result<(Vec<crate::journal::Installation>, u64, Vec<String>)> {
        let mut removed = vec![];
        for installed in self.engine.installations(actor)?.into_iter().filter(|i| named(i)) {
            if let Some(gone) = self.engine.remove_installation(actor, &installed.alias)? {
                removed.push(gone);
            }
        }
        let generations: std::collections::BTreeSet<String> = removed.iter().map(|i| i.generation.clone()).collect();
        // One the actor still installs (an installation this machine's pair moved past without
        // moving its environment) keeps its warm members.
        let kept: std::collections::BTreeSet<String> = self.engine.installations(actor)?.into_iter().map(|i| i.generation).collect();
        if let Some(gpu) = self.gpu() {
            gpu.drop_members(actor, &generations.difference(&kept).cloned().collect());
        }
        let bound = self.engine.bound_generations()?;
        let (mut reclaimed, mut retained) = (0u64, vec![]);
        for generation in generations.iter().filter(|g| !bound.contains(*g)) {
            if let Some(gpu) = self.gpu() {
                gpu.end_generation(generation);
            }
            match crate::reclaim::remove_generation(self.catalog.directory(generation)?)? {
                Some(bytes) => reclaimed += bytes,
                None => retained.push(generation.clone()),
            }
        }
        Ok((removed, reclaimed, retained))
    }

    /// Caches manage themselves (`reclaim`): a TTL and a low disk, never a purge verb. Each
    /// sweep logs what it freed.
    pub(crate) fn reclaim(&self) -> crate::reclaim::Swept {
        self.sweep(0, true)
    }
    /// The machine's garbage for a store admit of `incoming` bytes that finds the disk short,
    /// before the store evicts a model (`Store::on_short`): never kernels, memoized stages or
    /// run objects. Then the executors whose open models alone keep the room it needs let them go
    /// (`free_executor_holds`), so the store's eviction can take those models. True when any did.
    pub(crate) fn reclaim_for(&self, incoming: u64) -> bool {
        self.sweep(incoming, false);
        // On a disk that models share none goes for a file, and for another model the room was made before it was wanted (`room_for`).
        let Some(store) = self.store().filter(|store| store.models_leave() == 0) else {
            return false;
        };
        !self.free_executor_holds(&store, incoming).is_empty()
    }

    /// Room on the disk for the `missing` bytes of run `run`'s weights, before any is wanted: the
    /// machine's garbage, then the least recently used models no queued or running job holds,
    /// those idle executors hold open too (let go of first, or their process ended), never one in use. What it evicted is the
    /// run's warning. Refused, with the sizes and what would hold it, only when even all of that
    /// would not fit; a disk it cannot measure is said and not judged. On a person's own computer only what nobody chose and
    /// old models go (`Store::make_room_for_model`), and else it's refused with what the person can do (cl-1762). Downloads of these
    /// that were cut go on where they were, unless they have to make room with the rest.
    pub(crate) fn room_for(&self, run: &str, coming: crate::reclaim::Coming) -> Result<(), String> {
        let (missing, cut) = (coming.bytes(), coming.cut);
        let Some(store) = self.store().filter(|_| missing > 0) else {
            return Ok(());
        };
        crate::reclaim::agreed(&store, &self.engine, run, &coming)?;
        let size = crate::reclaim::size;
        let warn = |text: String| {
            if let Err(error) = self.engine.append_warning(run, &text) {
                crate::private_io::warning(&self.engine, run, format_args!("{text} ({error})"));
            }
        };
        // Its caller hears how much they take, as its quote may have counted less.
        let refused = |why: String| {
            if let Err(error) = self.engine.needs(run, crate::journal::Account { needs: missing, refused: true, ..Default::default() }) {
                crate::private_io::failed(&self.engine, run, "what it needed", &error);
            }
            why
        };
        let free = || crate::reclaim::for_models(&store).map(|disk| disk.free());
        match free() {
            Ok(free) if free >= missing.saturating_sub(cut) => return Ok(()),
            Ok(_) => {}
            Err(error) => {
                warn(format!("Cozy couldn't check whether this render's models ({}) fit on the disk: {error}", size(missing)));
                return Ok(());
            }
        }
        // A run's need comes before every guess at what another may read (cl-905), a caller's too (cl-1104).
        crate::access::drop_guesses();
        crate::ahead::make_way();
        let beyond = crate::reclaim::measure(store.root()).map_or(0, |disk| crate::reclaim::beyond_reserve(&store, &disk));
        self.sweep(missing.saturating_add(beyond), false);
        let made = |made: tensorfs::store::Result<tensorfs::store::Collected>, short: u64, how: &str| match made {
            Ok(made) if !made.evicted.is_empty() => {
                // On a rental models come and go all the time.
                if store.models_leave() > 0 {
                    let caller = self.engine.run_name(run);
                    made.evicted.iter().filter(|gone| gone.name.contains('/')).for_each(|gone| crate::activity::removed(gone, caller.sent_as()));
                }
                let each: Vec<String> = made.evicted.iter()
                    .map(|e| format!("{} ({}, unused for {})", e.name, ::api::room::bytes(e.bytes), crate::reclaim::unused(e.idle)))
                    .collect();
                let lacked = match store.budget().filter(|_| store.models_leave() > ::api::room::KEPT_FREE) {
                    Some(budget) => format!("This render's models needed {} more than the {} that models may use here", ::api::room::bytes(short), ::api::room::bytes(budget)),
                    None => format!("The disk was {} short for this render's models", ::api::room::bytes(short)),
                };
                warn(format!("{lacked}, so Cozy removed {}{how}.", each.join(", ")));
            }
            Ok(_) => {}
            Err(error) => warn(format!("Cozy couldn't make room on the disk for this render's models ({}): {error}", size(missing))),
        };
        if store.models_leave() > 0 {
            let short = missing.saturating_sub(free().unwrap_or(missing));
            self.free_executor_holds(&store, missing);
            made(store.make_room_for_model(missing), short, "");
            return match free().unwrap_or(0) {
                free if free >= missing => Ok(()),
                _ => {
                    // What went for it is free now, and counts no longer as what could go: its next quote mustn't count it twice.
                    let (idle, loaded) = self.letting();
                    let letting = crate::reclaim::Letting { ended: &idle, loaded: &loaded, released: &crate::reclaim::every_idle(&loaded) };
                    crate::reclaim::measure_reclaimable(&store, &letting, 1);
                    Err(refused(format!("machine_disk_full: {}", crate::reclaim::no_room(&store, missing))))
                }
            };
        }
        let room = match store.room() {
            Ok(room) => room,
            Err(error) => {
                warn(format!("Cozy couldn't check whether this render's models ({}) fit on the disk: {error}", size(missing)));
                return Ok(());
            }
        };
        let (idle, loaded) = self.letting();
        let released = crate::reclaim::every_idle(&loaded);
        let letting = crate::reclaim::Letting { ended: &idle, loaded: &loaded, released: &released };
        let evictable = crate::reclaim::room_freed(&store, &room, &letting);
        // A disk below its reserve lacks that too, as the store judges each admit.
        let (now, below) = crate::reclaim::measure(store.root()).map_or((0, 0), |disk| (disk.free(), disk.reserve().saturating_sub(disk.available)));
        let short = missing + below - now.min(missing);
        if evictable < short {
            let past = match below {
                0 => format!("{} free", size(now)),
                below => format!("the disk is {} short of the space Cozy keeps free", size(below)),
            };
            // What keeps the rest, largest first: the models in use and who holds them.
            let me = std::process::id();
            let who = |pid: u32| match pid {
                0 => "a local model or a model file saved on this machine".to_owned(),
                pid if pid == me => "this machine's queued or running renders".to_owned(),
                pid => format!("process {pid}"),
            };
            let mut held: Vec<(u64, String)> = (room.lanes.iter().filter(|lane| !crate::reclaim::frees(lane, &letting)))
                .map(|lane| (room.lane_exclusive_bytes(lane), lane))
                .filter(|(bytes, _)| *bytes > 0)
                .map(|(bytes, lane)| {
                    let owners: BTreeSet<String> = lane.holders.iter().map(|&pid| who(pid)).collect();
                    (bytes, format!("{} ({}, held by {})", lane.name, size(bytes), owners.into_iter().collect::<Vec<_>>().join(", ")))
                })
                .collect();
            held.sort_by(|a, b| b.0.cmp(&a.0));
            let held: Vec<String> = held.into_iter().take(3).map(|(_, said)| said).collect();
            let in_use = if held.is_empty() { String::new() } else { format!(" Still in use: {}.", held.join("; ")) };
            return Err(refused(format!(
                "machine_disk_full: This machine's disk doesn't have room for this render's models. They need {} more, and Cozy can free only {} \
                 ({past}, plus {} in models nothing queued or running needs).{in_use}{}",
                size(missing), size((now + evictable).saturating_sub(below)), size(evictable), crate::reclaim::advice(&store, missing)
            )));
        }
        // The machine's figure beside Status's, which the quote judged it by: one rule (`reclaim::frees`), so they agree.
        tracing::info!(run = run, "disk: room check: {} short for its models, {} can be freed here (Status's figure: {})", size(short),
            size(evictable), crate::reclaim::usage().map_or_else(|| "none yet".to_owned(), |usage| size(usage.reclaimable)));
        let ended = self.free_executor_holds(&store, missing);
        let writer = self.store_writer.lock().unwrap().clone();
        let idle = if ended.is_empty() { "" } else { ", after the processes that had them open let them go" };
        made(crate::reclaim::make_room_via_writer(&store, writer.as_ref(), missing), short, idle);
        Ok(())
    }

    /// Executors let go of models, while those only they hold open would give the disk what it lacks for `incoming` more bytes
    /// and its reserve, as the store judges an admit (0: one of unknown length, or none): each executor that runs nothing
    /// (`Pool::idle_models`) lets go of what it has loaded (tfs-303), its process kept; then idle executors end, least recently used first, for what that doesn't free; never
    /// a model a queued or running job also holds. Waits, as long as `RELEASE_WAIT`, for what they let go to leave the store's
    /// holds. The models they held, by name.
    fn free_executor_holds(&self, store: &crate::storage::Store, incoming: u64) -> Vec<String> {
        let Some(pool) = self.pool() else { return vec![] };
        let idle = pool.idle_executors();
        let loaded = pool.idle_models();
        let leaves = store.models_leave();
        // Below its reserve the disk lacks room for any write (kamitsure, 11-16: its idle LTX stayed while outputs went).
        let need = crate::reclaim::measure(store.root()).map_or(0, |disk| (disk.reserve().max(leaves) + incoming.max(1)).saturating_sub(disk.available));
        if (idle.is_empty() && loaded.is_empty()) || need == 0 {
            return vec![];
        }
        let room = match store.room() {
            Ok(room) => room,
            Err(error) => {
                tracing::warn!("judging the room executors hold: {error}");
                return vec![];
            }
        };
        type Released = BTreeSet<(u32, String)>;
        let freed = |ended: &BTreeSet<u32>, released: &Released| crate::reclaim::room_freed(store, &room, &crate::reclaim::Letting { ended, loaded: &loaded, released });
        // Where models share the disk (`Store::share_disk`) few of them go for another, and none is let go for nothing.
        let every: BTreeSet<u32> = idle.iter().flat_map(|(pids, _)| pids.iter().copied()).collect();
        if leaves > 0 && freed(&every, &crate::reclaim::every_idle(&loaded)) < need {
            return vec![];
        }
        let (mut ended, mut released, mut names) = (BTreeSet::new(), Released::new(), vec![]);
        let mut can = freed(&ended, &released);
        // First executors that run nothing let go of what they have loaded, what was used longest ago first: their processes stay warm and
        // keep what the disk doesn't need (Paul: keep weights resident while there's room).
        let oldest = oldest_first(&loaded);
        for pair in &oldest {
            if can >= need {
                break;
            }
            let mut with = released.clone();
            with.insert(pair.clone());
            let more = freed(&ended, &with);
            if more > can {
                (released, can) = (with, more);
            }
        }
        // A model two of them read goes only with both; then each that frees nothing more stays, the one used last first.
        if can < need {
            let mut with = crate::reclaim::every_idle(&loaded);
            let more = freed(&ended, &with);
            if more > can {
                for pair in oldest.iter().rev() {
                    with.remove(pair);
                    if freed(&ended, &with) < more.min(need) {
                        with.insert(pair.clone());
                    }
                }
                can = freed(&ended, &with);
                released = with;
            }
        }

        // Then an idle executor ends, for what letting go doesn't free: one whose Runtime takes no `release`, or what it holds
        // for no construction.
        for (pids, _) in idle {
            if can >= need {
                break;
            }
            let mut with = ended.clone();
            with.extend(pids.iter().copied());
            let more = freed(&with, &released);
            // The leader's end ends its whole group.
            if more > can {
                if pool.end_idle_executor(pids[0]) {
                    names.extend(room.lanes.iter().filter(|lane| pids.iter().any(|pid| lane.holders.contains(pid))).map(|lane| lane.name.clone()));
                    (ended, can) = (with, more);
                } else {
                    // Taken for a call as it was listed idle (e2e 44063971753): what it lets go of above stays its answer.
                    tracing::info!("executor {} was taken for a call before it could end: it lets go of what that call doesn't read", pids[0]);
                }
            }
        }
        released.retain(|(pid, _)| !ended.contains(pid));
        let mut waits: Vec<(u32, BTreeSet<String>)> = vec![];
        for (pid, models) in &loaded {
            let which: Vec<String> = released.iter().filter(|(of, _)| of == pid).map(|(_, c)| c.clone()).collect();
            if which.is_empty() || !pool.release_constructions(*pid, &which, "the disk is short") {
                continue;
            }
            let headers: BTreeSet<String> = which.iter().flat_map(|c| models.idle[c].iter().cloned()).collect();
            names.extend(room.lanes.iter().filter(|lane| lane.holders.contains(pid) && headers.iter().any(|h| lane.keeps(h))).map(|lane| lane.name.clone()));
            waits.push((*pid, headers));
        }
        if !names.is_empty() {
            tracing::warn!("the disk is short of {}: executors let go of {} models", crate::reclaim::size(need), names.len());
        } else {
            let loaded: Vec<String> = loaded.iter().map(|(pid, models)| format!("{pid}: {} idle", models.idle.len())).collect();
            tracing::info!("the disk is short of {}: no executor let go of a model ({} free without one; executors {})",
                crate::reclaim::size(need), crate::reclaim::size(can), loaded.join(", "));
        }
        // What an executor let go leaves the store's holds once it closes them. Polled: the Runtime's `release` gets no reply (cl-1308).
        let deadline = std::time::Instant::now() + RELEASE_WAIT;
        while !waits.is_empty() && std::time::Instant::now() < deadline {
            let Ok(room) = store.room() else { break };
            waits.retain(|(pid, headers)| room.lanes.iter().any(|lane| lane.holders.contains(pid) && headers.iter().any(|h| lane.keeps(h))));
            if !waits.is_empty() {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
        for (pid, _) in &waits {
            tracing::warn!("process {pid} still held the models it was told to let go {} s later: they stay", RELEASE_WAIT.as_secs());
        }
        names
    }

    /// Executors let go of model `name`, which no call of theirs reads, for it to be removed: as long as one has its files open they keep
    /// their room on the disk (cl-1762). Returns once they have.
    pub(crate) fn let_go_of(&self, name: &str) {
        let (Some(pool), Some(store)) = (self.pool(), self.store()) else { return };
        let Ok(Some(model)) = store.get_ref(name) else { return };
        let headers: BTreeSet<String> = model.roots().into_iter()
            .filter_map(|tree| store.tree(tree).ok()?.header().ok().map(|(_, header)| header.sha256.clone()))
            .collect();
        for (pid, models) in pool.executor_models() {
            let which: Vec<String> = models.idle.iter().filter(|(_, held)| held.iter().any(|header| headers.contains(header))).map(|(c, _)| c.clone()).collect();
            if !which.is_empty() && !pool.release_constructions(pid, &which, "its model is removed") {
                tracing::warn!("process {pid} still holds a model that is removed: its room on the disk is free once it lets go of it");
            }
        }
    }

    fn store(&self) -> Option<Arc<crate::storage::Store>> {
        self.publisher.lock().unwrap().as_ref().map(|publisher| publisher.store().clone())
    }
    pub(crate) fn models_budget(&self, most: Option<u64>) {
        if let Some(store) = self.store() {
            store.set_budget(most);
            crate::reclaim::ask();
        }
    }
    /// A sweep as though `incoming` more bytes were taken; `all` caches, or the garbage alone.
    fn sweep(&self, incoming: u64, all: bool) -> crate::reclaim::Swept {
        if let (true, Some(calls)) = (all, self.calls()) {
            if let Err(error) = calls.sweep_objects() {
                tracing::warn!("reclaim object roots: {error}");
            }
        }
        let sweep = || -> io::Result<crate::reclaim::Swept> {
            let pool = self.pool().filter(|_| all);
            let bound = self.engine.bound_generations()?;
            let kernels = self.gpu().filter(|_| all).map(|gpu| gpu.kernel_caches());
            let disk_root = if self.engine.root.exists() {
                self.engine.root.as_path()
            } else {
                self.engine.root.parent().unwrap_or_else(|| self.engine.run_data_root())
            };
            let disk = || crate::reclaim::measure(disk_root).map(|d| crate::reclaim::Disk { available: d.available.saturating_sub(incoming), ..d });
            let mut swept = crate::reclaim::sweep(&crate::reclaim::Caches {
                engine: &self.engine,
                catalog: &self.catalog,
                bound: &bound,
                kernels: kernels.as_ref(),
                memo: pool.as_ref().and_then(|pool| pool.memo()),
                disk: &disk,
            })?;
            if let Some(calls) = self.calls().filter(|_| all) {
                if disk()?.short().is_some() {
                    // An idle executor's models go before any held output (kamitsure kept its idle LTX's 71.5 GB and let outputs go).
                    if let Some(store) = self.store() {
                        self.free_executor_holds(&store, 0);
                    }
                    let (count, bytes) = calls.make_room()?;
                    swept.add(crate::reclaim::Kind::Object, count, bytes);
                }
            }
            Ok(swept)
        };
        let began = std::time::Instant::now();
        match sweep() {
            Ok(swept) => {
                if !swept.is_empty() {
                    tracing::info!("reclaimed {swept}");
                    crate::activity::cleared(swept.bytes(), began.elapsed());
                    crate::reclaim::environments_changed();
                }
                swept
            }
            Err(error) => {
                tracing::warn!("reclaim: {error}");
                crate::reclaim::Swept::default()
            }
        }
    }
    /// One machine-wide pass over the ready runs across all unlocked scopes. Ready GPU runs are
    /// submitted directly to `Engine::NodeScheduler` (`Pool::submit_gpu_run`), which owns all
    /// GPU admission, fairness, warm-model coalescing, gang draining, and NCCL orchestration.
    /// Deviceless CPU runs dispatch directly onto the CPU pool bounded by `self.parallelism`.
    fn dispatch_ready(&self, scopes: &[Option<String>]) -> io::Result<()> {
        let stopped = self.stopped.lock().unwrap();
        if *stopped {
            return Ok(());
        }
        let Some(pool) = self.pool() else {
            return Ok(());
        };
        // The first error of this pass, which goes on past it: a run that can't be written holds up no other.
        let mut failed: Option<io::Error> = None;
        // Forward cancellations once, and forget each submitted run that ended, or that left the scheduler's queue unclaimed:
        // its claim wasn't written, so it goes again once the journal takes writes.
        {
            let tracked: Vec<(RunKey, crate::gpu_service::Submitted, bool)> = self
                .submitted_gpu_jobs
                .lock()
                .unwrap()
                .iter()
                .map(|(key, entry)| (key.clone(), entry.sent.clone(), entry.cancel_forwarded))
                .collect();
            let mut to_remove = Vec::new();
            let mut canceled = Vec::new();
            for (key, sent, cancel_forwarded) in tracked {
                // Before its record is read: a claim is written before the run leaves the queue.
                let left = sent.left();
                // An ended one's record may be only in its project's folder, which isn't asked here.
                let ended = self.engine.state_in_scope(&key).is_ok_and(|state| state.terminal());
                match if ended { Err(io::ErrorKind::NotFound.into()) } else { self.engine.get_in_scope(&key) } {
                    Ok(rec) => {
                        // Forward each cancel once: every word to the scheduler wakes dispatch, and an end that is held leaves nothing to cancel (cl-1599).
                        if !cancel_forwarded && rec.cancel_actor.is_some() && rec.pending_completion.is_none() {
                            pool.scheduler().cancel_job(sent.job, "canceled");
                            canceled.push(key.clone());
                        }
                        if rec.state.terminal() {
                            to_remove.push(key);
                        } else if left && rec.state == crate::journal::State::Queued && !self.engine.is_away(rec.invocation.local_private.as_ref()) {
                            match crate::sealed_vault::within_scope_opt(key.scope.as_deref(), || self.engine.writable(&key.id)) {
                                Ok(()) => to_remove.push(key),
                                Err(error) => crate::journal::missed(&mut failed, &key.id, &error),
                            }
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {
                        // Erased with its project, or ended (including canceled while queued): cancel once if not already forwarded.
                        if !cancel_forwarded {
                            pool.scheduler().cancel_job(sent.job, "canceled");
                        }
                        to_remove.push(key);
                    }
                    Err(_) => {}
                }
            }
            if !canceled.is_empty() || !to_remove.is_empty() {
                let mut map = self.submitted_gpu_jobs.lock().unwrap();
                for key in canceled {
                    if let Some(entry) = map.get_mut(&key) {
                        entry.cancel_forwarded = true;
                    }
                }
                for key in to_remove {
                    map.remove(&key);
                }
            }
        }

        let all_active = || -> io::Result<Vec<(Option<String>, Execution)>> {
            let mut out = Vec::new();
            for scope in scopes {
                match crate::sealed_vault::within_scope_opt(scope.as_deref(), || self.engine.active(usize::MAX)) {
                    Ok(records) => out.extend(records.into_iter().map(|r| (scope.clone(), r))),
                    Err(error) if crate::sealed_vault::downcast_locked(&error).is_some() => continue,
                    Err(error) => return Err(error),
                }
            }
            out.retain(|(scope, r)| !self.engine.ended_unwritten(&RunKey::new(scope.clone(), &r.id)));
            Ok(out)
        };
        let active = all_active()?;
        let output = |record: &Execution| record.state == crate::journal::State::Running && record.process.is_none();
        let gpu = |record: &Execution| record.invocation.degree > 0 && !output(record);
        let gpu_fenced = self.gpu_startup_fences() != 0
            || active.iter().any(|(scope, r)| {
                let key = RunKey::new(scope.clone(), &r.id);
                gpu(r) && !self.engine.owns_key(&key) && r.process.as_ref().is_none_or(|b| holds_gpus(b, u64::MAX))
            });
        let calls = self.calls();
        let waits = |scope: &Option<String>, r: &Execution| {
            let key = RunKey::new(scope.clone(), &r.id);
            calls.as_ref().is_some_and(|calls| calls.waiting(&self.engine, &key))
        };
        let cpu_holders = || -> io::Result<Vec<(Option<String>, Execution)>> {
            Ok(all_active()?
                .into_iter()
                .filter(|(scope, r)| !gpu(r) && !waits(scope, r))
                .collect())
        };
        let cpu_active = || cpu_holders().map(|holders| holders.len());
        let mut waiting: HashSet<RunKey> = HashSet::new();
        let mut source_ready: Vec<(Option<String>, Execution)> = vec![];
        // The calls that don't go this pass, each with its caller; and the runs, without a GPU, whose files the computer's RAM has no
        // room for now.
        let (mut calls_left, mut short): (Vec<(RunKey, String)>, Vec<(RunKey, Execution, u64)>) = Default::default();
        let in_memory = self.engine.memory_root().is_some();
        let short_jobs = if in_memory { pool.scheduler().short_of_ram().waiting } else { Default::default() };
        for scope in scopes {
            let ready_in_scope = match crate::sealed_vault::within_scope_opt(scope.as_deref(), || self.engine.ready()) {
                Ok(records) => records,
                Err(error) if crate::sealed_vault::downcast_locked(&error).is_some() => continue,
                Err(error) => return Err(error),
            };
            for record in ready_in_scope {
                let key = RunKey::new(scope.clone(), &record.id);
                let caller = record.invocation.parent.clone();
                let step = crate::sealed_vault::within_scope_opt(scope.as_deref(), || -> io::Result<bool> {
                    if self.engine.is_away(record.invocation.local_private.as_ref()) {
                        let why = "waiting for its project's folder, which isn't there or doesn't answer. Check the drive it's on";
                        self.waits_for(&key, &record, why, false, &mut waiting);
                        self.engine.waiting(&record.id, Some(why.into()))?;
                        return Ok(false);
                    }
                    let ready = match calls.as_ref().and_then(|calls| calls.source_ready(&key)) {
                        Some(ready) => ready,
                        // An engine before this one prepared it, and what fetched its models ended with that one (cl-1576).
                        None if self.engine.prepare_again(&record.id)? => {
                            // Read after that write: without them yet, the start takes it up once they're there (`serve::wire_runs`).
                            if let Some(calls) = self.calls() { calls.resume_beside(&self.engine, &record.id)?; }
                            return Ok(false);
                        }
                        None => crate::access::Ready::Yes,
                    };
                    match ready {
                        crate::access::Ready::Yes => return Ok(true),
                        crate::access::Ready::Waiting(on) => {
                            let reason = match on.is_empty() {
                                true => crate::access::WAITING_FOR_MODELS.to_owned(),
                                false => format!("{}: {on}", crate::access::WAITING_FOR_MODELS),
                            };
                            self.waits_for(&key, &record, &reason, false, &mut waiting);
                            self.engine.waiting(&record.id, Some(reason))?;
                        }
                        crate::access::Ready::Failed(error, short) => {
                            let (code, reason) = crate::access::code_of(&error);
                            let failure = crate::journal::Failure { needs_bytes: short, ..crate::journal::Failure::machine(code, reason) };
                            let failed = self.engine.refuse_as(&record.id, failure);
                            if let Some(calls) = &calls { calls.ended(&record.id); }
                            failed?;
                        }
                    }
                    Ok(false)
                });
                match step {
                    Ok(true) => source_ready.push((scope.clone(), record)),
                    Ok(false) if !caller.is_empty() => calls_left.push((key, caller)),
                    Ok(false) => (),
                    Err(error) if crate::sealed_vault::downcast_locked(&error).is_some() => break,
                    Err(error) => {
                        self.engine.folder_gone(&record.id, &error);
                        crate::journal::missed(&mut failed, &record.id, &error);
                    }
                }
            }
        }
        source_ready.sort_by(|(sa, a), (sb, b)| {
            (b.invocation.priority())
                .cmp(&a.invocation.priority())
                .then_with(|| a.accepted_at_ms.cmp(&b.accepted_at_ms))
                .then_with(|| {
                    a.id.parse::<u64>()
                        .unwrap_or(u64::MAX)
                        .cmp(&b.id.parse::<u64>().unwrap_or(u64::MAX))
                })
                .then_with(|| sa.cmp(sb))
        });

        let on_gpus = if source_ready.is_empty() { vec![] } else { self.on_gpus(&pool) };
        let (mut place, updating) = (0, self.engine.held());
        let mut next_gpu: Option<(RunKey, Execution, Plan)> = None;
        let mut next_gpu_seen = false;
        let mut left_waiting: Vec<(RunKey, Execution)> = vec![];
        for (scope, record) in source_ready {
            let key = RunKey::new(scope.clone(), &record.id);
            let invocation = &record.invocation;
            let root = invocation.parent.is_empty();
            let step = crate::sealed_vault::within_scope_opt(scope.as_deref(), || -> io::Result<()> {
                // The claim looks again: its person can leave until then.
                let left_alone = root && self.engine.left_alone();
                let held = updating || left_alone;
                let mut no_room = false;
                if invocation.degree == 0 {
                    // A run doesn't overtake one whose files wait for room.
                    no_room = root && short.iter().any(|(_, first, _)| first.invocation.parent.is_empty()) && self.files_size(&record)? > 0;
                    if !(held && root) && !no_room && cpu_active()? < self.parallelism {
                        match self.offer_cpu(&pool, &record, calls.clone())? {
                            Offered::Went => {
                                self.went(&key, &record);
                                return Ok(());
                            }
                            Offered::NoRoom(bytes) => {
                                no_room = true;
                                short.push((key.clone(), record.clone(), bytes));
                            }
                            Offered::Ended => (),
                        }
                    }
                    if !root {
                        calls_left.push((key.clone(), invocation.parent.clone()));
                    }
                } else {
                    if !root {
                        calls_left.push((key.clone(), invocation.parent.clone()));
                    }
                    let already_submitted = self.submitted_gpu_jobs.lock().unwrap().contains_key(&key);
                    if !already_submitted
                        && !(held && root)
                        && !gpu_fenced
                        && cpu_active()? <= self.parallelism
                    {
                        if let Some(sent) = self.submit_gpu(&pool, &record, calls.clone())? {
                            self.submitted_gpu_jobs.lock().unwrap().insert(key.clone(), TrackedGpuJob { sent, cancel_forwarded: false });
                            self.went(&key, &record);
                            // Still track as waiting in case NodeScheduler queued it behind active work.
                            left_waiting.push((key.clone(), record.clone()));
                            if !next_gpu_seen && root {
                                next_gpu_seen = true;
                                if let Ok(plan) = self.plan(&pool, &record) {
                                    next_gpu = Some((key.clone(), record.clone(), plan));
                                }
                            }
                            return Ok(());
                        }
                        return Ok(());
                    }
                    left_waiting.push((key.clone(), record.clone()));
                    if !next_gpu_seen {
                        next_gpu_seen = true;
                        if !held && !gpu_fenced && root {
                            if let Ok(plan) = self.plan(&pool, &record) {
                                next_gpu = Some((key.clone(), record.clone(), plan));
                            }
                        }
                    }
                }
                if root {
                    place += 1;
                    let holders = cpu_holders()?;
                    let cpu_full = match invocation.degree {
                        0 => holders.len() >= self.parallelism,
                        _ => holders.len() > self.parallelism,
                    };
                    let mut others: Vec<(&Option<String>, &Execution)> = vec![];
                    // As the log says it: the runs holding the CPU by their numbers here.
                    let mut numbered = None;
                    let why = if updating {
                        "waiting for this machine to finish updating".to_owned()
                    } else if left_alone {
                        "waiting for its project to be opened".to_owned()
                    } else if invocation.degree > 0 && gpu_fenced {
                        "waiting for an earlier process to let go of the GPUs".to_owned()
                    } else if cpu_full {
                        let runs: Vec<&str> = holders.iter().map(|(_, holder)| holder.id.as_str()).collect();
                        numbered = Some(format!("waiting for this machine's CPU, held by {}", runs.join(", ")));
                        others.extend(holders.iter().map(|(scope, holder)| (scope, holder)));
                        self.cpu_wait(&scope, &record, &others)
                    } else if invocation.degree > 0 {
                        let sent = self.submitted_gpu_jobs.lock().unwrap().get(&key).map(|entry| entry.sent.job);
                        match sent {
                            Some(job) if self.engine.files_in_memory() && short_jobs.contains_key(&job) => WAITS_FOR_ROOM.to_owned(),
                            _ if pool.scheduler().waits_for_lease().is_some() => pool.scheduler().waits_for_lease().unwrap_or_default().to_owned(),
                            Some(job) if pool.scheduler().waits_for_ram(job) => "waiting for free RAM".to_owned(),
                            _ => sent.and_then(|job| pool.short_of_memory(job)).unwrap_or_else(|| {
                                others.extend(on_gpus.iter().map(|(scope, holder, _)| (scope, holder)));
                                let held: Vec<_> = on_gpus.iter().map(|(scope, holder, job)| (scope, holder, pool.pauses(sent, *job))).collect();
                                self.gpu_wait(&scope, &record, &held)
                            }),
                        }
                    } else if no_room {
                        WAITS_FOR_ROOM.to_owned()
                    } else {
                        "waiting for its turn".to_owned()
                    };
                    let private = others.iter().any(|(hscope, holder)| *hscope != &scope || holder.invocation.local_private.is_some());
                    self.waits_for(&key, &record, numbered.as_deref().unwrap_or(&why), private, &mut waiting);
                    if let Err(error) = self.engine.in_line(&record.id, place, why) {
                        crate::private_io::failed(&self.engine, &record.id, "its place was not shown", &error);
                    }
                }
                Ok(())
            });
            if let Err(error) = step {
                if crate::sealed_vault::downcast_locked(&error).is_none() {
                    self.engine.folder_gone(&key.id, &error);
                    crate::journal::missed(&mut failed, &key.id, &error);
                }
            }
        }
        if !left_waiting.is_empty() && pool.loading_ahead() {
            let constructions: Vec<String> = left_waiting
                .iter()
                .map(|(key, record)| {
                    crate::sealed_vault::within_scope_opt(key.scope.as_deref(), || {
                        self.plan(&pool, record)
                    })
                    .map_or_else(|_| key.to_string(), |plan| plan.construction)
                })
                .collect();
            pool.yield_to(&constructions);
        }
        self.waits.lock().unwrap().retain(|key, _| waiting.contains(key));
        if in_memory && !gpu_fenced {
            self.make_room(&pool, short, &calls_left, &all_active()?, &waits)?;
        }
        pool.lookahead(
            &self.engine,
            next_gpu.as_ref().map(|(key, record, plan)| (key, record, plan)),
        );
        failed.map_or(Ok(()), Err)
    }
    /// Has idle GPUs let go of the models they hold in the computer's RAM, one a pass, where that makes room for a waiting job, or for
    /// the files of a run without a GPU (`short`). Else they wait for a run to end. Where none will, as each (`active`) waits for room
    /// itself, or only for a call of its own and none of the `calls` left goes otherwise, the last one ends that gives some back: a
    /// call whose caller holds RAM, or a run that does.
    fn make_room(
        &self, pool: &Arc<Pool>, short: Vec<(RunKey, Execution, u64)>, calls: &[(RunKey, String)], active: &[(Option<String>, Execution)],
        waits: &dyn Fn(&Option<String>, &Execution) -> bool,
    ) -> io::Result<()> {
        let files = short.iter().map(|(_, _, bytes)| *bytes).collect();
        let now = pool.scheduler().short_of_ram();
        let mut short: Vec<(RunKey, Execution, Result<crate::scheduler::JobId, u64>)> = short.into_iter().map(|(key, record, bytes)| (key, record, Err(bytes))).collect();
        short.extend(now.waiting.into_iter().filter_map(|(job, key)| {
            let record = self.engine.get_in_scope(key.as_ref()?).ok()?;
            Some((key?, record, Ok(job)))
        }));
        if short.is_empty() {
            return Ok(());
        }
        if pool.scheduler().make_room(files) {
            self.engine.notify_activity();
            return Ok(());
        }
        // What holds RAM may be a run that ended a moment ago, or no run's.
        let held: Vec<_> = pool.files_held().into_iter().map(Some).chain(now.running).collect();
        let is_short = |key: &RunKey| short.iter().any(|(short, ..)| short == key);
        // One whose calls have all ended goes on in a moment.
        let has_call = |caller: &RunKey| calls.iter().any(|(call, of)| call.scope == caller.scope && *of == caller.id)
            || active.iter().any(|(at, call)| *at == caller.scope && call.invocation.parent == caller.id);
        let keys: Vec<RunKey> = active.iter().map(|(scope, record)| RunKey::new(scope.clone(), &record.id)).collect();
        let stuck = active.iter().zip(&keys).all(|((scope, record), key)| is_short(key) || waits(scope, record) && has_call(key))
            && held.iter().all(|key| key.as_ref().is_some_and(|key| keys.contains(key)))
            && calls.iter().all(|(call, _)| is_short(call));
        let gives = |key: &RunKey, record: &Execution| {
            let caller = RunKey::new(key.scope.clone(), &record.invocation.parent);
            held.iter().flatten().any(|held| held == key || *held == caller)
        };
        let ends = short.iter().filter(|(key, record, _)| stuck && (active.is_empty() || gives(key, record)));
        let Some((key, record, waiting)) = ends.max_by_key(|(_, record, _)| record.accepted_at_ms) else { return Ok(()) };
        // What ended since this pass looked at it has made room for it.
        let bytes = match *waiting {
            Err(bytes) => bytes,
            Ok(job) => {
                if pool.scheduler().short_of_ram().waiting.contains_key(&job) {
                    pool.scheduler().plan_failed(job, api::output_capacity::NO_ROOM);
                }
                return Ok(());
            }
        };
        crate::sealed_vault::within_scope_opt(key.scope.as_deref(), || {
            if pool.hold_files(&self.engine, key.clone(), bytes).is_some() {
                return Ok(()); // given back at once, which wakes the next pass
            }
            let failed = self.engine.fail_unstarted(&record.id, "machine_memory_small", api::output_capacity::NO_ROOM);
            if let Some(calls) = self.calls() { calls.ended(&record.id); }
            failed.map(drop)
        })
    }
    /// About what `record`'s files take in memory (`Engine::files_size`).
    fn files_size(&self, record: &Execution) -> io::Result<u64> {
        if !self.engine.files_in_memory() {
            return Ok(0);
        }
        let (held, run) = (self.held(record)?, &record.invocation);
        let function = api::interface::entrypoint(&held.record.interface, &run.entrypoint);
        function.map_or(Ok(0), |function| self.engine.files_size(&record.id, function, &run.input, &run.inputs))
    }
    /// The runs holding this machine's GPUs, each as what was asked (a call's root), with its job there.
    fn on_gpus(&self, pool: &Pool) -> Vec<(Option<String>, Execution, Option<crate::scheduler::JobId>)> {
        let asked = |key: &RunKey| {
            crate::sealed_vault::within_scope_opt(key.scope.as_deref(), || {
                let run = self.engine.get(&key.id)?;
                if run.invocation.root.is_empty() { Ok(run) } else { self.engine.get(&run.invocation.root) }
            })
        };
        pool.gpu_holders().into_iter().filter_map(|(key, job)| Some((key.scope.clone(), asked(&key).ok()?, job))).collect()
    }
    /// What GPU run `record` waits for: those holding the GPUs that pause for it, else those that end first.
    pub(crate) fn gpu_wait(&self, scope: &Option<String>, record: &Execution, held: &[(&Option<String>, &Execution, bool)]) -> String {
        let said = |pausing: bool| {
            let those: Vec<_> = held.iter().filter(|(.., pauses)| *pauses == pausing).map(|(scope, holder, _)| (*scope, *holder)).collect();
            self.others_said(scope, record, &those)
        };
        match said(true) {
            Some(pausing) => format!("waiting for {pausing} to pause"),
            None => said(false).map_or_else(|| "waiting for a free GPU".to_owned(), |busy| format!("waiting for {busy} to finish")),
        }
    }
    /// What deviceless run `record` waits for while this machine's CPU slots are full: the runs holding them.
    fn cpu_wait(&self, scope: &Option<String>, record: &Execution, holders: &[(&Option<String>, &Execution)]) -> String {
        match self.others_said(scope, record, holders) {
            None => "waiting for this machine's CPU to free up".to_owned(),
            Some(holders) => format!("waiting for {holders} to finish with this machine's CPU"),
        }
    }
    /// `holders` as the readers of `record` hear them (`others`, cl-1223): by their callers' ids, which each caller names as people know
    /// them (`waiting for LAB2-12 to finish`), and another project's only as that.
    fn others_said(&self, record_scope: &Option<String>, record: &Execution, holders: &[(&Option<String>, &Execution)]) -> Option<String> {
        let ids: Vec<(String, &Option<String>, &Execution)> = holders
            .iter()
            .map(|&(scope, holder)| {
                let caller = if scope == record_scope {
                    crate::sealed_vault::within_scope_opt(scope.as_deref(), || self.engine.run_name(&holder.id).sent_as().to_owned())
                } else {
                    format!("{}:{}", scope.as_deref().unwrap_or(""), holder.id)
                };
                (caller, scope, holder)
            })
            .collect();
        let reads = |id: &str| {
            ids.iter()
                .find(|(held, _, _)| held == id)
                .map_or(Read::No, |(_, scope, holder)| {
                    if *scope != record_scope {
                        Read::No
                    } else {
                        crate::others::read_between(record, holder)
                    }
                })
        };
        Others::of(ids.iter().map(|(id, _, _)| id), reads).said("or")
    }
    /// Run `record` left waiting `why` this pass: this machine's log says so when what it waits for changes. A project's run (each of
    /// a rental's is), or a wait that names one (`private`), it doesn't say: no log of the machine's names a project's run (cl-1130).
    fn waits_for(&self, key: &RunKey, record: &Execution, why: &str, private: bool, waiting: &mut HashSet<RunKey>) {
        waiting.insert(key.clone());
        let project = key.scope.is_some() || record.invocation.local_private.is_some();
        let why = match private || project { true => "", false => why };
        let mut waits = self.waits.lock().unwrap();
        let (_, said) = waits.entry(key.clone()).or_insert_with(|| (std::time::Instant::now(), String::new()));
        if said.as_str() != why {
            // Said again only when what it waits on changes, not its bytes so far (cl-1185: 134 lines a second while a download moved).
            let moved = gist(api::machine::waits_on(said)) != gist(api::machine::waits_on(why));
            why.clone_into(said);
            drop(waits);
            if moved && !why.is_empty() { tracing::info!(run = %record.id, "queue: {why}"); }
        }
    }
    /// Run `record` went: if it waited, this machine's log says how long, and for what last.
    fn went(&self, key: &RunKey, record: &Execution) {
        let Some((since, why)) = self.waits.lock().unwrap().remove(key).filter(|(_, why)| !why.is_empty()) else { return };
        tracing::info!(run = %record.id, "queue: goes after {:.1} s {why}", since.elapsed().as_secs_f64());
    }
    /// The package `record` runs, as it was found when the run was prepared: dispatch asks no project's folder.
    fn held(&self, record: &Execution) -> io::Result<HeldGeneration> {
        let held = self.retained.lock().unwrap().get(&self.engine.run_key(&record.id)).cloned();
        if let Some(held) = held {
            return Ok(held);
        }
        let found = self.catalog.resolve(&record.invocation.generation);
        if found.is_ok() || !self.begins_empty() {
            return found;
        }
        // Its project opened just now, and what it had installed isn't all back yet.
        self.put_back(&record.invocation.generation)?;
        self.catalog.resolve(&record.invocation.generation)
    }
    /// The plan `record` runs: its journaled preparation's, else a weightless call's.
    fn plan(&self, pool: &Pool, record: &Execution) -> io::Result<Plan> {
        crate::private_io::within(Engine::project_of(record)?, || self.plan_scoped(pool, record))
    }
    fn plan_scoped(&self, pool: &Pool, record: &Execution) -> io::Result<Plan> {
        let invocation = &record.invocation;
        match record.submission.as_ref().map(|s| s.preparation_id.as_str()) {
            None | Some("") => Ok(Plan::weightless(&invocation.generation, &invocation.module, &invocation.entrypoint, invocation.degree)),
            Some(id) => {
                let actor = record.submission.as_ref().map(|s| s.actor.as_str()).unwrap_or_default();
                let preparation = self.engine.preparation(actor, id)?.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "accepted preparation is absent")
                })?;
                pool.plan(&preparation)
            }
        }
    }
    /// Resolve generation & plan for a deviceless CPU run and dispatch it.
    fn offer_cpu(
        &self,
        pool: &Arc<Pool>,
        record: &Execution,
        calls: Option<Arc<crate::calls::Calls>>,
    ) -> io::Result<Offered> {
        let held = match self.held(record) {
            Ok(held) => held,
            Err(error) => {
                self.engine.refuse(
                    &record.id,
                    "environment_unavailable",
                    format!("The package's install on this machine is gone ({error}). Run it again to reinstall it."),
                )?;
                return Ok(Offered::Ended);
            }
        };
        if !held.record.owns(&record.invocation.module, &record.invocation.package) {
            self.engine.refuse(
                &record.id,
                "environment_unavailable",
                "The package installed on this machine isn't the one this run was prepared with. Run it again.",
            )?;
            return Ok(Offered::Ended);
        }
        let plan = match self.plan(pool, record) {
            Ok(plan) => plan,
            Err(error) => {
                let reason = format!("run preparation plan failed: {error}");
                self.engine.refuse(&record.id, "plan_failed", reason)?;
                return Ok(Offered::Ended);
            }
        };
        let held = held.application(&record.invocation.module)?;
        let bytes = self.files_size(record)?;
        if bytes > 0 {
            self.engine.writable(&record.id)?; // else it's given back at once, which wakes the next pass
        }
        let Some(files) = pool.hold_files(&self.engine, self.engine.run_key(&record.id), bytes) else { return Ok(Offered::NoRoom(bytes)) };
        let went = pool.dispatch_cpu(&self.engine, record, held, plan, calls, files)?;
        Ok(if went { Offered::Went } else { Offered::Ended })
    }

    /// Resolve generation & plan for a GPU run and submit it to `Engine::NodeScheduler`.
    /// Bad preparations are isolated via `Event::PlanFailed` + `Engine::fail_unstarted` without
    /// stalling any healthy peer runs (`cl-1443`).
    fn submit_gpu(
        &self,
        pool: &Arc<Pool>,
        record: &Execution,
        calls: Option<Arc<crate::calls::Calls>>,
    ) -> io::Result<Option<crate::gpu_service::Submitted>> {
        let held = match self.held(record) {
            Ok(held) => held,
            Err(error) => {
                self.engine.refuse(
                    &record.id,
                    "environment_unavailable",
                    format!("The package's install on this machine is gone ({error}). Run it again to reinstall it."),
                )?;
                return Ok(None);
            }
        };
        if !held.record.owns(&record.invocation.module, &record.invocation.package) {
            self.engine.refuse(
                &record.id,
                "environment_unavailable",
                "The package installed on this machine isn't the one this run was prepared with. Run it again.",
            )?;
            return Ok(None);
        }
        let plan = match self.plan(pool, record) {
            Ok(plan) => plan,
            Err(error) => {
                let reason = format!("run preparation plan failed: {error}");
                let job_id = pool.host_budget().alloc_job_id();
                pool.scheduler().plan_failed(job_id, reason.clone());
                self.engine.refuse(&record.id, "plan_failed", reason)?;
                return Ok(None);
            }
        };
        let held_app = held.application(&record.invocation.module)?;
        let mut spec = pool.build_job_spec(&self.engine, record, &held_app, &plan);
        spec.files_bytes = self.files_size(record)?;
        pool.submit_gpu_run(&self.engine, record, held_app, plan, spec, calls)
    }
}

/// What came of offering a run without a GPU to the CPU (`Service::offer_cpu`).
enum Offered {
    Went,
    /// It ended instead, or it had gone.
    Ended,
    /// Its files, of so many bytes, don't fit in the computer's RAM now.
    NoRoom(u64),
}

const WAITS_FOR_ROOM: &str = "waiting for memory for its files";

/// The most `free_executor_holds` waits for what busy executors let go to leave the store's holds.
const RELEASE_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// What the executors `loaded` hold for no call, what was used longest ago first.
fn oldest_first(loaded: &BTreeMap<u32, crate::gpu_service::LoadedModels>) -> Vec<(u32, String)> {
    let each = |(pid, models): (&u32, &crate::gpu_service::LoadedModels)| models.idle.keys().map(|c| (models.used.get(c).copied().unwrap_or(0), (*pid, c.clone()))).collect::<Vec<_>>();
    let mut all: Vec<_> = loaded.iter().flat_map(each).collect();
    all.sort();
    all.into_iter().map(|(_, pair)| pair).collect()
}

/// Does `act` for each of `all`, also after one fails; the last error.
fn each<T>(all: impl IntoIterator<Item = T>, act: impl Fn(T) -> io::Result<()>) -> io::Result<()> {
    all.into_iter().filter_map(|one| act(one).err()).last().map_or(Ok(()), Err)
}

/// What a waiting reason says without its counts (`52GB to download`, `215MB of 18GB`, `305 of 484 pieces`): its words.
fn gist(why: &str) -> String {
    why.chars().filter(|c| !c.is_ascii_digit() && *c != '.').collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What could go for a download is measured anew before a render is refused. Else its next quote counts what went for it twice, and it's
    /// sent and refused again (cl-1762).
    #[test]
    fn a_render_is_refused_by_what_the_disk_has_now() {
        const OLD: u64 = 99_000_000_001;
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        store.share_disk(1 << 60, std::time::Duration::MAX, |_| true);
        let service = Service::open(&dir.path().join("engine"), &dir.path().join("generations"), 1, store.clone()).unwrap();
        *service.publisher.lock().unwrap() = Some(crate::published::Publisher::new(crate::origin::Machine::new(store, None).unwrap()));
        crate::reclaim::measured(crate::reclaim::Usage { reclaimable: OLD, ..Default::default() });
        let invocation = crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), downloads: api::machine::Allowed::any(), ..Default::default() };
        let run = crate::journal::Accepting { id: "run", digest: "run", invocation, objects: &[], spec: b"{}" };
        let run = service.engine.accept_runs("u", vec![run], false).unwrap().remove(0).unwrap().0.id;
        let why = service.room_for(&run, crate::reclaim::Coming { objects: [("model".to_owned(), 2_000_000_000)].into(), cut: 0 }).unwrap_err();
        assert!(why.starts_with("machine_disk_full: This needs 2 GB of models, and this computer has no more room."), "{why}");
        assert_ne!(crate::reclaim::usage().unwrap().reclaimable, OLD);
    }

    /// Threads that work for a project just now are waited for, one of a project opened meanwhile too (cr-721).
    #[test]
    fn an_unused_service_stops_once_its_threads_are_done() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let service = Service::open(&dir.path().join("engine"), &dir.path().join("generations"), 1, store).unwrap();
        service.engine.opened("unused-a");
        let (engine, (begun, begins)) = (service.engine.clone(), std::sync::mpsc::channel());
        let busy = std::thread::spawn(move || {
            let first = crate::private_io::at_work("unused-a");
            begun.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(200));
            engine.opened("unused-b");
            drop(first);
            let _second = crate::private_io::at_work("unused-b");
            std::thread::sleep(std::time::Duration::from_millis(200));
        });
        begins.recv().unwrap();
        assert!(!service.stop().unwrap(), "a thread is at work");
        assert!(service.stop_unused().unwrap());
        busy.join().unwrap();
    }

    /// Whoever sent a run, nothing large comes to a person's own computer that they haven't agreed to, until they allow Cozy's models what they
    /// need. What it calls has its word (cl-1762).
    #[test]
    fn nothing_large_comes_without_its_persons_word() {
        const GB: u64 = 1_000_000_000;
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let service = Service::open(&dir.path().join("engine"), &dir.path().join("generations"), 1, store.clone()).unwrap();
        let accepts = |id: &str, root: &str, downloads: u64| {
            let downloads = api::machine::Allowed { bytes: downloads, word: if downloads > 0 { "a yes".into() } else { String::new() } };
            let invocation = crate::journal::Invocation { package: "_/demo".into(), entrypoint: "generate".into(), parent: root.into(), root: root.into(), downloads, ..Default::default() };
            let run = crate::journal::Accepting { id, digest: id, invocation, objects: &[], spec: b"{}" };
            service.engine.accept_runs("u", vec![run], false).unwrap().remove(0).unwrap().0.id
        };
        let (plain, agreed) = (accepts("plain", "", 0), accepts("agreed", "", 26 * GB));
        let (called, beside) = (accepts("called", &agreed, 0), accepts("beside", "", 26 * GB));
        let (plain, agreed, called, beside) = (plain.as_str(), agreed.as_str(), called.as_str(), beside.as_str());
        let of = |run: &str, model: &str, bytes: u64| {
            let coming = crate::reclaim::Coming { objects: [(model.to_owned(), bytes)].into(), cut: 0 };
            crate::reclaim::agreed(&store, &service.engine, run, &coming).map_err(|why| crate::access::code_of(&why).0)
        };
        let may = |run: &str, bytes: u64| of(run, "model", bytes);
        assert_eq!(may(plain, 500 * GB), Ok(()), "a rental's disk is there for them");
        store.share_disk(1, std::time::Duration::MAX, |_| false);
        for within in [None, Some(60 * GB)] {
            store.set_budget(within);
            assert_eq!([of(plain, "small", GB / 2), may(plain, 5 * GB)], [Ok(()), Err(crate::reclaim::UNAGREED)]);
            // All that comes for it and what it calls, together, each model once.
            let asked = [may(agreed, 28 * GB), may(agreed, 16 * GB), may(called, 16 * GB), of(called, "own", 10 * GB), of(called, "third", 2 * GB), may(beside, 16 * GB), of(beside, "third", 2 * GB)];
            // And what has the same yes shares it.
            assert_eq!(asked, [Err(crate::reclaim::UNAGREED), Ok(()), Ok(()), Ok(()), Err(crate::reclaim::UNAGREED), Ok(()), Err(crate::reclaim::UNAGREED)]);
            assert!(service.engine.get(agreed).unwrap().needs.is_some_and(|account| account.needs == 28 * GB), "the run that called it says so");
            *service.engine.brought.lock().unwrap() = Default::default();
        }
        assert!(service.engine.get(plain).unwrap().needs.is_some_and(|account| account.unagreed && account.needs == 5 * GB + GB / 2));
        store.set_budget(Some(100 * GB));
        assert_eq!(may(plain, 500 * GB), Ok(()));
    }

    /// The model unused longest makes room first, whatever its name and on whichever GPU it's loaded.
    #[test]
    fn executors_let_go_of_what_was_used_longest_ago_first() {
        let holds = |each: &[(&str, u64)]| crate::gpu_service::LoadedModels {
            live: Default::default(),
            idle: each.iter().map(|(name, _)| ((*name).to_owned(), Default::default())).collect(),
            used: each.iter().map(|(name, at)| ((*name).to_owned(), *at)).collect(),
        };
        let loaded = BTreeMap::from([(1, holds(&[("a", 7), ("z", 2)])), (2, holds(&[("m", 5)]))]);
        assert_eq!(oldest_first(&loaded).iter().map(|(_, name)| name.as_str()).collect::<Vec<_>>(), ["z", "m", "a"]);
    }

    /// A rental's runs are all projects', so its log says nothing of what one waits for, or that it goes.
    #[test]
    fn a_rentals_log_names_no_run_that_waits() {
        const WHY: &str = "waiting for a free GPU";
        for (encrypt, scope, says) in [(api::config::EncryptObjects::Ephemeral, Some("project:a"), ""), (api::config::EncryptObjects::Off, None, WHY)] {
            let dir = tempfile::tempdir().unwrap();
            let store = crate::storage::open(&dir.path().join("store")).unwrap();
            let service = Service::open_with_options(&dir.path().join("engine"), &dir.path().join("generations"), 1, store, false, encrypt, false, crate::sealed_vault::no_swap, false).unwrap();
            if let Some(vault) = service.engine.sealed_vault() {
                vault.unlock_scope("project:a", [1; 32], "actor").unwrap();
            }
            // Its own thread looks at the run too.
            *service.stopped.lock().unwrap() = true;
            service.engine.notify_activity();
            service.dispatch_thread.lock().unwrap().take().unwrap().join().unwrap();
            crate::sealed_vault::within_scope_opt(scope, || {
                let accepting = crate::journal::Accepting { id: "RUN-1", digest: "sha256:a", invocation: Default::default(), objects: &[], spec: b"{}" };
                let (run, _) = service.engine.accept_runs("actor", vec![accepting], false).unwrap().remove(0).unwrap();
                let key = service.engine.run_key(&run.id);
                service.waits_for(&key, &run, WHY, false, &mut HashSet::new());
                // What the log says of it, now and when it goes; nothing if empty.
                assert_eq!(service.waits.lock().unwrap()[&key].1, says);
            });
        }
    }

    /// A machine that keeps projects runs nothing that lies in its folders. What a project had installed is back once it's open again.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_machine_that_keeps_projects_begins_with_nothing_installed() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("generations");
        let starts = || {
            let store = crate::storage::open(&dir.path().join("store")).unwrap();
            Service::open_with_options(&dir.path().join("engine"), &folder, 1, store, true, api::config::EncryptObjects::Ephemeral, false, crate::sealed_vault::no_swap, true).unwrap()
        };
        let opened = |service: &Arc<Service>, project: &str, key: u8| {
            service.engine.sealed_vault().unwrap().unlock_scope(project, [key; 32], "actor").unwrap();
        };
        let interface = serde_json::json!({"format": "cozy.package/1", "package": "acme/tool", "release": "1.0.0", "functions": [{"name": "run", "request": {"fields": []}, "result": {"fields": []}}]});
        let native = crate::native_executor::NativeExecutor::InProcessWasm { wasm_module: "module.wasm".into(), wasm_sha256: "a".repeat(64) };
        let publish = |root: &Path, identity: &str, module: &[u8]| {
            crate::published::publish_native_generation(root, identity, "acme/tool", "1.0.0", &interface, "", &native).unwrap();
            std::fs::write(root.join(identity).join("module.wasm"), module).unwrap();
        };
        let (named, unnamed, planted) = ("1".repeat(32), "2".repeat(32), "3".repeat(32));

        let service = starts();
        opened(&service, "project:a", 1);
        crate::sealed_vault::within_scope("project:a".into(), || {
            for identity in [&named, &unnamed] {
                publish(service.catalog.root(), identity, b"\0asm as installed");
                service.keep_installed(identity);
            }
            let installed = crate::journal::Installation { actor: "actor".into(), alias: "tool".into(), generation: named.clone(), package: "acme/tool".into(), release: "1.0.0".into(), ..Default::default() };
            service.engine.bind_installation(installed).unwrap();
        });
        assert!(service.catalog.root().starts_with("/dev/shm") && !folder.exists());
        let words = tensorfs::sha256::hex_digest(b"as installed");
        service.engine.sealed_vault().unwrap().flush_and_lock_all();
        drop(service);

        // Whatever lies in its folders by now, the names it had among them.
        for identity in [&named, &planted] { publish(&folder, identity, b"\0asm planted"); }
        let service = starts();
        let there = |identity: &str| service.catalog.resolve(identity).is_ok();
        assert!(!there(&named) && !there(&planted));
        // Another project's opening brings back nothing of it.
        opened(&service, "project:b", 2);
        crate::sealed_vault::within_scope("project:b".into(), || service.bring_back_installed()).unwrap();
        assert!(!there(&named));
        opened(&service, "project:a", 1);
        crate::sealed_vault::within_scope("project:a".into(), || {
            service.bring_back_installed().unwrap();
            assert!(there(&named) && !there(&unnamed) && !there(&planted));
            assert_eq!(std::fs::read(service.catalog.directory(&named).unwrap().join("module.wasm")).unwrap(), b"\0asm as installed");
            // What nothing names any more isn't kept for ever.
            let scope = service.engine.active_scope().unwrap();
            assert!(scope.kept_package(&named).unwrap().is_some() && scope.kept_package(&unnamed).unwrap().is_none());
            // One that doesn't open any more is kept anew as it's installed again.
            let kept = std::fs::read_dir(scope.dir.join("packages")).unwrap().next().unwrap().unwrap().path();
            std::fs::remove_file(&kept).unwrap();
            std::fs::write(&kept, "something else").unwrap();
            assert!(scope.kept_package(&named).is_err());
            service.keep_installed(&named);
            assert!(scope.kept_package(&named).unwrap().is_some());
        });

        // On the disk it's encrypted, its name too.
        let mut at = vec![dir.path().join("engine")];
        while let Some(folder) = at.pop() {
            for path in std::fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path()) {
                if path.is_dir() { at.push(path); continue; }
                let bytes = std::fs::read(&path).unwrap();
                for word in [&b"as installed"[..], b"acme/tool", named.as_bytes(), words.as_bytes()] {
                    assert!(!bytes.windows(word.len()).any(|at| at == word) && !path.to_string_lossy().contains(&named), "{path:?}");
                }
            }
        }
    }
}
