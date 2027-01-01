//! Run sources and preparation inside a run (`cozy.machine.v1` Run). A run is accepted at
//! once and prepares inside itself: its code installs, its models resolve at the run's Hub and
//! download, and each stage is the run's progress. Its Hub capability lives only in memory
//! (`hub::Capability`), as do its provider tokens, for the run's life (its children prepare with
//! them). A restart before it completes prepares it again from its kept spec; one sent with access
//! waits, `needs_access`, until its sender sends it again (`api::machine_runs::resume`).
use crate::{
    stored,
    call_memo::{self, Memo},
    execution::Stoppable,
    catalog::HeldGeneration,
    gpu_service::{without_gpus, KeptMember, Level, Member, Plan, Pool},
    hub,
    journal::{CallMemo, Execution, Failure, InputFile, Installation, Outcome, ResultRecord},
    objects::{Objects, Refused},
    published::{Providers, Publisher, Request},
    sealed_vault::RunKey,
    service::{Call, Service},
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use crate::stop::Stop;
use tensorfs::format::ObjectRef;
use std::{
    collections::{BTreeSet, HashMap},
    io,
    path::PathBuf,
    sync::{Arc, Mutex},
};

mod inputs;
mod model_folder;
mod read;
mod sent;
pub(crate) use read::{actor_id, Log, OutputSnapshot};
pub(crate) use sent::{choices, identity, identity_value, open_private, resume, resume_scope};

pub(crate) enum Source {
    /// A published release by name (th-245); empty: the Hub's newest. `digest`: the release digest its caller pinned (a project's
    /// lock, this computer's kept card), which its files must have; empty: none. `card`: its install card, an object its controller
    /// wrote (cl-1127), which it installs from in place of the Hub's plan; empty: none.
    Release { package: String, release: String, digest: String, card: String },
    /// An installation this machine already holds for the signer.
    Installation(String),
    /// No code: a warm run that only makes its model choices (`cozy model upload`).
    Models,
}

/// A published release a run installs: its package, release, pinned digest and the card its controller sent.
type Published = (String, String, String, String);

/// One member of the warm set a warm run carries (`RunSpec.set`).
pub(crate) struct SetItem {
    pub source: Source,
    pub entrypoint: String,
    pub models: Vec<stored::ModelChoice>,
    pub payload: Option<api::machine::Json>,
    /// As `Spec::lane`, for this member's main model.
    pub lane: String,
    pub level: Level,
    /// The item as the caller sent it, for Status.
    pub sent: Vec<u8>,
}

pub(crate) struct Spec {
    pub local_private: Option<api::machine::LocalPrivateStorage>,
    /// Prepare only (`kind: warm`): install and download, then succeed.
    pub warm: bool,
    /// `kind: remove`: the caller's installations of the source leave the machine.
    pub remove: bool,
    /// A warm run's whole warm set for its caller, replacing the previous one.
    pub set: Option<Vec<SetItem>>,
    /// A child run's parent execution (a call through its parent's seam).
    pub parent: String,
    pub source: Source,
    pub entrypoint: String,
    pub input: Value,
    pub inputs: Vec<InputFile>,
    pub models: Vec<stored::ModelChoice>,
    pub attention_kernel: String,
    /// Dev-only: the Runtime's attention capture spec; its run, and every child, always runs.
    pub attention_capture: String,
    /// `RunSpec::downloads`; a child has its root's.
    pub downloads: api::machine::Allowed,
    /// Project authority scope for isolating cross-request KV prefix caches across projects.
    pub project_scope: Option<String>,
    /// `RunSpec::calls`; a child has its root's.
    pub calls: Arc<[api::machine::Release]>,
    pub gpus: u32,
    /// The main model's lane; empty, and every other slot: the Hub's pick for the hardware. A
    /// model-only upload's commit lane.
    pub lane: String,
    pub priority: api::machine::Priority,
    /// The Hub the run reads, under its signer's newest capability there when its request carried one.
    pub hub: Option<hub::Source>,
    /// Provider tokens for source models, held in memory only.
    pub providers: Providers,
    pub tensorfs: Option<api::machine::TensorFSOptions>,
    /// `org/name`: the requester's repository for the run's weights outputs, or where a
    /// model-only warm run puts the source model it made.
    pub weights_destination: String,
    pub owner: String,
    /// A child run of a callee: the other package's App its parent's environment holds.
    pub application: String,
    /// Optional expected 16-hex `schema_hash` pinned by a parent's declared `calls[]` or caller,
    /// verified against the resolved release's real manifest in `Runs::prepare` (`P1-2`).
    pub expected_schema_hash: Option<String>,
    /// The spec's identity (its access excluded): a resubmitted id must carry the same.
    pub digest: String,
    /// This machine's owner sent it: its `local/` models are that sender's to upload.
    pub by_owner: bool,
    /// The spec as sent less its access, kept in the journal while it prepares so a restart
    /// prepares it again; empty for a child run.
    pub journaled: Vec<u8>,
}

/// Why `Service::room_for` lets a run's models not come.
fn roomless(why: String) -> Refused {
    let (code, said) = crate::access::code_of(&why);
    refused(code, said)
}

/// What `Runs::draft` makes of a run sent.
enum Drafted {
    /// Its id already names this spec's run.
    Held(Box<Execution>),
    New(Box<crate::journal::Invocation>, Vec<ObjectRef>),
}

pub(crate) struct Runs {
    pub service: Arc<Service>,
    pub objects: Arc<Objects>,
    /// The one resolver of a run's code and models.
    pub publisher: Arc<Publisher>,
    /// On a rental: its own Hub, where a run that names none reads anonymously.
    pub own_hub: Option<hub::Source>,
    /// Unfinished runs' preparation: their children prepare with it, and their weights are
    /// fetched and published with its access.
    pub contexts: Mutex<HashMap<RunKey, RunContext>>,
    /// One maker of a finished run's log at a time. A run waits for no other's: the scheduler's thread makes that of a run it refuses.
    pub projection: crate::one_per::OnePer<RunKey>,
    /// Bounded actor-scoped memo index for in-process `cozy:package@0.3.0` `.wasm` runs (`cl-1497`).
    pub wasm_memo: Arc<Mutex<crate::memo::MemoStore>>,
    /// Coalesced on-demand `model_need` fetches with ref-counted `Stop` across waiters (`cr-358`).
    pub(crate) need_fetches: NeedFetchCoordinator,
}

impl Runs {
    /// Project `project_id`'s records went, with those of its unfinished `runs`: so does what this machine holds of it beside them.
    pub(crate) fn erased(&self, project_id: &str, runs: &[RunKey]) {
        if let Some(calls) = self.service.calls() {
            for run in runs {
                calls.end_fetches(&run.id);
                calls.ended(&run.id);
            }
        }
        self.drop_caches(project_id);
    }

    /// What a lock that couldn't reach this machine owes it (cl-1064): the project's runs in the view that's gone are stopped and its
    /// records retired now (`Engine::end_project`), since none of them can settle there. Calcifer sends it before any new work.
    pub(crate) fn view_gone(&self, gone: &api::machine::ViewGone) -> Result<(), api::error::Error> {
        // Now too, however long its runs take to stop.
        self.drop_caches(&gone.project);
        self.service.engine.end_project(&gone.project, &gone.view).map_err(|error| match error.kind() {
            io::ErrorKind::AlreadyExists => api::error::Error::conflict("project_present", error.to_string()),
            _ => api::error::Error::conflict("private_storage_busy", error.to_string()),
        })?;
        // Done: the births kept for the view go with it.
        crate::private_io::forget_births(&gone.view);
        Ok(())
    }

    /// Project `project_id`'s idle CPU workers end, and the GPU workers and memos keep nothing of it.
    pub(crate) fn drop_caches(&self, project_id: &str) {
        if let Some(pool) = self.service.pool() {
            if let Err(error) = pool.close_project_namespace(project_id) {
                tracing::warn!("a project whose folder is gone: its executors: {}", crate::private_io::kind(&error));
            }
        }
        self.purge_private_wasm_memo(project_id);
    }

    /// Purge all `.wasm` memo entries for local private project `project_id` and release their
    /// memo-owned `wasm-memo:*` artifact leases.
    pub(crate) fn purge_private_wasm_memo(&self, project_id: &str) -> usize {
        let (purged, leases) = self
            .wasm_memo
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .purge_private_project(project_id);
        crate::memo::release_memo_leases(&self.service.engine, leases);
        purged
    }

    /// Opens `scope` for `actor`, and takes up what it left here.
    pub(crate) fn open_scope(
        self: &Arc<Self>, vault: &crate::sealed_vault::SealedVaultManager, scope: &str, key: [u8; 32], actor: &str,
    ) -> Result<api::machine::VaultScopeResponse, crate::sealed_vault::UnlockError> {
        let was_locked = vault.is_scope_locked(scope);
        let resp = vault.unlock_scope(scope, key, actor)?;
        if was_locked {
            crate::sealed_vault::within_scope(scope.to_owned(), || {
                let _ = self.service.engine.reconcile();
                let _ = crate::objects::restore(&self.service.engine);
                self.service.engine.finish_purges();
                if let Err(error) = self.service.bring_back_installed() {
                    tracing::warn!("what a project had installed here is installed again: {}", crate::private_io::kind(&error));
                }
                if let Some(pool) = self.service.pool() {
                    let _ = pool.wasm_packages().sweep_stale_leases_in_current_scope(&self.service.engine, Some(scope));
                }
                self.take_up_warm_set(vault, scope);
                let _ = resume(self);
            });
        }
        Ok(resp)
    }

    /// Restores the warm set `scope` left here, unless the machine still has it. If another is in its place, a lock comes meanwhile, or
    /// it fails, the next opening tries again.
    pub(crate) fn take_up_warm_set(&self, vault: &crate::sealed_vault::SealedVaultManager, scope: &str) {
        if !vault.take_warm_set(scope) {
            return;
        }
        let restored = crate::sealed_vault::within_scope(scope.to_owned(), || self.restore_warm_sets());
        let locked = vault.is_scope_locked(scope);
        if let (true, Some(pool)) = (locked, self.service.pool()) {
            pool.forget_warm_sets(scope);
        }
        if locked || !restored.unwrap_or(false) {
            vault.lost_warm_set(scope);
        }
    }

    /// Locks the projects nobody uses here any more, and drops what was prepared for a computer that's gone; whether a project waits for
    /// what still goes on in it.
    pub(crate) fn lock_unused(&self, lifecycle: &crate::machine::lifecycle::Lifecycle) -> bool {
        let Some(vault) = self.service.engine.sealed_vault() else { return false };
        crate::ahead::unfollowed(self);
        let (unused, mut waits) = vault.unused_scopes();
        for scope in unused {
            waits |= !self.lock_if_unused(&scope, lifecycle).unwrap_or_else(|error| {
                let why = match &error {
                    crate::sealed_vault::LockError::Io(error) => crate::private_io::kind(error),
                    other => format!("{other:?}"),
                };
                tracing::warn!("a project nobody uses here any more couldn't be locked, and is tried again: {why}");
                false
            });
        }
        waits
    }

    /// Whether `scope` is locked now. A lock drops what a run, a memo, a chat, a warm set or an unfinished upload left of the project.
    pub(crate) fn lock_if_unused(&self, scope: &str, lifecycle: &crate::machine::lifecycle::Lifecycle) -> Result<bool, crate::sealed_vault::LockError> {
        let engine = &self.service.engine;
        let Some(vault) = engine.sealed_vault() else { return Ok(false) };
        // When its jobs ended goes to the idle ledger before its journal is closed (cl-1423).
        let epoch = lifecycle.epoch();
        if let Ok((working, ended_ms)) = crate::sealed_vault::within_optional_scope(None, || engine.jobs(lifecycle.ended_ms())) {
            lifecycle.observe(crate::machine::lifecycle::Jobs { working, ended_ms }, epoch);
        }
        if !vault.lock_if_unused(scope)? {
            return Ok(false);
        }
        self.purge_vault_wasm_memo(scope);
        self.objects.drop_unfinished(scope);
        if let Some(pool) = self.service.pool() {
            if pool.forget_warm_sets(scope) {
                vault.lost_warm_set(scope);
            }
            // Opened again since: that opening didn't know yet.
            if !vault.is_scope_locked(scope) {
                self.take_up_warm_set(vault, scope);
            }
            if let Err(error) = pool.close_project_namespace(scope) {
                tracing::warn!("a locked project's executors: {}", crate::private_io::kind(&error));
            }
        }
        engine.notify_activity();
        Ok(true)
    }

    /// Purge all `.wasm` memo entries for sealed vault scope `vault_scope` and release any
    /// accessible `wasm-memo:*` artifact leases.
    pub(crate) fn purge_vault_wasm_memo(&self, vault_scope: &str) -> usize {
        let (purged, leases) = self
            .wasm_memo
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .purge_vault_scope(vault_scope);
        crate::memo::release_memo_leases(&self.service.engine, leases);
        purged
    }
}

/// Ref-counted coordinator for shared on-demand `model_need` fetches (`cr-358`).
///
/// Multiple runs waiting on the same missing objects share one underlying fetch whose `Stop` is
/// cancelled ONLY when the last active waiter cancels (so cancelling one waiter unblocks it
/// immediately without aborting another waiter's download, and cancelling the last waiter stops
/// the fetch immediately and frees the GPU lane).
#[derive(Default)]
pub(crate) struct NeedFetchCoordinator {
    in_flight: Arc<Mutex<HashMap<NeedFetchKey, Arc<SharedNeedFetch>>>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct NeedFetchKey {
    origin: String,
    objects: Vec<String>,
}

struct SharedNeedFetch {
    state: Mutex<SharedNeedState>,
    changed: std::sync::Condvar,
    fetch_stop: Stop,
}

struct SharedNeedState {
    active_waiters: usize,
    done: Option<std::result::Result<(), (tensorfs::err::Code, String)>>,
}

impl NeedFetchCoordinator {
    /// Join or start a shared fetch for `(origin, objects)` and wait until either the fetch
    /// finishes or `waiter_stop` is cancelled.
    ///
    /// When the last active waiter cancels before `done` is populated, `fetch_stop` is cancelled
    /// immediately so the underlying transfer aborts without blocking the GPU lane.
    fn fetch_or_join<F>(
        &self,
        key: NeedFetchKey,
        waiter_stop: &Stop,
        start_fetch: F,
    ) -> std::result::Result<(), (&'static str, String)>
    where
        F: FnOnce(Stop) -> std::result::Result<(), tensorfs::err::Refusal> + Send + 'static,
    {
        if waiter_stop.is_cancelled() {
            return Err(("cancelled", "cancelled".into()));
        }

        let (shared, is_leader) = {
            let mut map = self.in_flight.lock().unwrap();
            let joined = map.get(&key).cloned().and_then(|existing| {
                let mut st = existing.state.lock().unwrap();
                if st.done.is_none() {
                    st.active_waiters += 1;
                    drop(st);
                    Some(existing)
                } else {
                    None
                }
            });
            if let Some(existing) = joined {
                (existing, false)
            } else {
                let fresh = Arc::new(SharedNeedFetch {
                    state: Mutex::new(SharedNeedState {
                        active_waiters: 1,
                        done: None,
                    }),
                    changed: std::sync::Condvar::new(),
                    fetch_stop: Stop::default(),
                });
                map.insert(key.clone(), Arc::clone(&fresh));
                (fresh, true)
            }
        };

        if is_leader {
            let table = Arc::clone(&self.in_flight);
            let bg_key = key.clone();
            let bg_shared = Arc::clone(&shared);
            let bg_stop = shared.fetch_stop.clone();
            let vault_scope = crate::sealed_vault::current_scope();
            let private = crate::private_io::current();
            let spawn_res = std::thread::Builder::new()
                .name("model-need-fetch".into())
                .spawn(move || {
                    let outcome = crate::sealed_vault::within_optional_scope(vault_scope, || {
                        crate::private_io::within(private, || start_fetch(bg_stop))
                    })
                    .map_err(|r| (r.code, r.to_string()));
                    {
                        let mut map = table.lock().unwrap();
                        if map.get(&bg_key).is_some_and(|e| Arc::ptr_eq(e, &bg_shared)) {
                            map.remove(&bg_key);
                        }
                    }
                    let mut st = bg_shared.state.lock().unwrap();
                    if st.done.is_none() {
                        st.done = Some(outcome);
                        bg_shared.changed.notify_all();
                    }
                });
            if let Err(err) = spawn_res {
                {
                    let mut map = self.in_flight.lock().unwrap();
                    if map.get(&key).is_some_and(|e| Arc::ptr_eq(e, &shared)) {
                        map.remove(&key);
                    }
                }
                let mut st = shared.state.lock().unwrap();
                st.active_waiters = st.active_waiters.saturating_sub(1);
                st.done = Some(Err((
                    tensorfs::err::Code::IO_FAILED,
                    format!("failed to spawn model_need fetch thread: {err}"),
                )));
                shared.changed.notify_all();
                return Err(("model_fetch_failed", format!("failed to spawn model_need fetch thread: {err}")));
            }
        }

        let _on_cancel = waiter_stop.on_cancel({
            let shared = Arc::clone(&shared);
            move || {
                let _g = shared.state.lock().unwrap();
                shared.changed.notify_all();
            }
        });

        struct WaiterCleanup<'a> {
            table: &'a Mutex<HashMap<NeedFetchKey, Arc<SharedNeedFetch>>>,
            key: NeedFetchKey,
            shared: Arc<SharedNeedFetch>,
            finished: bool,
        }
        impl Drop for WaiterCleanup<'_> {
            fn drop(&mut self) {
                if self.finished {
                    return;
                }
                let should_cancel = {
                    let mut st = self.shared.state.lock().unwrap();
                    st.active_waiters = st.active_waiters.saturating_sub(1);
                    st.active_waiters == 0 && st.done.is_none()
                };
                if should_cancel {
                    let mut map = self.table.lock().unwrap();
                    if map.get(&self.key).is_some_and(|e| Arc::ptr_eq(e, &self.shared)) {
                        map.remove(&self.key);
                    }
                    drop(map);
                    self.shared.fetch_stop.cancel();
                }
            }
        }
        let mut cleanup = WaiterCleanup {
            table: &self.in_flight,
            key,
            shared: Arc::clone(&shared),
            finished: false,
        };

        let mut st = shared.state.lock().unwrap();
        loop {
            if waiter_stop.is_cancelled() {
                drop(st);
                drop(cleanup);
                return Err(("cancelled", "cancelled".into()));
            }
            if let Some(outcome) = st.done.clone() {
                st.active_waiters = st.active_waiters.saturating_sub(1);
                cleanup.finished = true;
                return match outcome {
                    Ok(()) => Ok(()),
                    Err((code, msg)) => {
                        let err_code = match code {
                            tensorfs::err::Code::CAPACITY_EXHAUSTED => "machine_disk_full",
                            tensorfs::err::Code::DISK_FAILED => "machine_disk_failed",
                            tensorfs::err::Code::CREDENTIAL_REQUIRED => "hub_credential_refused",
                            _ => "model_fetch_failed",
                        };
                        Err((err_code, msg))
                    }
                };
            }
            st = shared.changed.wait(st).unwrap();
        }
    }
}

/// What a run's children prepare with: its installation, Hub access, owner, attention pin, lane
/// and the model choices addressed to its callables (`<entrypoint>.models.<p>`).
#[derive(Clone, Default)]
pub(crate) struct RunContext {
    pub(crate) installation: String,
    /// Pre-cached parent installation snapshot (`cl-1495`) so child dispatch avoids SQLite reads.
    pub(crate) parent_installed: Option<Arc<Installation>>,
    /// Pre-cached flag indicating whether the parent runs as a sandboxed `.wasm` generation.
    pub(crate) parent_is_wasm: bool,
    pub(crate) hub: Option<hub::Source>,
    pub(crate) providers: Providers,
    pub(crate) tensorfs: Option<api::machine::TensorFSOptions>,
    pub(crate) weights_destination: String,
    pub(crate) owner: String,
    pub(crate) attention_kernel: String,
    pub(crate) attention_capture: String,
    pub(crate) project_scope: Option<String>,
    /// `RunSpec::calls`.
    pub(crate) releases: Arc<[api::machine::Release]>,
    pub(crate) gpus: u32,
    pub(crate) lane: String,
    pub(crate) models: Vec<stored::ModelChoice>,
    /// What its weights come under before its call's executor reads them (`Fetch::ahead`).
    pub(crate) ahead: Option<Arc<crate::access::Fetch>>,
    /// Its guesses at what its calls read, come beside its own weights (`fetch_internal`, cl-1281), until its first call wants its own.
    pub(crate) calls: Option<Arc<crate::access::Fetch>>,
    /// The same of one that loads no model itself, which has them under `ahead`.
    pub(crate) guessing: Option<std::sync::Weak<crate::access::Fetch>>,
    /// What its function's rules say this request doesn't need (cl-1103): each such model slot's checkpoint and components with
    /// its parameter, and each such function it calls. A read or a call of one is its rule's miss, said on the run.
    pub(crate) unneeded: Vec<(String, Vec<String>, String)>,
    pub(crate) uncalled: BTreeSet<String>,
}

/// Whom a resolution is for: the account its org-relative model names belong to, its provider
/// tokens, its GPUs, and its run's place in the machine's install and download lines.
#[derive(Clone)]
struct Asker {
    owner: String,
    providers: Providers,
    gpus: u32,
    order: u64,
}

/// Where a preparation's stage and bytes go.
type Report = Arc<dyn Fn(&str, u64, u64) + Send + Sync>;

/// A project's fetch ahead: a function's warm run, for a job still waiting on another's output.
fn fetches_ahead(spec: &Spec) -> bool {
    spec.warm && !spec.entrypoint.is_empty() && spec.set.is_none() && !matches!(spec.source, Source::Models)
}

/// Every checkpoint `needs` names, needed or extra, each with its components.
fn all_of(needs: &crate::access::Needs) -> crate::access::Selected {
    needs.needed.iter().chain(needs.extras.iter().flat_map(|(_, set)| set)).cloned().collect()
}

/// A call's place in the download line (cl-1077), as the GPU queue offers it (`queue::job`): one sharing a GPU an ancestor
/// holds (its family's) goes ahead of every queued run's; any other, an orchestrator's, takes its root's place in job order, so a
/// later run's call never goes ahead of an earlier run about to start.
fn call_order(record: &Execution) -> u64 {
    match record.invocation.family.is_empty() {
        false => crate::origin::priority::STARTED,
        true => record.root_seq(),
    }
}

/// The slot of `package`'s `interface` a choice's parameter addresses: its full slot path
/// (`<callable>.models.<parameter>`), or that path behind the package's name, as the CLI names
/// another package's callable (`<org>/<name>/<callable>.models.<parameter>`).
fn addressed(parameter: &str, package: &str, interface: &Value) -> Option<String> {
    let path = parameter
        .strip_prefix(package)
        .and_then(|rest| rest.strip_prefix('/'))
        .unwrap_or(parameter);
    api::interface::entrypoints(interface)
        .any(|entry| api::interface::models(entry).iter().any(|slot| {
            let owner = api::interface::name(entry).unwrap_or_default();
            api::interface::full_slot_path(owner, slot).is_ok_and(|p| p == path)
        }))
        .then(|| path.to_string())
}

/// A child inherits only choices addressed to its declared slots, even when an unrelated
/// parent slot has the same short name. Keep prediction and actual child calls in sync.
fn child_choices(
    models: &[stored::ModelChoice], package: &str, interface: &Value, function: &str,
) -> Vec<stored::ModelChoice> {
    let prefix = format!("{function}.");
    models.iter().filter_map(|choice| {
        let parameter = addressed(&choice.parameter, package, interface).filter(|path| path.starts_with(&prefix))?;
        Some(stored::ModelChoice { parameter, ..choice.clone() })
    }).collect()
}

/// A native child in another package must not inherit an unrelated parent
/// slot just because both export the same function and parameter names.
fn external_choices(
    models: &[stored::ModelChoice], package: &str, interface: &Value, function: &str,
) -> Vec<stored::ModelChoice> {
    let scope = format!("{package}/");
    let targeted: Vec<_> = models.iter().filter(|c| c.parameter.starts_with(&scope)).cloned().collect();
    child_choices(&targeted, package, interface, function)
}

/// The root's own go to `Publisher::grants` as sent. For a same-package child, bare choices
/// belong to the root, except where native promotion explicitly maps a slot to that child.
fn predicted_choices(
    installation: &Installation, root: &str, function: &str, models: &[stored::ModelChoice],
) -> Result<Vec<stored::ModelChoice>, Refused> {
    if models.is_empty() || function == root {
        return Ok(models.to_vec());
    }
    let interface: Value = serde_json::from_slice(&installation.interface)
        .map_err(|_| refused("package_interface_invalid", "The cached package metadata on this machine is corrupted. Retry the run to refresh it."))?;
    let mut own = child_choices(models, &installation.package, &interface, function);
    if let (Some(parent), Some(child)) = (
        api::interface::entrypoint(&interface, root),
        api::interface::entrypoint(&interface, function),
    ) {
        for slot in api::interface::models(parent) {
            for path in crate::published::slot_source_paths(slot) {
                if !api::interface::models(child)
                    .iter()
                    .any(|s| api::interface::full_slot_path(function, s).is_ok_and(|p| p == path))
                {
                    continue;
                }
                let has_model = own
                    .iter()
                    .any(|c| c.parameter == path && crate::published::model_override(c));
                let has_adapters = own
                    .iter()
                    .any(|c| c.parameter == path && !c.adapters.is_empty());
                if has_model && has_adapters {
                    continue;
                }
                let Some(promoted) = crate::published::promoted_choice(slot, path, models) else {
                    continue;
                };
                match (has_model, has_adapters) {
                    (false, false) => {
                        own.push(stored::ModelChoice {
                            parameter: path.to_owned(),
                            ..promoted
                        });
                    }
                    (true, false) => {
                        if !promoted.adapters.is_empty() {
                            if let Some(entry) = own
                                .iter_mut()
                                .find(|c| c.parameter == path && crate::published::model_override(c))
                            {
                                entry.adapters = promoted.adapters;
                            }
                        }
                    }
                    (false, true) => {
                        if crate::published::model_override(&promoted) {
                            if let Some(entry) = own
                                .iter_mut()
                                .find(|c| c.parameter == path && !c.adapters.is_empty())
                            {
                                let adapters = std::mem::take(&mut entry.adapters);
                                *entry = stored::ModelChoice {
                                    parameter: path.to_owned(),
                                    adapters,
                                    ..promoted
                                };
                            }
                        }
                    }
                    (true, true) => unreachable!(),
                }
            }
        }
    }
    Ok(own)
}

/// The functions that construct a model and that `entrypoint` of `installation` calls
/// (`needs::callees`); none that its rules say the request doesn't call (`uncalled`, cl-1103).
fn internal_models(installation: &Installation, entrypoint: &str, uncalled: &BTreeSet<String>)
    -> Result<Vec<String>, Refused> {
    let interface: Value = serde_json::from_slice(&installation.interface)
        .map_err(|_| refused("package_interface_invalid", "The cached package metadata on this machine is corrupted. Retry the run to refresh it."))?;
    Ok(needs::callees(&interface, &[], entrypoint, uncalled))
}

/// What the rules of `entrypoint` in `admitted` say of the request `input` (`needs::Admitted::answers`, cl-1103/cl-1364): each model slot or
/// called function it needs, and each it doesn't. A call sent no request (a warm run, a hint) has no answers: its ruled slots are
/// as on-demand ones.
fn ruled(admitted: &needs::Admitted, entrypoint: &str, input: &Value) -> needs::Answers {
    if input.is_null() {
        return needs::Answers::default();
    }
    admitted.answers(entrypoint, input)
}

/// The request `spec`'s rules read: the one sent. A warm run sent none names no request, which is not a request of defaults.
fn asked(spec: &Spec) -> &Value {
    static NONE: Value = Value::Null;
    match spec.warm && spec.input.as_object().is_some_and(serde_json::Map::is_empty) {
        true => &NONE,
        false => &spec.input,
    }
}

/// What run `spec` wants of `interface`'s models, by slot (`needs::wants`, cl-1103): what its function's rules say of its request
/// (`ruled`), a predicted request's as a sent one's (cl-1123), walked over the functions it calls.
fn wants_of(interface: &Value, spec: &Spec) -> needs::Wants {
    let admitted = needs::Admitted::of(interface);
    needs::wants(interface, &[], &spec.entrypoint, &ruled(&admitted, &spec.entrypoint, asked(spec)))
}

/// Whether `installation` declares a public entrypoint `name` for a warm set.
fn declares(installation: &Installation, name: &str) -> Result<bool, Refused> {
    let interface: Value = serde_json::from_slice(&installation.interface)
        .map_err(|_| refused("package_interface_invalid", "The cached package metadata on this machine is corrupted. Retry the run to refresh it."))?;
    let entry = api::interface::entrypoint(&interface, name);
    if let Some(entry) = entry {
        public_root(entry)?;
    }
    Ok(entry.is_some())
}
fn public_root(entry: &Value) -> Result<(), Refused> {
    if api::interface::internal(entry) {
        return Err(refused(
            "callable_internal",
            format!("{} is an internal package function, which only its package's own code calls: `cozy run <package>` lists the ones you can", api::interface::name(entry).unwrap_or_default()),
        ));
    }
    Ok(())
}
/// The CLI's `%XX` file-name escape (`cozy model upload`), undone.
fn unescape(name: &str) -> String {
    let bytes = name.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match (bytes[i], name.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok())) {
            (b'%', Some(byte)) => { out.push(byte); i += 3; }
            (byte, _) => { out.push(byte); i += 1; }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
/// Why the built-in `package` won't do `request`, sent with `files`, in the words its worker would use once everything is downloaded
/// (cr-760). None: it takes it, or something else is to be said of it later.
pub fn request_refused(package: &str, function: &str, attention_kernel: &str, request: &Value, files: &[api::machine::InputFile]) -> Option<String> {
    let files: Vec<InputFile> = files.iter().cloned().map(Into::into).collect();
    refused_by_its_package(package, function, attention_kernel, request, &files)
}

/// `request` as `Runs::prepare` tidies it up for the worker: a package is stricter with names than Cozy is. One that can't be tidied up,
/// or whose function isn't there, is refused later in the words for that.
fn refused_by_its_package(package: &str, function: &str, attention_kernel: &str, request: &Value, files: &[InputFile]) -> Option<String> {
    let builtin = api::builtins::find(package)?;
    let interface = builtin.cached_descriptor().interface.clone();
    let entry = api::interface::entrypoint(&interface, function)?;
    let mut request = request.clone();
    inputs::validate_and_normalize_request_with_interface(Some(&interface), entry, Some(builtin.package), &mut request, files).ok()?;
    api::builtins::refuses(builtin.package, function, attention_kernel, &request)
}

fn refused(code: &'static str, message: impl Into<String>) -> Refused {
    Refused {
        code,
        message: message.into(),
        locked: None,
    }
}

/// A warm choice made present (`Runs::present`): its header, the commit naming it, its result
/// row, the folder it was admitted from, and the store that holds it when that is not the machine's: a project's run's weights
/// output is in that project's store (cl-984), read there by an upload that is the project's work (cl-993).
struct Present {
    header: ObjectRef,
    tree: Option<ObjectRef>,
    row: Value,
    folder: Option<model_folder::Folder>,
    own_store: Option<Arc<crate::storage::Store>>,
}

/// Refuses `model`, whose `header` is `cozytensors/1`: nothing new is made from it.
fn current(store: &tensorfs::store::Store, header: &ObjectRef, model: &str) -> Result<(), Refused> {
    let read = store.read(header).map_err(|e| e.to_string())
        .and_then(|bytes| tensorfs::format::Header::from_cbor(&bytes).map_err(|e| e.to_string()))
        .map_err(|e| refused("model_resolution_failed", format!("{}: {e}", header.id())))?;
    match read.is_v2() {
        true => Ok(()),
        false => Err(refused("model_outdated", crate::published::outdated(&read, &header.id(), model))),
    }
}

/// A commit's repo files (configs, a tokenizer), which go with its header.
fn repo_files(store: &tensorfs::store::Store, tree: Option<&ObjectRef>) -> Result<std::collections::BTreeMap<String, ObjectRef>, Refused> {
    let Some(tree) = tree else { return Ok(Default::default()) };
    store.tree(tree).map(|t| t.repo_files().map(|(p, r)| (p.to_owned(), r.clone())).collect())
        .map_err(|e| refused("checkpoint_invalid", e.to_string()))
}

/// A named commit (tree) or header already held for an upload; a local one never falls back to a
/// remote repository or its newest release.
fn held_tree(store: &crate::storage::Store, choice: &stored::ModelChoice) -> Result<Option<crate::published::Named>, Refused> {
    let Some(manifest) = choice.manifest.as_ref().filter(|_| !choice.model.is_empty()) else {
        return Ok(None);
    };
    let id = tensorfs::sha256::hex(&manifest.digest);
    let object = match crate::storage::held(store, &id) {
        Ok(object) => object,
        Err(error) if error.kind() == io::ErrorKind::NotFound && !choice.model.starts_with("local/") => return Ok(None),
        Err(error) => return Err(refused("checkpoint_absent", format!("held checkpoint sha256:{id}: {error}"))),
    };
    let named = |lane, tree, header| crate::published::Named {
        model: choice.model.clone(), release: choice.release.clone(), lane, tree, header: Some(header), reasons: vec![],
    };
    let Some(parsed) = crate::storage::tree_or_header(store, &object).map_err(|error| refused("checkpoint_invalid", error.to_string()))? else {
        return Ok(Some(named(choice.lane.clone(), None, object)));
    };
    let header = parsed.header().map_err(|error| refused("checkpoint_invalid", error.to_string()))?.1.clone();
    Ok(Some(named(parsed.lane, Some(object), header)))
}

/// `header` with its repo `files` as a new commit of `destination` in lane `lane`, uploaded from
/// `store` to the run's TensorFS endpoint under the requester's newest capability at its Hub, else the
/// one the request carried. `stop` ends it at any point, its commit too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload(
    options: &api::machine::TensorFSOptions, hub: Option<&hub::Source>, destination: &str, lane: &str,
    header: &ObjectRef, files: &std::collections::BTreeMap<String, ObjectRef>, store: &tensorfs::store::Store,
    control: &tensorfs::fetch::UploadControl<'_>, stop: &Stop,
) -> Result<tensorfs::fetch::Uploaded, Refused> {
    use tensorfs::fetch::{bearer, upload_checkpoint, Client, Endpoint, SourcePolicy};
    let failed = |error: String| refused("upload_failed", error);
    // A lane the precision table names is the weights' width: never int8 weights labelled bf16.
    let read = store.read(header).map_err(|e| e.to_string())
        .and_then(|bytes| tensorfs::format::Header::from_cbor(&bytes).map_err(|e| e.to_string()))
        .map_err(|e| refused("checkpoint_invalid", e))?;
    let held = crate::precision::Profile::of(&read);
    let named = crate::precision::bits(lane);
    if named > 0 && held.bits > 0 && named != held.bits {
        return Err(refused("commit_lane_mismatch", format!(
            "lane {lane} is {named}-bit, and these weights are {} ({}-bit): name the lane they hold (`--lane {}`)", held.family, held.bits, held.family)));
    }
    let commit = tensorfs::format::Tree::of(lane, header.clone(), files).map_err(|e| refused("invalid_request", e.to_string()))?;
    let tree = store.put_tree(&commit).map_err(|e| failed(e.to_string()))?;
    let policy = SourcePolicy { any_host: true, max_redirects: 8, ..Default::default() };
    let client = match options.ca_der.is_empty() {
        true => Ok(Client::new(policy)),
        false => Client::with_roots(policy, hub::pem(&options.ca_der).as_bytes()),
    }.map_err(|error| failed(error.to_string()))?;
    let token = match hub.and_then(|hub| hub.capability_at(&options.endpoint)) {
        Some(capability) => Some(capability as Arc<dyn tensorfs::fetch::TokenProvider>),
        None => (!options.token.is_empty()).then(|| bearer(options.token.clone())),
    };
    let anonymous = token.is_none();
    let mut endpoint = Endpoint::new(&client, &options.endpoint, token).map_err(|error| failed(error.to_string()))?;
    if anonymous {
        endpoint = endpoint.anonymous();
    }
    let runtime = tensorfs::fetch::runtime().map_err(|error| failed(error.to_string()))?;
    runtime.block_on(stop.unless(upload_checkpoint(&endpoint, destination, &tree, store, control)))
        .ok_or_else(|| failed("stopped".into()))?
        .map_err(|error| failed(error.to_string()))
}

/// Target package/application of a child call resolved uniformly across same-package,
/// built-in, actor-installed (`.wasm` or native), and declared-release callees (`cl-1497`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ChildTarget {
    /// Canonical `org/name` package identifier (e.g. `acme/child`, `_/flux.3-klein`).
    pub(crate) package: String,
    /// Optional application label (e.g. `flux_3_klein:app`, `wasm:app`).
    pub(crate) application: String,
    /// Optional actor-owned installation alias when already resolved in the journal.
    pub(crate) installation: Option<String>,
    /// Optional pinned release SemVer from the parent's declared `calls` manifest.
    pub(crate) release: Option<String>,
    /// Optional pinned release digest (`sha256:...`) from the parent's declared `calls` manifest.
    pub(crate) digest: Option<String>,
    /// Optional expected 16-hex `schema_hash` verified against the resolved release in `Runs::prepare` (`P1-2`).
    pub(crate) expected_schema_hash: Option<String>,
}

/// Verify that a resolved package entrypoint's real `schema_hash` matches `expected_schema_hash`
/// (from `calls[].schema_hash` or typed caller on an uninstalled declared release, `P1-2`).
fn verify_resolved_schema_hash(
    package: &str,
    entrypoint: &str,
    entry: &Value,
    native_executor: Option<&crate::native_executor::NativeExecutor>,
    expected_schema_hash: Option<&str>,
) -> Result<(), Refused> {
    let Some(expected) = expected_schema_hash.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let builtin_pkg = api::builtins::find(package).map(|b| b.package);
    let actual = entry
        .get("schema_hash")
        .and_then(Value::as_str)
        .and_then(api::registry::normalize_schema_hash)
        .or_else(|| {
            let pkg = builtin_pkg?;
            api::builtins::schema_hash(pkg, entrypoint).or_else(|| {
                crate::registry::Builtins::shared()
                    .for_executor(native_executor)
                    .ok()
                    .and_then(|reg| reg.schema_hash(pkg, entrypoint).map(str::to_owned))
            })
        })
        .or_else(|| api::interface::function_schema_hash(package, entry));
    match actual {
        Some(ref got) if got.eq_ignore_ascii_case(expected) => Ok(()),
        Some(got) => Err(refused(
            "schema_mismatch",
            format!(
                "{package}/{entrypoint}: expected schema_hash {expected} does not match resolved release schema_hash {got}"
            ),
        )),
        None => Err(refused(
            "schema_mismatch",
            format!(
                "{package}/{entrypoint}: resolved release declares no schema_hash matching expected {expected}"
            ),
        )),
    }
}

/// Hard child-call nesting cap preventing unbounded recursion / call bombs.
const MAX_CHILD_DEPTH: usize = 4;

fn canonical_child_package(raw: &str) -> String {
    let norm = api::registry::normalize_package(raw);
    api::builtins::find(&norm)
        .map(|b| b.package.to_owned())
        .unwrap_or(norm)
}

/// What `caller`'s manifest `interface` lists of its `function`'s call of `package`/`entrypoint`. A package calls its own functions and those
/// it lists (`calls`), nothing else: what it doesn't is refused here, before anybody is asked for it. None: it's its own.
/// `caller` is its package and release. A `release` that it asks for has to be its own or the listed one; a built-in has none.
fn listed_call<'a>(interface: &'a Value, caller: (&str, &str), function: &str, package: &str, release: Option<&str>, entrypoint: &str) -> Result<Option<&'a Value>, Refused> {
    let listed = api::interface::entrypoint(interface, function).and_then(|entry| entry.get("calls")).and_then(Value::as_array);
    let named = |call: &&Value| {
        call["function"].as_str() == Some(entrypoint) && call["package"].as_str().is_some_and(|named| canonical_child_package(named) == package)
    };
    let asks = |known: &str| release.is_none_or(|asked| asked.trim().is_empty() || asked.trim() == known);
    match listed.and_then(|calls| calls.iter().find(named)) {
        None if canonical_child_package(caller.0) == package && asks(caller.1) => Ok(None),
        Some(call) if api::builtins::is_builtin(package) || asks(call["release"].as_str().unwrap_or_default().trim()) => Ok(Some(call)),
        _ => {
            let (caller, package) = (api::names::shown(caller.0), api::names::shown(package));
            let at = release.map(|release| format!("@{release}")).unwrap_or_default();
            Err(refused("child_undeclared", format!("{caller}/{function} doesn't list {package}/{entrypoint}{at} among its calls, so it can't call it. Its author can add it to `calls` in the package's manifest.")))
        }
    }
}

/// Choose the child `Source` for an in-process `.wasm` `child_package_call`: prefer an active
/// local installation, otherwise use `Source::Release`. A built-in is this Cozy's own, whatever release is asked.
fn child_package_call_source(
    matching_install: Option<Installation>,
    package: &str,
    release: Option<&str>,
    digest: Option<&str>,
    card: &str,
) -> Source {
    match matching_install {
        Some(inst) => Source::Installation(inst.alias),
        None => {
            let (package, release) = match api::builtins::find(package) {
                Some(builtin) => (builtin.package, api::release()),
                None => (package, release.map_or("", str::trim)),
            };
            Source::Release {
                package: package.to_owned(),
                release: release.to_owned(),
                digest: digest.unwrap_or_default().to_owned(),
                card: card.to_owned(),
            }
        }
    }
}

/// The release of `package` that its run came with (`RunSpec::calls`), where a call names no other `release` or `digest`.
fn came_with<'a>(calls: &'a [api::machine::Release], package: &str, release: Option<&str>, digest: Option<&str>) -> Option<&'a api::machine::Release> {
    let same = |asked: Option<&str>, came: &str| asked.is_none_or(|asked| asked == came);
    calls.iter().find(|came| canonical_child_package(&came.package) == package && same(release, &came.release) && same(digest, &came.digest))
}

impl Runs {
    /// Run `id`'s place in this machine's install and download lines (cl-905; Owner decision
    /// 2026-12-13), `rank` within it: a started run's call first, then each root in SRDF order when
    /// `absent_bytes` is known (or FIFO acceptance fallback otherwise); a project's fetch ahead
    /// behind every run, as the job it prepares will be; a prepare item behind those, where its
    /// list has it (`ahead::place`).
    fn order(&self, id: &str, spec: &Spec, rank: u32) -> u64 {
        self.place(id, fetches_ahead(spec), rank)
    }

    /// `order`, for a run that fetches ahead or not (unsized fallback).
    fn place(&self, id: &str, ahead: bool, rank: u32) -> u64 {
        self.place_with(id, ahead, None, rank)
    }

    /// `order`, sized by total missing bytes (`absent_bytes`) for SRDF class-0 ordering.
    fn place_sized(&self, id: &str, ahead: bool, absent_bytes: u64, rank: u32) -> u64 {
        self.place_with(id, ahead, Some(absent_bytes), rank)
    }

    fn place_with(&self, id: &str, ahead: bool, absent_bytes: Option<u64>, rank: u32) -> u64 {
        use crate::origin::priority;
        let next = |run: u64| match absent_bytes {
            Some(bytes) => priority::next_sized(run, bytes, rank),
            None => priority::next(run, rank),
        };
        match self.service.engine.get(id) {
            Ok(record) if !record.invocation.parent.is_empty() => next(call_order(&record)),
            // A caller's guess goes at its item's place in its list, not at its run's acceptance (cl-1278).
            Ok(_) if ahead && crate::ahead::guess(self.service.engine.run_name(id).sent_as()) => {
                priority::prepare(crate::ahead::place(self.service.engine.run_name(id).sent_as()), false, rank)
            }
            Ok(record) if ahead => priority::ahead(crate::run_table::turn(record.root_seq()), rank),
            Ok(record) => next(record.root_seq()),
            Err(_) => priority::BEHIND,
        }
    }

    fn asker(&self, id: &str, spec: &Spec) -> Asker {
        // A caller's guess resolves ahead of every guess's weights, still behind every run (cl-1104): what a changed guess reads is
        // known at once, never once the guess before it has fetched all it wanted, and what that one wanted alone ends (`ahead::put`).
        let order = match fetches_ahead(spec) && crate::ahead::guess(self.service.engine.run_name(id).sent_as()) {
            true => crate::origin::priority::prepare(0, false, 0),
            false => self.order(id, spec, 0),
        };
        let runtime_gpus = if spec.parent.is_empty() { 0 } else { spec.gpus };
        Asker { owner: spec.owner.clone(), providers: spec.providers.clone(), gpus: runtime_gpus, order }
    }

    /// What run `id` needs of `installation` (`access::Needs`, cl-1102), whose environment need not be built yet (cl-966): `wants`,
    /// what it wants of its models by slot (cl-1103), resolved to the checkpoints of each function it names, its own or one it calls
    /// (`published::predicted`), each at once, in its package's order. Another package's function (`<distribution>/<function>`,
    /// cl-1123) resolves as its child run will: in the App of `callees`, its environment's, that holds it, with the choices addressed
    /// to its slots and its own default lane (`child_spec`). A called function that doesn't resolve is left out, said; its own is the
    /// run's refusal, and so is a stop. `own`: its own function's plan, when its preparation made one (cl-1281: one with slots that
    /// calls others).
    #[allow(clippy::too_many_arguments)]
    fn needs(
        &self, id: &str, installation: &Installation, hub: Option<hub::Source>, asker: &Asker,
        (entrypoint, input): (&str, &Value), wants: &needs::Wants, (models, lane): (&[stored::ModelChoice], &str), own: Option<&Plan>, observe: Option<&Report>,
        stop: Option<&Stop>,
    ) -> Result<crate::access::Needs, Refused> {
        let predicted = |named: &str| -> Result<Option<Plan>, Refused> {
            if let Some((distribution, _)) = named.split_once('/') {
                return Err(refused("child_undeclared", format!("this environment holds no package {distribution}")));
            }
            let own = predicted_choices(installation, entrypoint, named, models)?;
            // Of what it calls nobody knows yet what they'll be asked.
            let input = if named == entrypoint { input } else { &Value::Null };
            let request = self.request(id, Some(installation.clone()), None, hub.clone(), asker, named, &own, lane, input);
            let report = observe.cloned().map(|report| Box::new(move |stage: &str, done: u64, total: u64| report(stage, done, total)) as crate::published::Observer);
            self.publisher.predicted(&self.service, &request, report, stop).map_err(|(code, message)| refused(code, message))
        };
        let functions = wants.functions();
        let private = crate::private_io::current();
        let vault_scope = crate::sealed_vault::current_scope();
        let each: Vec<_> = std::thread::scope(|scope| {
            let each: Vec<_> = functions.iter().map(|function| scope.spawn(|| match own.filter(|_| *function == entrypoint) {
                Some(plan) => Ok(Some(plan.clone())),
                None => crate::sealed_vault::within_optional_scope(vault_scope.clone(), || {
                    crate::private_io::within(private.clone(), || predicted(function))
                }),
            })).collect();
            each.into_iter().map(|read| read.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
        });
        // Each plan by the package it is of (none: its own), as a slot names it.
        let mut plans = vec![];
        for (function, read) in functions.into_iter().zip(each) {
            match read {
                Ok(plan) => plans.extend(plan.map(|plan| (function.split_once('/').map(|(distribution, _)| distribution), plan))),
                Err(error) if function == entrypoint || error.code == crate::published::CANCELED => return Err(error),
                Err(error) => crate::private_io::warning(&self.service.engine, id, format_args!("{function}'s weights aren't fetched ahead: {}", error.message)),
            }
        }
        let selected = |slot: &str| {
            let (package, path) = slot.split_once('/').map_or((None, slot), |(distribution, path)| (Some(distribution), path));
            plans.iter().filter(|(of, _)| *of == package).find_map(|(_, plan)| plan.reads(path))
        };
        Ok(crate::access::Needs::of(needs::resolved(wants, selected)))
    }

    /// The run this id already names, if its spec is `digest`; another spec is a conflict.
    pub(crate) fn existing(&self, actor: &str, id: &str, digest: &str) -> Result<Option<Execution>, Refused> {
        match self.service.engine.get_public(Some(actor), id) {
            Ok(run) if run.canceled_before_acceptance && run.state == crate::journal::State::Canceled => Ok(Some(run)),
            Ok(run) if run.submission.as_ref().is_some_and(|s| s.invocation_digest == digest) => Ok(Some(run)),
            Ok(_) => Err(refused("run_id_conflict", "This run ID is already in use by a different request. Start a new run instead.")),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Accepts the run (or answers the one this id already names) and starts its preparation:
    /// an admission of one (`admit`).
    pub(crate) fn submit(self: &Arc<Self>, actor: &str, id: &str, spec: Spec) -> Result<Execution, Refused> {
        let (run, _) = self.admit(actor, vec![(id.to_string(), spec)])?.pop().expect("one run admitted")?;
        Ok(run)
    }

    /// Accepts `runs` as one admission (cl-816): each new one is journaled with the others, in one
    /// transaction, before any prepares, so the scheduler packs them together as the machine's
    /// quote did. Each answers its run (the one its id already names, too) and whether it is new,
    /// or why it was refused, alone. An accepted run is answered before its inputs are checked:
    /// they may be gone since.
    pub(crate) fn admit(self: &Arc<Self>, actor: &str, runs: Vec<(String, Spec)>) -> io::Result<Vec<Result<(Execution, bool), Refused>>> {
        // Object sweeps stay out from validation through acceptance.
        let custody = self.objects.guard();
        let mut answers: Vec<Option<Result<(Execution, bool), Refused>>> = vec![];
        let mut drafts = vec![];
        for (id, spec) in runs {
            match self.draft(actor, &id, &spec) {
                Ok(Drafted::New(invocation, references)) => {
                    drafts.push((answers.len(), id, spec, invocation, references));
                    answers.push(None);
                }
                Ok(Drafted::Held(run)) => {
                    // A run a restart left `needs_access` takes the re-sent spec's access and prepares on.
                    if self.service.engine.unpark(&run.id)? {
                        self.prepare_later(actor, &run.id, spec).inspect_err(|_| self.service.engine.end_observation(&run.id))?;
                    }
                    answers.push(Some(Ok((*run, false))))
                }
                Err(refusal) => answers.push(Some(Err(refusal))),
            }
        }
        // A list's items are in memory only.
        let (items, mut runs): (Vec<_>, Vec<_>) = drafts.into_iter().partition(|(_, id, ..)| crate::ahead::hidden(id));
        let accepting = (runs.iter_mut())
            .map(|(_, id, spec, invocation, references)| crate::journal::Accepting {
                id,
                digest: &spec.digest,
                invocation: std::mem::take(&mut **invocation),
                objects: references,
                spec: spec.journaled.as_slice(),
            })
            .collect::<Vec<_>>();
        let mut accepted = match accepting.is_empty() {
            true => vec![],
            false => self.service.engine.accept_runs(actor, accepting, true)?,
        };
        accepted.extend(items.iter().map(|(_, id, spec, invocation, _)| self.service.engine.accept_item(actor, id, &spec.digest, (**invocation).clone())));
        runs.extend(items);
        drop(custody);
        // One whose preparation can't start holds up none of the others, and waits for its project's next opening.
        let mut failed = None;
        for ((at, _, spec, ..), accepted) in runs.into_iter().zip(accepted) {
            answers[at] = Some(match accepted {
                Ok((record, new)) => {
                    if new {
                        if let Err(error) = self.prepare_later(actor, &record.id, spec) {
                            self.service.engine.end_observation(&record.id);
                            failed.get_or_insert(error);
                        }
                    }
                    Ok((record, new))
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Err(refused("run_id_conflict", error.to_string())),
                Err(error) => Err(refused("invalid_run_id", error.to_string())),
            });
        }
        failed.map_or_else(|| Ok(answers.into_iter().map(|answer| answer.expect("each run answered")).collect()), Err)
    }

    /// New run `id` as the journal takes it, and the objects it takes custody of, under the
    /// caller's custody guard; or the run the id already names with this spec.
    fn draft(&self, actor: &str, id: &str, spec: &Spec) -> Result<Drafted, Refused> {
        if let Some(run) = self.existing(actor, id, &spec.digest)? {
            return Ok(Drafted::Held(Box::new(run)));
        }
        if !spec.input.is_object() {
            return Err(refused(
                "invalid_request",
                "the payload is a JSON object of the function's parameters",
            ));
        }
        let mut references = Vec::new();
        let unwritten = |input: &str| refused("input_unwritten", format!("input {input} was not written to this machine"));
        for input in &spec.inputs {
            match self.objects.stat(actor, &input.digest)? {
                Some(stat) if stat.length == input.length => {}
                _ => return Err(unwritten(&input.input_id)),
            }
            references.push(ObjectRef {
                sha256: input.digest.trim_start_matches("sha256:").into(),
                length: input.length,
            });
            if input.media_type != api::tree::MEDIA {
                continue;
            }
            // A tree's files were written too: each its manifest names.
            let manifest = self
                .objects
                .read(actor, &input.digest)?
                .ok_or_else(|| unwritten(&input.input_id))?;
            let files = crate::trees::parse(&manifest)
                .map_err(|e| refused("invalid_request", format!("input tree {}: {e}", input.input_id)))?;
            for (member, object) in files {
                if self
                    .objects
                    .stat(actor, &format!("sha256:{}", object.sha256))?
                    .is_none_or(|stat| stat.length != object.length)
                {
                    return Err(unwritten(&format!("{}/{member}", input.input_id)));
                }
                references.push(object);
            }
        }
        // A release's install card its controller sent, and the wheels it names (cl-1127).
        let own = match &spec.source {
            Source::Release { card, .. } => Some(card),
            _ => None,
        };
        for card in own.into_iter().chain(spec.calls.iter().map(|called| &called.card)).filter(|card| !card.is_empty()) {
            references.extend(crate::published::card_objects(&self.objects, actor, card)?);
        }
        // cr-359 / N6: refuse retired fields loudly, fold/validate aliases, and enforce staged-input
        // allowlist synchronously at admission whenever the callable's interface is already locally
        // known (installations, builtins, or sent install cards); `prepare()` enforces the same
        // check unconditionally before any executor sees the run.
        if !spec.warm && !spec.remove && spec.set.is_none() && !spec.entrypoint.is_empty() {
            if let Some(interface) = self.draft_interface(actor, spec)? {
                if let Some(entry) = api::interface::entrypoint(&interface, &spec.entrypoint) {
                    let package = match &spec.source {
                        Source::Release { package, .. } => Some(package.as_str()),
                        Source::Installation(alias) => Some(alias.as_str()),
                        Source::Models => None,
                    };
                    inputs::validate_request_inputs_with_interface(
                        Some(&interface),
                        entry,
                        package,
                        &spec.input,
                        &spec.inputs,
                    )?;
                }
            }
        }
        // A written file a warm run makes into a model (`object://sha256:<hex>/<file>`).
        for choice in &spec.models {
            // A folder is bound to one retained input tree, never an arbitrary store path.
            model_folder::input(spec, choice)?;
            let Some(hex) = choice.source.strip_prefix("object://").and_then(|rest| rest.split('/').next()) else {
                continue;
            };
            let sha256 = hex.trim_start_matches("sha256:").to_string();
            match self.objects.stat(actor, &format!("sha256:{sha256}"))? {
                Some(stat) => references.push(ObjectRef { sha256, length: stat.length }),
                None => return Err(unwritten(&choice.source)),
            }
        }
        self.objects.retain(&references)?;
        let package = match &spec.source {
            Source::Release { package, .. } => package.clone(),
            Source::Installation(alias) => alias.clone(),
            Source::Models => "models".into(),
        };
        let draft = crate::journal::Invocation {
            local_private: spec.local_private.clone(),
            package,
            generation: String::new(),
            module: String::new(),
            entrypoint: spec.entrypoint.clone(),
            // A list item's request stays in memory (cl-1123): it comes with no project's scope, and a draft is the project's.
            input: match crate::ahead::hidden(id) {
                true => serde_json::Value::Object(Default::default()),
                false => spec.input.clone(),
            },
            attention_kernel: spec.attention_kernel.clone(),
            attention_capture: spec.attention_capture.clone(),
            downloads: spec.downloads.clone(),
            project_scope: spec.project_scope.clone(),
            gpus: if spec.parent.is_empty() { 0 } else { spec.gpus },
            lane: spec.lane.clone(),
            inputs: spec.inputs.clone(),
            parent: spec.parent.clone(),
            prepares: spec.warm || spec.remove,
            background: crate::ahead::hidden(id),
            priority: spec.priority,
            ..Default::default() // root and family: stamped at acceptance
        };
        Ok(Drafted::New(Box::new(draft), references))
    }

    /// Locally available package interface at admission time (`Runs::draft`), without network I/O.
    fn draft_interface(&self, actor: &str, spec: &Spec) -> Result<Option<Value>, Refused> {
        match &spec.source {
            Source::Installation(alias) => {
                let Some(installed) = self.service.engine.installation(actor, alias)? else {
                    return Ok(None);
                };
                let Ok(view) = self.callee_view(installed, &spec.application) else {
                    return Ok(None);
                };
                Ok(serde_json::from_slice::<Value>(&view.interface).ok())
            }
            Source::Release { package, card, .. } => {
                if !card.is_empty() {
                    if let Ok(Some(bytes)) = self.sent_card(actor, card) {
                        if let Some(interface) = crate::published::card_interface(&bytes) {
                            return Ok(Some(interface));
                        }
                    }
                }
                Ok(api::builtins::find(package).map(|builtin| (*builtin.cached_descriptor().interface).clone()))
            }
            Source::Models => Ok(None),
        }
    }

    /// The GPUs `run`'s root took; 0: none, or not yet, as while the machine has yet to choose them (cl-1187): its call then takes
    /// its widest, fitted to its root's lane as it binds.
    fn root_width(&self, run: &str) -> u32 {
        let engine = &self.service.engine;
        let Ok(record) = engine.get(run) else { return 0 };
        let root = match record.invocation.root.as_str() {
            "" => record,
            root => match engine.get(root) {
                Ok(root) => root,
                Err(_) => return 0,
            },
        };
        let root_key = engine.root_key(root.root_seq());
        let open = crate::estimate::chooses(&root) && self.service.pool().is_some_and(|pool| pool.open(&root_key));
        if open { 0 } else { root.width }
    }

    /// The machine stops: what still prepares ends, and every wait on a Hub. Those runs prepare again at the next start.
    pub(crate) fn stop_preparing(&self) {
        self.service.engine.stop_preparations();
        self.publisher.machine().end();
    }

    /// Prepare accepted run `run` on a thread of its own, which ends the run unless it binds or the machine stops.
    pub(crate) fn prepare_later(self: &Arc<Self>, actor: &str, run: &str, mut spec: Spec) -> io::Result<()> {
        let vault_scope = crate::sealed_vault::current_scope();
        // The accepted record is authoritative, including inherited internal child scope.
        // A closed/unavailable private view is an error, never ordinary preparation.
        spec.local_private = crate::sealed_vault::within_optional_scope(vault_scope.clone(), || {
            self.service.engine.private_storage(run)
        })?;
        let stoppable = self.service.engine.stoppable(run);
        let (this, actor, run) = (self.clone(), actor.to_string(), run.to_string());
        let thread = std::thread::Builder::new().name(format!("prepare-{run}"));
        thread.spawn(move || crate::sealed_vault::within_optional_scope(vault_scope, || crate::private_io::within(spec.local_private.clone(), || {
            let removes = spec.remove;
            // A panic (a thread the container's task cap refused) ends the run FAILED: no
            // preparation outlives the thread that would end it.
            let prepared = std::panic::AssertUnwindSafe(|| this.prepare(&actor, &run, spec, &stoppable));
            let outcome = std::panic::catch_unwind(prepared).unwrap_or_else(|panic| {
                let text = panic.downcast_ref::<String>().cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()));
                Err(refused("preparation_failed", text.unwrap_or_else(|| "Preparing this run failed unexpectedly on the machine. Retry the run.".into())))
            });
            let ended = match outcome {
                Ok(None) => Ok(()),
                // What the machine's stop may have cut short counts for nothing. A removal reads no Hub, and removes nothing a second time.
                _ if stoppable.interrupted() && !removes => Ok(()),
                Ok(Some(result)) => this.service.engine.end_preparation(&run, Outcome::Completed(result)).map(drop),
                Err(Refused { code: crate::published::NEEDS_SIGN_IN, .. }) => this.service.engine.park(&run).or_else(|error| {
                    let why = format!("This run lacks a model, and the machine couldn't write down that it waits for it ({}). Run it again.", crate::private_io::kind(&error));
                    this.service.engine.end_preparation(&run, Outcome::Failed(Failure::machine("preparation_failed", why))).map(drop)
                }),
                Err(Refused { code, message, .. }) => {
                    let origin = if code.starts_with("invalid")
                        || code.ends_with("_absent")
                        || code == executor_api::INPUT_NOT_STAGED_CODE
                        || code == inputs::OPTION_RETIRED_CODE
                    {
                        6
                    } else {
                        3
                    };
                    let failure = Failure { status: 3, cause: 7, origin, code: code.into(), message, needs_bytes: 0 };
                    this.service.engine.end_preparation(&run, Outcome::Failed(failure)).map(drop)
                }
            };
            // A list's item that ended wants nothing more: what its list dropped for it ends too (`ahead::put`).
            let name = this.service.engine.run_name(&run);
            drop(stoppable);
            crate::ahead::ended(&this, name.sent_as());
            if let Err(error) = ended {
                crate::private_io::warning(&this.service.engine, &run, format_args!("preparation: {error}"));
            }
        })))?;
        Ok(())
    }

    /// A warm run's model choices made present when it names no entrypoint (`cozy package
    /// install`, `cozy model install`) or no code (`cozy model upload`, of a file or a run's output): a
    /// Hub checkpoint downloaded, a provider source or a written file (`object://`) made, a
    /// checkpoint this machine holds (a run's weights output, a `local/` alias) found. With a
    /// weights destination the one choice is put there: a `local/` alias held by name, or a
    /// repository at the run's TensorFS endpoint.
    /// A written file (`object://sha256:<hex>/<name>`, `cozy model upload ./model.safetensors`) as the
    /// import reads it: the signer's stored object, linked under its file's name (the name is its
    /// format to the import). None: `source` is no written file.
    fn written(&self, actor: &str, source: &str) -> Result<Option<PathBuf>, Refused> {
        let Some(rest) = source.strip_prefix("object://") else {
            return Ok(None);
        };
        let (digest, name) = rest.split_once('/').unwrap_or((rest, ""));
        let name = unescape(name);
        let unwritten = || refused("input_unwritten", format!("{source} was not written to this machine"));
        if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
            return Err(refused("invalid_request", format!("{source} names no file")));
        }
        let tmp_base = if self.service.engine.is_zero_trace()
            || self.service.engine.is_encrypted_fallback()
        {
            self.service.engine.run_data_root().join("tmp")
        } else {
            self.publisher.store().root().join("tmp")
        };
        let dir = tmp_base.join(format!("written-{}", digest.trim_start_matches("sha256:")));
        std::fs::create_dir_all(&dir)?;
        let file = dir.join(&name);
        self.objects
            .materialize_to(actor, digest, &file)?
            .ok_or_else(unwritten)?;
        Ok(Some(file))
    }

    fn warm_models(
        &self,
        actor: &str,
        id: &str,
        spec: &Spec,
        observe: &(dyn Fn(&str, u64, u64) + Sync),
        stoppable: &Stoppable,
    ) -> Result<Vec<Value>, Refused> {
        let destination = spec.weights_destination.trim_start_matches("model://");
        // A composition by reference: choice `base[:<component>,…]` is the model the one upload starts from.
        // Files it adds to the checkpoint: choice `add:<component>/<path>`, an `object://` input each.
        let (adds, models): (Vec<&stored::ModelChoice>, Vec<&stored::ModelChoice>) =
            spec.models.iter().partition(|choice| choice.parameter.starts_with(api::machine::ADD));
        let (bases, choices): (Vec<&stored::ModelChoice>, Vec<&stored::ModelChoice>) =
            models.into_iter().partition(|choice| choice.parameter.split(':').next() == Some(api::machine::BASE));
        if !destination.is_empty() && choices.len() != 1 {
            return Err(refused("invalid_request", "a weights destination takes one model"));
        }
        let base = match bases.as_slice() {
            [] => None,
            [base] if destination.is_empty() || destination.starts_with("local/") => {
                return Err(refused("invalid_request", format!("{}: a model composed on a base uploads to a Hub model", base.parameter)));
            }
            [base] => {
                let names: Vec<String> = base.parameter.split_once(':').map_or(vec![], |(_, names)| names.split(',').map(str::to_owned).collect());
                if names.iter().any(|n| n.is_empty()) {
                    return Err(refused("invalid_request", format!("{}: name components as base:<component>[,<component>…]", base.parameter)));
                }
                Some((*base, names))
            }
            _ => return Err(refused("invalid_request", "a model has one base")),
        };
        // An upload goes to the run's TensorFS endpoint: a new commit of `org/name`, in the run's
        // lane.
        let endpoint = match (destination.is_empty() || destination.starts_with("local/"), &spec.tensorfs) {
            (true, _) => None,
            (false, Some(_)) if !tensorfs::format::label(&spec.lane) =>
                return Err(refused("invalid_request", format!("an upload to {destination} names its commit's lane"))),
            (false, Some(options)) => Some(options),
            (false, None) => return Err(refused("upload_endpoint_absent",
                format!("uploading to {destination} takes the run's TensorFS endpoint (`tensorfs` options), and it carries none"))),
        };
        let publisher = &self.publisher;
        let hub = spec.hub.clone().or_else(|| self.own_hub.clone());
        let mut models = vec![];
        for choice in choices {
            // An upload of some of its components: choice `model:<component>,…`.
            let (parameter, kept) = match choice.parameter.split_once(':') {
                Some((parameter, names)) => (parameter, names.split(',').map(str::to_owned).collect::<Vec<_>>()),
                None => (choice.parameter.as_str(), vec![]),
            };
            if kept.iter().any(|name| !tensorfs::format::segment(name)) || (!kept.is_empty() && base.is_some()) {
                return Err(refused("invalid_request", format!("{}: name components as model:<component>[,<component>…], on no base", choice.parameter)));
            }
            let choice = &stored::ModelChoice { parameter: parameter.to_owned(), ..choice.clone() };
            // On a base, cut to components, or with files added, a Hub checkpoint is referenced too: its header and tree are enough.
            let structure = base.is_some() || !adds.is_empty() || !kept.is_empty();
            let Present { mut header, mut tree, mut row, folder, own_store } = self.present(actor, id, spec, choice, structure, observe, stoppable)?;
            if own_store.is_some() && destination.starts_with("local/") {
                return Err(refused("invalid_request", "a project's run's weights output stays in its project: upload it to a Hub model"));
            }
            let upload_store = folder.as_ref().map_or(own_store.as_deref().unwrap_or(publisher.store().as_ref()), |folder| &folder.store);
            self.uploads_no_local(spec, choice, upload_store, &header, tree.as_ref(), &stoppable.stop)?;
            if structure {
                current(upload_store, &header, &choice.model)?;
            }
            if !kept.is_empty() {
                if folder.is_some() {
                    return Err(refused("invalid_request", "a CozyTensors folder uploads as it is; cut a model to components"));
                }
                let read = publisher.store().read(&header).map_err(|e| e.to_string())
                    .and_then(|bytes| tensorfs::format::Header::from_cbor(&bytes).map_err(|e| e.to_string()))
                    .map_err(|e| refused("model_resolution_failed", format!("{}: {e}", header.id())))?;
                let cut = tensorfs_tools::import::base::only(&read, &kept).map_err(|e| refused("model_components_refused", e.to_string()))?;
                let bytes = cut.to_cbor().map_err(|e| refused("model_components_refused", e.to_string()))?;
                header = publisher.store().put_bytes(&bytes).map_err(|e| refused("model_components_refused", e.to_string()))?;
                let from = if choice.source.is_empty() { choice.model.clone() } else { choice.source.clone() };
                row["source_checkpoint"] = row["checkpoint"].take();
                row["checkpoint"] = json!(header.id());
                row["components"] = json!(kept.iter().map(|name| (name.clone(), from.clone())).collect::<std::collections::BTreeMap<_, _>>());
            }
            if let Some((base, names)) = &base {
                if folder.is_some() {
                    return Err(refused("invalid_request", "a CozyTensors folder uploads as it is; compose from a model"));
                }
                // Its header and tree only: what the composition keeps stays the Hub's objects.
                let on = self.present(actor, id, spec, base, true, observe, stoppable)?;
                self.uploads_no_local(spec, base, publisher.store(), &on.header, on.tree.as_ref(), &stoppable.stop)?;
                current(publisher.store(), &on.header, &base.model)?;
                let record = tensorfs_tools::import::base::Base {
                    model: base.model.clone(),
                    release: on.row["release"].as_str().unwrap_or_default().to_owned(),
                    lane: on.row["lane"].as_str().unwrap_or_default().to_owned(),
                    checkpoint: on.tree.as_ref().map(ObjectRef::id).unwrap_or_default(),
                    header: on.header.id(),
                };
                observe("composing", 0, 0);
                // A Hub checkpoint is a model already: its own data stands, and the base gives only what it
                // lacks (xs-183). A converted source's parts go into the base, under its classes, configs and files.
                let checkpoint = choice.source.is_empty() && !choice.model.is_empty() && !choice.model.starts_with("local/");
                if checkpoint && names.is_empty() {
                    let read = |object: &ObjectRef| {
                        publisher.store().read(object).map_err(|e| e.to_string())
                            .and_then(|bytes| tensorfs::format::Header::from_cbor(&bytes).map_err(|e| e.to_string()))
                            .map_err(|e| refused("model_resolution_failed", format!("{}: {e}", object.id())))
                    };
                    let text = |s: &str| tensorfs::format::Value::Str(s.to_owned());
                    let from = std::collections::BTreeMap::from([
                        ("model".to_owned(), text(&record.model)),
                        ("release".to_owned(), text(&record.release)),
                        ("lane".to_owned(), text(&record.lane)),
                        ("header".to_owned(), text(&record.header)),
                    ]);
                    let (own, theirs) = (read(&header)?, read(&on.header)?);
                    let source = row["checkpoint"].take();
                    if tensorfs_tools::family::Facts::of(&own).is_some_and(|facts| facts.lora) {
                        // A LoRA is never filled from its base: its base names the family its `adapter` record says
                        // its factors fit (xs-183), and nothing else of it changes.
                        let family = tensorfs_tools::family::family_of(&theirs).ok_or_else(|| {
                            refused("model_compose_refused", format!("{} verifies as no family, so it names none for {}", base.model, choice.model))
                        })?;
                        let adapters = tensorfs_tools::family::unrecorded_adapters(&own, &family);
                        if adapters.is_empty() {
                            observe(&format!("{} records nothing new of {family}", choice.model), 0, 0);
                        } else {
                            let complete = tensorfs_tools::family::with_adapters(&own, &adapters).map_err(|e| refused("model_compose_refused", e.to_string()))?;
                            let bytes = complete.to_cbor().map_err(|e| refused("model_compose_refused", e.to_string()))?;
                            header = publisher.store().put_bytes(&bytes).map_err(|e| refused("model_compose_refused", e.to_string()))?;
                            let shown: std::collections::BTreeMap<&String, String> =
                                adapters.iter().map(|(c, a)| (c, format!("{} {}", a.family, a.component))).collect();
                            row["adapter"] = json!(shown);
                        }
                    } else {
                        let made = tensorfs_tools::import::base::inherit(&own, &header, &theirs, from)
                            .map_err(|e| refused("model_compose_refused", format!("{} on {}: {e}", choice.model, base.model)))?;
                        match made {
                            Some((complete, took)) => {
                                let bytes = complete.to_cbor().map_err(|e| refused("model_compose_refused", e.to_string()))?;
                                header = publisher.store().put_bytes(&bytes).map_err(|e| refused("model_compose_refused", e.to_string()))?;
                                row["took"] = json!({"components": took.components, "files": took.files});
                            }
                            None => observe(&format!("{} lacks nothing of {}", choice.model, base.model), 0, 0),
                        }
                    }
                    row["base"] = on.row;
                    row["source_checkpoint"] = source;
                    row["checkpoint"] = json!(header.id());
                } else {
                    let composed = tensorfs_tools::import::base::on_base(publisher.store(), &on.header, &header, names, &record)
                        .map_err(|e| refused("model_compose_refused", e.to_string()))?;
                    row["base"] = on.row;
                    row["source_checkpoint"] = row["checkpoint"].take();
                    row["checkpoint"] = json!(composed.header.id());
                    row["components"] = json!(composed.components);
                    (header, tree) = (composed.header, on.tree);
                }
            }
            if !adds.is_empty() {
                if folder.is_some() || destination.is_empty() || destination.starts_with("local/") {
                    return Err(refused("invalid_request", "files are added to a checkpoint uploaded to a Hub model; a CozyTensors folder uploads as it is"));
                }
                let mut added = vec![];
                for add in &adds {
                    let at = add.parameter.trim_start_matches(api::machine::ADD);
                    let Some((component, path)) = at.split_once('/') else {
                        return Err(refused("model_add_invalid", format!("{at}: name it <component>/<path>")));
                    };
                    let file = self.written(actor, &add.source)?.ok_or_else(|| {
                        refused("model_add_invalid", format!("{}: an added file is one written to this machine (object://)", add.source))
                    })?;
                    let bytes = std::fs::read(file)?;
                    let object = publisher.store().put_bytes(&bytes).map_err(|e| refused("model_add_invalid", e.to_string()))?;
                    added.push((component.to_owned(), path.to_owned(), object));
                }
                let read = publisher.store().read(&header).map_err(|e| e.to_string())
                    .and_then(|bytes| tensorfs::format::Header::from_cbor(&bytes).map_err(|e| e.to_string()))
                    .map_err(|e| refused("model_resolution_failed", format!("{}: {e}", header.id())))?;
                let with = tensorfs_tools::import::base::with_assets(&read, &added)
                    .map_err(|e| refused("model_add_invalid", e.to_string()))?;
                let bytes = with.to_cbor().map_err(|e| refused("model_add_invalid", e.to_string()))?;
                header = publisher.store().put_bytes(&bytes).map_err(|e| refused("model_add_invalid", e.to_string()))?;
                row["added"] = json!(added.iter().map(|(c, p, _)| format!("{c}/{p}")).collect::<Vec<_>>());
                row["checkpoint"] = json!(header.id());
            }
            // A commit's repo files (configs, a tokenizer) go with its header: the base's, for a composition.
            let files = repo_files(upload_store, tree.as_ref())?;
            if let Some(name) = destination.strip_prefix("local/") {
                // A local alias (`cozy model install … local/name`): the model, held by name.
                // Ask `room_for` for what's linked before copying it in, as a download does.
                let room = |linked: &[ObjectRef]| self.service.room_for(id, crate::reclaim::Coming::of(publisher.store(), linked));
                crate::storage::set_local_with_room(publisher.store(), name, &header, &files, &spec.lane, Some(&room))
                    .map_err(|e| match e.kind() {
                        io::ErrorKind::StorageFull => refused("machine_disk_full", e.to_string().trim_start_matches("machine_disk_full: ")),
                        _ => refused("local_alias_refused", e.to_string()),
                    })?;
                row["published"] = json!({"destination": destination, "checkpoint": header.id(), "converged": false});
            } else if let Some(options) = endpoint {
                let stage = format!("uploading to {destination}");
                let control = tensorfs::fetch::UploadControl {
                    cancelled: &|| stoppable.stop.is_cancelled(),
                    progress: &|done, total| observe(&stage, done, total),
                    retrying: &|line| observe(&format!("{stage}: {line}"), 0, 0),
                    commit: &|| stoppable.commit(),
                };
                let uploaded = upload(options, hub.as_ref(), destination, &spec.lane, &header, &files, upload_store, &control, &stoppable.stop)
                    .map_err(|error| match stoppable.stop.is_cancelled() {
                        true => refused(crate::published::CANCELED, "the upload was canceled before its commit; admitted objects remain available"),
                        false => error,
                    })?;
                row["published"] = json!({"destination": destination, "commit": uploaded.checkpoint.id(), "lane": spec.lane,
                    "checkpoint": uploaded.header.id(), "converged": uploaded.converged,
                    "sent": {"objects": uploaded.sent, "bytes": uploaded.bytes}});
            }
            models.push(row);
        }
        Ok(models)
    }

    /// Refuses another caller's upload of what `choice` came to, `header` and the commit `tree` (`sends_no_local`). What a source made
    /// is that caller's own where the source serves it to them, and so is a folder they sent.
    fn uploads_no_local(
        &self, spec: &Spec, choice: &stored::ModelChoice, store: &tensorfs::store::Store, header: &ObjectRef, tree: Option<&ObjectRef>, stop: &Stop,
    ) -> Result<(), Refused> {
        match choice.source.is_empty() {
            true => self.sends_no_local(spec, store, std::iter::once(header).chain(tree)),
            false => self.serves(spec, [&choice.source], stop),
        }
    }

    /// Refuses another caller's upload made from a source that doesn't serve it to them: this machine may hold it as its owner's import.
    fn serves<'a>(&self, spec: &Spec, sources: impl IntoIterator<Item = &'a String>, stop: &Stop) -> Result<(), Refused> {
        if spec.by_owner || spec.weights_destination.is_empty() {
            return Ok(());
        }
        let sources: BTreeSet<&String> = sources.into_iter().collect();
        sources.into_iter().try_for_each(|source| crate::published::served(source, &spec.providers, stop).map_err(|(code, message)| refused(code, message)))
    }

    /// Refuses another caller's run that uploads what it makes of the owner's weights: the output keeps each weight it didn't
    /// change as it was. It asks what the run's models came to, however each was named: by hash, by a Hub, by a slot's default,
    /// or in an adapter view. What was `imported` from the sources it names is its caller's own, where they serve it to them.
    fn reads_no_local(&self, spec: &Spec, plan: &Plan, imported: &crate::published::Imported, stop: &Stop) -> Result<(), Refused> {
        if spec.by_owner || spec.weights_destination.is_empty() {
            return Ok(());
        }
        self.serves(spec, imported.values(), stop)?;
        let store = self.publisher.store();
        let mut ids: Vec<String> = plan.sources.iter().map(|source| source.manifest.clone()).collect();
        for slot in &plan.slots {
            match &slot.view {
                Some(recipe) => ids.extend(recipe.parts()),
                None => ids.push(slot.binding.snapshot.clone()),
            }
        }
        let (mut seen, mut read) = (BTreeSet::new(), vec![]);
        while let Some(id) = ids.pop() {
            if imported.contains_key(&id) || !seen.insert(id.clone()) {
                continue;
            }
            match crate::storage::view(&id) {
                Some(view) => ids.extend(view.recipe.parts()),
                None => read.push(crate::storage::held(store, &id).map_err(|error| {
                    tracing::warn!("reading what a run's models are made of: {error}");
                    refused("model_store", "this machine couldn't read its models")
                })?),
            }
        }
        self.sends_no_local(spec, store, &read)
    }

    /// Refuses another caller's upload when anything that `roots` hold is weights of a `local/` model of this machine's owner,
    /// whatever name or hash the request gave and wherever the documents list them.
    fn sends_no_local<'a>(
        &self, spec: &Spec, store: &tensorfs::store::Store, roots: impl IntoIterator<Item = &'a ObjectRef>,
    ) -> Result<(), Refused> {
        if spec.by_owner || spec.weights_destination.is_empty() {
            return Ok(());
        }
        let mut roots = roots.into_iter().peekable();
        if roots.peek().is_none() {
            return Ok(());
        }
        let mut sends_local = || -> io::Result<bool> {
            let local = crate::storage::local_objects(self.publisher.store())?;
            for root in roots.by_ref() {
                let sent = store.closure(root).map_err(crate::storage::io_error)?;
                if sent.iter().any(|object| local.contains(&object.sha256)) {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        match sends_local() {
            Ok(false) => Ok(()),
            Ok(true) => Err(refused("local_model_owner_only", "this checkpoint holds weights of one of this machine's local/ models, which only its owner may upload")),
            Err(error) => {
                tracing::warn!("reading what an upload would send: {error}");
                Err(refused("model_store", "this machine couldn't read its models"))
            }
        }
    }

    /// One warm choice made present: a Hub checkpoint downloaded (its header and tree alone when
    /// `structure`: a composition's base and a Hub source on it), a provider source or a written file (`object://`)
    /// made, a checkpoint this machine holds (a run's weights output, a `local/` alias) found, or
    /// a CozyTensors folder admitted. Its header, the commit that names it when one does, and its
    /// result row.
    #[allow(clippy::too_many_arguments)]
    fn present(
        &self,
        actor: &str,
        id: &str,
        spec: &Spec,
        choice: &stored::ModelChoice,
        structure: bool,
        observe: &(dyn Fn(&str, u64, u64) + Sync),
        stoppable: &Stoppable,
    ) -> Result<Present, Refused> {
        let stop = Some(&stoppable.stop);
        let destination = spec.weights_destination.trim_start_matches("model://");
        let publisher = &self.publisher;
        let caller = self.service.engine.run_name(id);
        let hub = spec.hub.clone().or_else(|| self.own_hub.clone());
        let hub_access = || {
            hub.as_ref().ok_or_else(|| {
                refused("hub_access_absent", "This run uses the Hub, and the computer that sent it isn't signed in. Sign in to the Hub there, then run it again.")
            })
        };
        let folder = model_folder::prepare(self, actor, spec, choice, stoppable)?;
        let mut own_store = None;
        // Each model's header, and the tree that names it when one does.
        let (header, tree, row) = if let Some(folder) = &folder {
            let row = json!({"parameter": choice.parameter, "source": choice.source, "tree": folder.tree.id()});
            (folder.header.clone(), Some(folder.tree.clone()), row)
        } else if !choice.source.is_empty() {
            let written = self.written(actor, &choice.source)?;
            let source = match &written {
                Some(file) => crate::published::ModelSource::Written { file, object: &choice.source },
                None => crate::published::ModelSource::Named(&choice.source),
            };
            let import = crate::activity::Import::new(&choice.source, caller.sent_as());
            let made = publisher.make_source(source, choice, &spec.providers, &self.service.engine, &stoppable.stop, &|stage, done, total| {
                // Said before the model is downloaded, so that who reads it can still stop.
                if let Some(warning) = stage.strip_prefix("warning: ") {
                    if let Err(error) = self.service.engine.append_warning(id, warning) {
                        crate::private_io::warning(&self.service.engine, id, format_args!("{warning} ({error})"));
                    }
                    return;
                }
                import.moved(stage, done, total);
                observe(stage, done, total)
            })?;
            drop(import);
            let row = json!({"parameter": choice.parameter, "source": choice.source,
                "resolved": made.resolved, "profiles": made.profiles, "format": made.format,
                "triggers": made.trigger, "repository": made.model, "checkpoint": made.header.id()});
            let tree = crate::storage::local(publisher.store(), &made.model)?.map(|local| local.tree);
            (made.header, tree, row)
        } else if let (Some(name), None) = (choice.model.strip_prefix("local/"), &choice.manifest) {
            // A local alias: the model this machine's store holds under that name.
            let local = crate::storage::local(publisher.store(), &choice.model)
                .map_err(|e| refused("checkpoint_absent", e.to_string()))?
                .filter(|local| publisher.store().holds(&local.header))
                .ok_or_else(|| refused("checkpoint_absent", format!("This machine doesn't have the model local/{name}. Download it to this machine as local/{name} first.")))?;
            let row = json!({"parameter": choice.parameter,
                "repository": choice.model, "checkpoint": local.header.id()});
            (local.header, Some(local.tree), row)
        } else if choice.model.is_empty() {
            // A checkpoint this machine already holds (a run's output), by its header.
            let header = choice.manifest.as_ref().ok_or_else(|| {
                refused("invalid_request", format!("model choice {:?} names no model", choice.parameter))
            })?;
            let sha256 = tensorfs::sha256::hex(&header.digest);
            let held = crate::storage::held(publisher.store(), &sha256)
                .map_err(|_| refused("checkpoint_absent", format!("This machine doesn't have the model sha256:{sha256}. Run what made it on this machine, or choose a model from the Hub.")))?;
            publisher.held_for(&self.service, hub_access().ok(), &held, self.order(id, spec, 0), caller.sent_as()).map_err(|(code, message)| refused(code, message))?;
            let row = json!({"parameter": choice.parameter, "checkpoint": format!("sha256:{sha256}")});
            (held, None, row)
        } else if let Some(named) = if destination.is_empty() { None } else { self.held_named(id, choice, &mut own_store)? } {
            // A Hub commit held here is the request's to publish only as the Hub serves it to its account.
            let named = match named.tree.is_some() && !named.model.starts_with("local/") {
                true => publisher.checkpoint(&self.service, hub_access()?, named, self.order(id, spec, 0), caller.sent_as()).map_err(|(code, message)| refused(code, message))?,
                false => named,
            };
            let header = named.header().map_err(|(code, message)| refused(code, message))?.clone();
            let row = json!({"parameter": choice.parameter, "repository": named.model,
                "lane": named.lane, "tree": named.tree.as_ref().map(ObjectRef::id), "checkpoint": header.id()});
            (header, named.tree, row)
        } else {
            // A Hub commit by name, or by hash; no lane is the Hub's pick for this machine's
            // hardware.
            let named = crate::published::choose(choice, &choice.parameter)
                .map_err(|(code, message)| refused(code, message))?;
            let hardware = self.service.gpu().map(|gpu| gpu.hardware(gpu.width() as u32)).unwrap_or_default();
            let (stage, saving) = (format!("downloading {}", choice.model), format!("saving {}", choice.model));
            // The machine's download of it, which its run waits on and says so, never its bytes (cl-1205), opened once bytes of it are
            // absent: one all here is no download (Paul, 11-17: "when the weights are already resident, it'll do something like
            // 'downloading weights... installing...' but those are just phases it's skipping").
            let engine = &self.service.engine;
            let waits: std::sync::Mutex<std::collections::BTreeMap<String, crate::activity::Waiting>> = std::sync::Mutex::default();
            let room = |coming| self.service.room_for(id, coming);
            let warn = |warning: &str| {
                if let Err(error) = engine.append_warning(id, warning) {
                    crate::private_io::warning(engine, id, format_args!("{warning} ({error})"));
                }
            };
            let source = hub_access()?;
            // The Hub's grant of the run's reads, waited for as it shows: each attempt it doesn't answer (cl-1189).
            if let Some(capability) = &source.capability {
                capability.granted(&stoppable.stop, &|said| observe(&said, 0, 0));
            }
            let downloaded = publisher.download(&self.service, source, named, &hardware, structure, self.order(id, spec, 0), stop, &room, &warn, &|done, total| {
                // Every byte is here (a total this small is still only the header's): what is left is the disk's,
                // and a slow one has held a run at 100% for over a minute with no word (tfs-143).
                let now = if total >= 1 << 20 && done >= total { &saving } else { &stage };
                let mut waits = waits.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if waits.is_empty() && done < total {
                    waits.insert(choice.model.clone(), crate::activity::wait(crate::activity::Kind::Download, &choice.model, engine.run_name(id).sent_as()));
                }
                if waits.is_empty() {
                    return;
                }
                waits.values().for_each(|wait| wait.moved(now, done, total));
                if let Err(error) = engine.observe_waits(id, crate::access::waits_of(&waits, total.saturating_sub(done))) {
                    crate::private_io::failed(engine, id, "what it waits on", &error);
                }
            });
            if let Err(error) = engine.observe_waits(id, None) {
                crate::private_io::failed(engine, id, "what it waits on", &error);
            }
            drop(waits);
            let (named, landed) = downloaded?;
            for reason in &named.reasons {
                warn(&format!("{}: {reason}", named.model));
            }
            let header = named.header().map_err(|(code, message)| refused(code, message))?.clone();
            let read = publisher.store().read(&header).map_err(|e| e.to_string())
                .and_then(|bytes| tensorfs::format::Header::from_cbor(&bytes).map_err(|e| e.to_string()))
                .map_err(|e| refused("model_resolution_failed", e))?;
            let profile = crate::precision::Profile::of(&read);
            let tree = named.tree.as_ref().map(ObjectRef::id);
            let row = json!({"parameter": choice.parameter, "repository": named.model,
                "release": named.release, "lane": named.lane, "precision": profile.family, "tree": tree,
                "checkpoint": header.id(), "bytes": {"hub": landed.origin, "volume": landed.volume, "local": landed.local}});
            (header, named.tree, row)
        };
        Ok(Present { header, tree, row, folder, own_store })
    }

    /// A commit held here for an upload (`held_tree`): in the machine's store, else in run `id`'s own, which is then `own_store`.
    fn held_named(&self, id: &str, choice: &stored::ModelChoice, own_store: &mut Option<Arc<crate::storage::Store>>)
        -> Result<Option<crate::published::Named>, Refused> {
        let machine = held_tree(self.publisher.store(), choice);
        if matches!(machine, Ok(Some(_))) {
            return machine;
        }
        let own = self.service.engine.store_for(id).map_err(|e| refused("checkpoint_absent", e.to_string()))?;
        if own.root() == self.publisher.store().root() {
            return machine;
        }
        let named = held_tree(&own, choice)?;
        if named.is_some() {
            *own_store = Some(own);
        }
        Ok(named)
    }
    /// Each picture that run `id` reads as `spec`, its megapixels, by its file's header.
    fn pictures(&self, id: &str, spec: &Spec) -> needs::Pictures {
        use std::io::Read as _;
        const HEADER: u64 = 1 << 20;
        let bare = |digest: &str| digest.trim_start_matches("sha256:").to_owned();
        needs::pictures(&spec.input, &|digest| {
            let file = spec.inputs.iter().find(|file| bare(&file.digest) == bare(digest) && file.media_type.starts_with("image/"))?;
            let object = tensorfs::format::ObjectRef { sha256: bare(digest), length: file.length };
            let mut head = vec![];
            self.service.engine.open_run_part(Some(id), &object).ok()?.take(HEADER).read_to_end(&mut head).ok()?;
            let picture = strassen_media::image::probe_bytes(&head)?;
            Some((picture.width.into(), picture.height.into()))
        })
    }

    /// A warning of run `id` by its `code`, which its controller keeps among the run's warnings (`cozy run watch --once`): on its root
    /// run's log, a call's led by its function, as `Engine::append_warning` says one.
    fn warn(&self, id: &str, code: &str, text: &str) {
        let engine = &self.service.engine;
        let said = engine.get(id).and_then(|record| match record.invocation.root.as_str() {
            "" => engine.append_coded_warning(id, code, text),
            root => engine.append_coded_warning(root, code, &format!("{}: {text}", record.invocation.entrypoint)),
        });
        if let Err(error) = said {
            crate::private_io::warning(engine, id, format_args!("{text} ({error})"));
        }
    }

    /// What run `id` reads of the models its call waits on (`selected`), as its function's (cl-967); none for a private one. Under
    /// each name a quote looks the function up by: as its sender names it, which is all a machine that hasn't installed its package
    /// knows; and, once `installation` holds it, as its runs here are timed (`estimate::functions`: its distribution's name, which
    /// its sender's `_/name` never was, so a quote of an installed function found no reads and counted a half-held checkpoint's
    /// absent bytes for the slot's, cl-1104).
    fn record_reads(&self, id: &str, installation: Option<&Installation>, selected: &[(String, Vec<String>)]) {
        let Ok(record) = self.service.engine.get(id) else { return };
        let caller = record.submission.as_ref().map(|sent| sent.request_id.as_str()).unwrap_or_default();
        if record.invocation.local_private.is_some() || self.service.engine.lists.unwritten(caller) {
            return;
        }
        let sent = crate::journal::function_key(&record.invocation.package, &record.invocation.entrypoint);
        let entrypoint = std::slice::from_ref(&record.invocation.entrypoint);
        let timed = installation.and_then(|installation| crate::estimate::functions(&self.service, installation, entrypoint).pop()).map(|held| held.timed_as);
        let before = self.service.engine.function_reads().unwrap_or_default();
        // A run's are to be in the journal, though an item noted the same.
        let written = (!crate::ahead::hidden(caller)).then(|| self.service.engine.read_journal(|journal| journal.function_reads()).unwrap_or_default());
        for function in timed.into_iter().filter(|timed| *timed != sent).chain([sent.clone()]) {
            // Each checkpoint's components with those its function's runs here read of it before (cl-1104): another box of the
            // function may read other parts of it (one slot a fine-tune's transformer, another the base's VAE).
            let merged: Vec<(String, Vec<String>)> = (selected.iter())
                .map(|(header, components)| {
                    let read = before.iter().find(|(held, read)| *held == function && read.checkpoint == *header);
                    let mut all: Vec<String> = read.map(|(_, read)| read.components.clone()).unwrap_or_default();
                    all.extend(components.iter().filter(|component| !all.contains(component)).cloned().collect::<Vec<_>>());
                    (header.clone(), all)
                })
                .collect();
            let reads = crate::access::reads(&self.service.engine.store, &merged);
            // What it read the run before is no write (cl-1172): a warm repeat's journal waits on no flush for it.
            let known = |read: &crate::journal::FunctionRead| written.as_ref().unwrap_or(&before).iter().any(|(held, was)| *held == function && was == read);
            if reads.iter().all(known) {
                continue;
            }
            if let Err(error) = self.service.engine.record_reads(caller, &function, &reads) {
                crate::private_io::failed(&self.service.engine, id, "what it reads", &error);
            }
        }
    }

    /// Refuses a video run before its models load when the ffmpeg its model process would start doesn't work, or there is none: it would
    /// fail once the GPU had done all its work. Waits for one Calcifer is fetching, unless stopped.
    fn writes_video(&self, stop: &Stop) -> Result<(), Refused> {
        let Some(path) = self.service.pool().and_then(|pool| pool.process_path()) else { return Ok(()) };
        let runtime = tensorfs::fetch::runtime().map_err(|error| refused("preparation_failed", error.to_string()))?;
        match runtime.block_on(stop.unless(api::tools::starts_ffmpeg(path.clone()))) {
            Some(true) => return Ok(()),
            Some(false) => (),
            None => return Err(refused(crate::published::CANCELED, "The run was canceled while it was getting ready.")),
        }
        let anywhere = [path, api::tools::path()].concat();
        Err(refused("ffmpeg_missing", match platform::tools::working_ffmpeg(&anywhere) {
            Some(_) => "Cozy can use this machine's ffmpeg only once it restarts. Run `cozy restart` on it, then try again.",
            None => "This machine has no ffmpeg that can write the video. Run `cozy doctor --fix` on it, then try again.",
        }))
    }

    /// The run's code and models made ready: Ok(None) once it is dispatchable, Ok(Some) for a
    /// warm run's result.
    fn prepare(self: &Arc<Self>, actor: &str, id: &str, mut spec: Spec, stoppable: &Stoppable) -> Result<Option<ResultRecord>, Refused> {
        let engine = self.service.engine.clone();
        let run = id.to_string();
        // Byte counts arrive per chunk: a new stage and a finished count show at once, bytes at
        // most 4 times a second.
        let last = std::sync::Mutex::new((String::new(), std::time::Instant::now()));
        let observe = Arc::new(move |stage: &str, done: u64, total: u64| {
            let mut last = last.lock().unwrap();
            if last.0 == stage && last.1.elapsed() < std::time::Duration::from_millis(250) && (total == 0 || done < total) {
                return;
            }
            *last = (stage.to_string(), std::time::Instant::now());
            let detail = json!({"stage": stage, "bytes_done": done, "bytes_total": total});
            let _ = engine.observe_progress(&run, 0, detail.to_string());
        });
        observe("preparing", 0, 0);
        let warm_result = |installed: Value, models: Vec<Value>| -> Result<Option<ResultRecord>, Refused> {
            let mut value = installed;
            value["models"] = Value::Array(models);
            Ok(Some(ResultRecord {
                value,
                artifacts: vec![],
                asset_bindings: vec![],
                adjustments: vec![],
            }))
        };
        if spec.remove {
            return self.remove(actor, &spec).map(Some);
        }
        if let Some(items) = &spec.set {
            return self.warm_set(actor, id, &spec, items, &observe, stoppable);
        }
        if let Source::Models = spec.source {
            let models = self.warm_models(actor, id, &spec, &*observe, stoppable)?;
            return warm_result(json!({}), models);
        }
        if self.service.engine.files_may_leave() {
            return Err(refused("machine_swaps", api::output_capacity::SWAPS));
        }
        if self.service.engine.files_in_memory() && self.service.engine.memory_root().is_none() {
            return Err(refused("machine_memory_small", api::output_capacity::NO_ROOM));
        }
        // A warm run naming no entrypoint installs its code, then makes its choices present.
        let install_only = spec.warm && spec.entrypoint.is_empty();
        let hub = spec.hub.clone().or_else(|| self.own_hub.clone());
        // What the package itself won't do is said before its weights are lined up (cr-760).
        let takes_it = |package: &str| match refused_by_its_package(package, &spec.entrypoint, &spec.attention_kernel, &spec.input, &spec.inputs) {
            Some(why) if !spec.warm => Err(refused("invalid_request", why)),
            _ => Ok(()),
        };
        if let Source::Release { package, .. } = &spec.source {
            takes_it(package)?;
        }
        // Its weights come at its place in the download line while its code installs (cl-966).
        let planning = std::time::Instant::now();
        let mut early = self.early(actor, id, &spec, hub.clone(), &stoppable.stop);
        let caller = self.service.engine.run_name(id);
        if early.is_some() {
            crate::ahead::lined(self, caller.sent_as());
        }
        let held = match &spec.source {
            Source::Release { .. } | Source::Models => None,
            Source::Installation(alias) => Some(
                self.service
                    .engine
                    .installation(actor, alias)?
                    .ok_or_else(|| {
                        refused(
                            "installation_absent",
                            "this machine holds no such installation for this signer",
                        )
                    })?,
            ),
        };
        let held = match held {
            Some(installed) => Some(self.callee_view(installed, &spec.application)?),
            None => None,
        };
        if let Some(installed) = &held {
            takes_it(&installed.package)?;
        }
        let installed_ms = planning.elapsed().as_millis();
        let release = match &spec.source {
            Source::Release { package, release, digest, card } => Some((package.clone(), release.clone(), digest.clone(), card.clone())),
            _ => None,
        };
        // Only the installed interface says which child slots a native entrypoint runs itself: `grants` scopes them.
        let choices = if install_only { &[][..] } else { &spec.models };
        // Its plan's models are held from their resolution (`Prepared::{held,holds}`) until its call's fetch holds them (tfs-302).
        let crate::published::Prepared { installation, plan, warnings: precision, imported, held: resolved, holds: prepared_holds } = self.resolve(
            actor,
            id,
            held,
            release,
            hub.clone(),
            &self.asker(id, &spec),
            &spec.entrypoint,
            choices,
            &spec.lane,
            asked(&spec),
            Some(Box::new({
                let observe = observe.clone();
                move |stage: &str, done: u64, total: u64| observe(stage, done, total)
            })),
            Some(&stoppable.stop),
        )?;
        if let Some(plan) = &plan {
            self.reads_no_local(&spec, plan, &imported, &stoppable.stop)?;
        }
        let interface: Value = serde_json::from_slice(&installation.interface)
            .map_err(|_| refused("package_interface_invalid", "The cached package metadata on this machine is corrupted. Retry the run to refresh it."))?;
        let declared = api::interface::entrypoint(&interface, &spec.entrypoint);
        if declared.is_none() && !install_only {
            return Err(refused(
                "invalid_entrypoint",
                format!("{} has no function called {:?}.", installation.package, spec.entrypoint),
            ));
        }
        let generation = self.service.catalog.resolve(&installation.generation)?;
        if !spec.warm {
            if let Some(entry) = declared {
                verify_resolved_schema_hash(
                    &installation.package,
                    &spec.entrypoint,
                    entry,
                    generation.record.native_executor.as_ref(),
                    spec.expected_schema_hash.as_deref(),
                )?;
                inputs::validate_and_normalize_request_with_interface(
                    Some(&interface),
                    entry,
                    Some(&installation.package),
                    &mut spec.input,
                    &spec.inputs,
                )?;
                let files = self.service.engine.files_size(id, entry, &spec.input, &spec.inputs)?;
                if let Some(pool) = self.service.pool().filter(|_| files > 0) {
                    pool.fits_in_memory(files).map_err(|why| refused("machine_memory_small", why))?;
                }
            }
        }
        // A plugin may write its video's bytes itself; a model of Cozy's that it calls is a run of its own.
        if !spec.warm && api::builtins::is_builtin(&installation.package) && declared.is_some_and(api::interface::makes_video) {
            self.writes_video(&stoppable.stop)?;
        }
        let admitted = needs::Admitted::of(&interface);
        for fault in admitted.faults() {
            crate::private_io::warning(&self.service.engine, id, format_args!("{}/{}: its rule for {} can't be read, so it is taken as unruled: {}",
                installation.package, fault.function, fault.slot, fault.reason));
        }
        // What its function's rules say this request needs of its models and of the functions it calls (cl-1103), and what it wants
        // of them by slot: its caller's walk of those rules, or the same walk here.
        let ruled = ruled(&admitted, &spec.entrypoint, asked(&spec));
        for (name, why) in &ruled.unanswered {
            self.warn(id, "needs_rule_unanswered", &format!("{name}: its needs rule gives no answer for this request ({why}), so it is fetched as if it had none."));
        }
        // Its size by its function's own variables (cl-1286): what its time here is kept under. One that gives none is left out, said once.
        if !spec.warm && api::interface::entrypoint(&interface, &spec.entrypoint).is_some() {
            let mut cost = admitted.cost(&spec.entrypoint, &spec.input, &needs::Pictures::new());
            if cost.unmeasured() {
                cost = admitted.cost(&spec.entrypoint, &spec.input, &self.pictures(id, &spec));
            }
            if let Some(fault) = cost.faults.first() {
                self.warn(id, "estimate_invalid", &format!("its estimate can't be read ({fault}), so it is sized and timed as if it declared none."));
            }
            // A picture whose header says no size (AVIF, HEIC) is no fault of the package.
            for (name, why) in cost.size_unanswered.iter().filter(|_| !cost.unmeasured()) {
                self.warn(id, "size_unanswered", &format!("its size variable {name} gives no value for this request ({why}), so its time leaves it out."));
            }
            if cost.sized() {
                if let Err(error) = self.service.engine.size(id, cost.size) {
                    crate::private_io::failed(&self.service.engine, id, "its size", &error);
                }
            }
        }
        let wants = needs::wants(&interface, &[], &spec.entrypoint, &ruled);
        // A list item's plan, said in numbers (cl-1123).
        if crate::ahead::hidden(caller.sent_as()) {
            tracing::info!(run = %id,
                "its request ({} fields); its rules hold for {} models, not for {}, give no answer for {}; it needs {}, with {} LoRAs; planned in {} ms, its code ready in {installed_ms} ms",
                spec.input.as_object().map_or(0, |input| input.len()), ruled.needed.len(), ruled.unneeded.len(), ruled.unanswered.len(), wants.needed.len(),
                spec.models.iter().map(|choice| choice.adapters.len()).sum::<usize>(), planning.elapsed().as_millis()
            );
        }
        // What a root call reads, for its function's next quote on any machine (cl-967).
        if let (false, true, Some(plan)) = (spec.warm, spec.parent.is_empty(), &plan) {
            self.record_reads(id, Some(&installation), &plan.needs(&wants).needed);
        }
        // A call reads them: no longer what only a guess brought (cl-1104).
        if let (false, Some(plan)) = (spec.warm, &plan) {
            crate::ahead::brought(self.publisher.store(), &plan.needs(&wants).needed, false);
        }
        // A call's weights come from here on, in the Start pass's order, until its executor
        // asks for them itself; its import-only parent starts now unless it already did. A
        // child's are a started run's, ahead of every queued run's (cl-804).
        let (mut ahead, mut calls) = (None, None);
        if let (false, Some(pool)) = (spec.warm, self.service.pool()) {
            ahead = plan.as_ref().map(|plan| {
                let order = self.service.engine.get(id).map_or(u64::MAX, |record| match record.invocation.parent.is_empty() {
                    true => record.root_seq(),
                    false => call_order(&record),
                });
                let fetch = crate::access::Fetch::new(self.publisher.machine().clone(), hub.clone(), order);
                let room = |coming| self.service.room_for(id, coming);
                // What came before its install comes on until its executor asks; else its extras come now, behind every run's
                // needs, while they fit on the disk beside them (Paul, 11-12: never waited on).
                let before = early.take();
                let free = crate::reclaim::for_models(self.publisher.store()).map_or(0, |disk| disk.free());
                let guess: &dyn Fn(u32) -> u64 = &|rank| self.order_guess(id, rank);
                let extras = match before {
                    Some(_) => None,
                    None => Some((guess, free)),
                };
                match fetch.ahead(&plan.needs(&wants), !pool.loaded(plan), &self.service.engine, &room, extras) {
                    Ok((account, held_back)) => {
                        for note in &held_back {
                            crate::private_io::warning(&self.service.engine, id, format_args!("{note}"));
                        }
                        self.account(id, account);
                        if let Some(before) = &before {
                            fetch.carries(before);
                        }
                        crate::access::meter(self.service.engine.clone(), id.to_string(), &fetch)
                    }
                    Err(error) => crate::private_io::warning(&self.service.engine, id, format_args!("weights early fetch: {error}")),
                }
                if before.is_some() {
                    fetch.replaces(before);
                }
                fetch.hold(resolved);
                fetch.hold_pins(prepared_holds);
                fetch
            });
            // The weights of the functions a root calls come while it starts and imports (cl-905), if not already.
            let internal = match spec.parent.is_empty() {
                true => internal_models(&installation, &spec.entrypoint, &ruled.unneeded).unwrap_or_default(),
                false => vec![],
            };
            if !internal.is_empty() {
                let fetch = match early.take() {
                    Some(before) if !internal.iter().any(|function| function.contains('/')) => before,
                    before => {
                        let fetch = self.fetch_internal(id, &installation, hub.clone(), &spec, plan.as_ref());
                        // It goes on until the call ends, unlisted: this fetch lists what the run waits on.
                        if let Some(before) = &before {
                            before.unlist();
                        }
                        fetch.replaces(before);
                        fetch
                    }
                };
                // One with weights of its own keeps them under `ahead`, which its call waits on (cl-1281).
                match plan.is_some() {
                    true => calls = Some(fetch),
                    false => ahead = Some(fetch),
                }
            }
            // A call wants what it reads now: its caller's guesses at it end, and their room is free.
            let parent_key = self.service.engine.run_key(&spec.parent);
            let caller = self.contexts.lock().unwrap().get(&parent_key).and_then(|context| context.calls.clone().or_else(|| context.guessing.as_ref()?.upgrade()));
            if let Some(guesses) = caller {
                guesses.drop_guessed();
                guesses.unlist();
            }
        }
        for warning in precision {
            if let Err(error) = self.service.engine.append_warning(id, &warning) {
                crate::private_io::warning(&self.service.engine, id, format_args!("{warning} ({error})"));
            }
        }
        if spec.parent.is_empty() {
            if let Some(entry) = declared {
                public_root(entry)?;
            }
        }
        // A choice for another callable goes to the call that names it: a slot this package
        // declares. One naming none is a warning.
        for choice in spec.models.iter().filter(|c| {
            !install_only && !declared.is_some_and(|entry| crate::published::names_root(&installation.package, entry, c))
        }) {
            let declared = addressed(&choice.parameter, &installation.package, &interface).is_some();
            if !declared {
                let warning = format!(
                    "The model choice {:?} doesn't match a model slot of this function or the packages it calls, so Cozy ignored it.",
                    choice.parameter
                );
                if let Err(error) = self.service.engine.append_warning(id, &warning) {
                    crate::private_io::warning(&self.service.engine, id, format_args!("{warning} ({error})"));
                }
            }
        }
        if spec.warm {
            let models = match install_only {
                true => self.warm_models(actor, id, &spec, &*observe, stoppable)?,
                false => vec![],
            };
            // A function's warm run (a project's fetch ahead) ends holding what it reads: what its calls read up front, or what all
            // an orchestrator's internal functions do (sure to be read), only if that fits, at its place in the machine's download line;
            // then each internal function's own, behind every sure need, while it fits beside what comes first. Which one an
            // orchestrator calls only it knows (H3's shot takes one transformer with references and another without): a wrong guess
            // costs bytes, never room, as nothing is evicted for it. An on-demand model comes when a stage reads it (cl-804).
            let reads = match &plan {
                _ if install_only => crate::access::Needs::default(),
                Some(plan) if wants.functions().iter().all(|function| *function == spec.entrypoint) => plan.needs(&wants),
                own => {
                    let observer: Report = observe.clone();
                    let chosen = (spec.models.as_slice(), spec.lane.as_str());
                    self.needs(id, &installation, hub.clone(), &self.asker(id, &spec), (&spec.entrypoint, asked(&spec)), &wants, chosen, own.as_ref(), Some(&observer), Some(&stoppable.stop))?
                }
            };
            let mut moved = tensorfs::fetch::Landed::default();
            if !reads.needed.is_empty() || !reads.extras.is_empty() {
                let fits = |coming: crate::reclaim::Coming| self.fits(id, &coming);
                let (sure, guess) = (|rank| self.order(id, &spec, rank), |rank| self.order_guess(id, rank));
                // A caller's guess (cl-1104): what nothing of was here is its own to bring, the first to go on a short disk, and
                // its download ends for a run's need that has to make room.
                let guessed = crate::ahead::guess(caller.sent_as()).then(|| {
                    if !crate::ahead::only_held(self.publisher.store(), caller.sent_as()) {
                        crate::ahead::brought(self.publisher.store(), &all_of(&reads), true);
                    }
                    crate::ahead::needs(self.publisher.store(), caller.sent_as(), &reads.needed);
                    self.record_reads(id, Some(&installation), &reads.needed);
                    crate::ahead::downloading(&stoppable.stop)
                });
                let downloaded = self.download(hub.clone(), &reads, (&sure, &guess), fits, stoppable, id, &|| crate::ahead::lined(self, caller.sent_as()));
                // Ended, it holds nothing more before the need that ended it looks (`ahead::make_way`).
                if downloaded.is_err() {
                    drop(early.take());
                }
                drop(guessed);
                moved = downloaded?;
            }
            // A predicted request's weights are here: its machine loads it as its call would, once a GPU is idle (cl-1123), the
            // on-demand models its rules say its request reads built ahead too.
            if let (true, Some(plan), Some(pool)) = (crate::ahead::hidden(caller.sent_as()), plan, self.service.pool()) {
                let build = (plan.slots.iter())
                    .filter(|slot| slot.on_demand && wants.needed.contains(&slot.binding.model_binding_path))
                    .map(|slot| slot.binding.model_parameter_name.clone())
                    .collect();
                match generation.application(&spec.application) {
                    Ok(held) => pool.predict(&self.service.engine, crate::gpu_service::Predicted {
                        caller: caller.clone(),
                        actor: actor.to_owned(),
                        project: spec.local_private.as_ref().map(|scope| scope.project_id.clone()),
                        held,
                        plan,
                        build,
                    }),
                    Err(error) => tracing::warn!(run = %caller, "it won't load ahead: {error}"),
                }
            }
            // The installed release, its interface and the installation a call may name, in the
            // warm run's result.
            let installed = json!({"package": installation.package, "release": installation.release,
                "installation": installation.alias, "interface": interface,
                "bytes": {"hub": moved.origin, "volume": moved.volume, "local": moved.local}});
            return warm_result(installed, models);
        }
        let entry = declared.expect("checked above");
        // Root runs always use automatic GPU scheduling (`0`): `spec.gpus` is provisioning-only
        // (`--on new:<sku> --gpus N`). Child runs inherit their root's bound GPU lane width.
        let runtime_gpus = if spec.parent.is_empty() { 0 } else { spec.gpus };
        let degree = match (&plan, self.service.pool()) {
            (Some(plan), _) => plan.degree,
            (None, Some(pool)) => pool.degree_for(entry, Some(&generation.record), runtime_gpus),
            (None, None) => 0,
        };
        let widths = match self.service.pool() {
            Some(pool) if spec.parent.is_empty() => pool.widths(entry, &generation.record, 0),
            _ => vec![],
        };
        // A memoized callable's run is answered from the success this machine holds for its
        // signer under the same computation, and starts nothing. A writer (weights outputs,
        // published media) has an effect beyond its result: it always runs.
        let writer = api::interface::weights_outputs(entry).next().is_some()
            || api::interface::publishes(entry)
            || !spec.weights_destination.is_empty()
            || !spec.attention_capture.is_empty();
        let memo = match writer {
            false => call_memo::of(
                &generation.record,
                &spec.application,
                api::interface::invocable(entry),
                &spec.input,
                &spec.inputs,
                (&spec.attention_kernel, &spec.lane),
                call_memo::models(plan.as_ref(), &spec.models),
            ),
            true => Memo::Off,
        };
        let (memo, answer) = match memo {
            Memo::Key(computation, basis) => {
                // Always route through `objects.recall` so durable top-level runs honor disk
                // custody and stale `BlobStore` entries are verified & pinned cleanly (`cl-1495`).
                let answer = self.objects.recall(actor, &computation, id)?;
                let basis = basis.name().into();
                (CallMemo { memoized: answer.is_some(), computation, basis, ..Default::default() }, answer)
            }
            Memo::Unmet(why) => (CallMemo { unmemoized: why, ..Default::default() }, None),
            Memo::Off => (CallMemo::default(), None),
        };
        // Its children prepare with its context, and its weights travel under its access.
        if answer.is_none() {
            let context = RunContext {
                installation: installation.alias.clone(),
                parent_installed: Some(Arc::new(installation.clone())),
                parent_is_wasm: generation
                    .record
                    .native_executor
                    .as_ref()
                    .is_some_and(crate::native_executor::NativeExecutor::is_wasm),
                hub: hub.map(hub::Source::for_calls),
                providers: spec.providers.clone(),
                tensorfs: spec.tensorfs.clone(),
                weights_destination: spec.weights_destination.clone(),
                owner: spec.owner.clone(),
                attention_kernel: spec.attention_kernel.clone(),
                attention_capture: spec.attention_capture.clone(),
                project_scope: spec.project_scope.clone(),
                releases: spec.calls.clone(),
                gpus: runtime_gpus,
                lane: spec.lane.clone(),
                models: spec.models.clone(),
                guessing: ahead.as_ref().filter(|_| plan.is_none()).map(Arc::downgrade),
                ahead,
                calls,
                unneeded: (plan.iter().flat_map(|plan| &plan.slots))
                    .filter(|slot| ruled.unneeded.contains(&slot.binding.model_parameter_name))
                    .map(|slot| (slot.binding.snapshot.clone(), slot.binding.components.clone(), slot.binding.model_parameter_name.clone()))
                    .collect(),
                // A rule's name that is no slot of its own names a function it calls.
                uncalled: (ruled.unneeded.iter())
                    .filter(|name| !api::interface::models(entry).iter().any(|slot| api::interface::slot_param(slot) == Some(name.as_str())))
                    .cloned()
                    .collect(),
            };
            let run_key = self.service.engine.run_key(id);
            self.contexts.lock().unwrap().insert(run_key, context);
        }
        let bound = self.service.bind_prepared(
            id,
            &installation.generation,
            Call {
                entrypoint: spec.entrypoint,
                input: spec.input,
                attention_kernel: spec.attention_kernel,
                attention_capture: spec.attention_capture,
                project_scope: spec.project_scope,
                gpus: runtime_gpus,
                lane: spec.lane.clone(),
                priority: spec.priority,
                inputs: spec.inputs,
                degree,
                widths,
                parent: spec.parent,
                application: spec.application,
            },
            plan.as_ref().map(|plan| plan.id.as_str()).unwrap_or_default(),
            memo,
            answer,
        );
        // Canceled before its context was there: nothing else lets go of it.
        if bound.as_ref().map_or(true, |run| run.state.terminal()) {
            self.end(&self.service.engine.run_key(id));
        }
        if let Err(error) = bound {
            // The machine stops: its next start prepares the run again (`Engine::interrupted`).
            if !crate::journal::unwritten(&error) {
                return Err(error.into());
            }
        }
        Ok(None)
    }

    /// Every chunk of `reads` here from `hub` (`Fetch::lined`), its needed ones at `order.0`, its extras at `order.1`, its bytes
    /// the warm run's progress and the machine's download of `weights` for run `id`; `room` is asked for the needed ones absent
    /// first, and each extra is fetched only while it fits on the disk beside what comes first. `wanted` hears once they are
    /// all in the download line.
    #[allow(clippy::too_many_arguments)]
    fn download(&self, hub: Option<hub::Source>, reads: &crate::access::Needs, order: (&dyn Fn(u32) -> u64, &dyn Fn(u32) -> u64),
        room: impl FnOnce(crate::reclaim::Coming) -> Result<(), Refused>, stoppable: &Stoppable, id: &str, wanted: &dyn Fn()) -> Result<tensorfs::fetch::Landed, Refused> {
        let fetch = crate::access::Fetch::new(self.publisher.machine().clone(), hub, u64::MAX);
        let (engine, caller) = (&self.service.engine, self.service.engine.run_name(id));
        crate::ahead::lines(caller.sent_as(), &fetch, reads);
        let free = match reads.extras.is_empty() {
            true => 0,
            false => crate::reclaim::for_models(self.publisher.store())?.free(),
        };
        let lined = fetch.lined(reads, order.0, order.1, free)?;
        if lined.account.needs > 0 && crate::ahead::only_held(self.publisher.store(), caller.sent_as()) {
            return Err(refused(crate::ahead::COMES_WITH_RENDER, crate::ahead::COMES_WITH_RENDER_SAID));
        }
        room(fetch.coming(&lined))?;
        for note in &lined.held_back {
            if let Err(error) = self.service.engine.append_warning(id, note) {
                crate::private_io::warning(&self.service.engine, id, format_args!("{note} ({error})"));
            }
        }
        // The machine's download of each repository it needs, waited on by its run (cl-1205): its run says so, never their bytes.
        let waits = lined.waits(self.publisher.machine(), caller.sent_as());
        let report = |done: u64, total: u64| {
            waits.values().for_each(crate::activity::Waiting::look);
            if let Err(error) = engine.observe_waits(id, crate::access::waits_of(&waits, total.saturating_sub(done))) {
                crate::private_io::failed(engine, id, "what it waits on", &error);
            }
        };
        let downloaded = fetch.download(lined, &stoppable.stop, &report, wanted);
        if let Err(error) = engine.observe_waits(id, None) {
            crate::private_io::failed(engine, id, "what it waits on", &error);
        }
        drop(waits);
        let (landed, extras) = downloaded.map_err(|e| match stoppable.stop.is_cancelled() {
            true => refused(crate::published::CANCELED, "The run was canceled while its models downloaded."),
            false => {
                let text = e.to_string();
                match crate::access::code_of(&text) {
                    ("machine_disk_full", why) => refused("machine_disk_full", crate::reclaim::advised(why, self.publisher.store(), 0)),
                    (code, why) => refused(code, why),
                }
            }
        })?;
        // Its needs (Y) are here: what it is ready for (cl-1123). Its extras (Z) come on behind and gate nothing (Paul, 11-16: "they
        // aren't in the critical path … so they shouldn't be waited on"); a list item's end when its list drops it.
        crate::ahead::landed(&caller);
        extras.follow(crate::ahead::extras(&caller));
        Ok(landed)
    }

    /// What run `id`'s machine had of what it loads and what it fetches for it, on its record (`Journal::needs`).
    fn account(&self, id: &str, account: crate::journal::Account) {
        if let Err(error) = self.service.engine.needs(id, account) {
            crate::private_io::failed(&self.service.engine, id, "what it had and needed", &error);
        }
    }

    /// A guess of run `id`'s (`priority::guess`), `rank` within it: behind every run's sure needs, in job order. A caller's guess
    /// (a prepare item) has no sure need: all it fetches goes behind every run's guesses too (cl-1104), its extras behind what
    /// every item of the lists needs (cl-1278).
    fn order_guess(&self, id: &str, rank: u32) -> u64 {
        let caller = self.service.engine.run_name(id);
        match crate::ahead::guess(caller.sent_as()) {
            true => crate::origin::priority::prepare(crate::ahead::place(caller.sent_as()), true, rank),
            false => crate::origin::priority::guess(self.service.engine.get(id).map_or(u64::MAX, |record| crate::run_table::turn(record.root_seq())), rank),
        }
    }

    /// A release's weights from its card, its static reading, wanted before its environment builds (cl-966): what its
    /// function reads (`reads`) at its place in the download line. None when nothing installs (its release is held) or
    /// reads ahead (a child, a warm run of no function, a warm set), or its card doesn't answer: its plan wants them then.
    fn early(&self, actor: &str, id: &str, spec: &Spec, hub: Option<hub::Source>, stop: &Stop) -> Option<Arc<crate::access::Fetch>> {
        let Source::Release { package, release, digest, card } = &spec.source else { return None };
        if spec.entrypoint.is_empty() || !spec.parent.is_empty() || spec.set.is_some() || spec.remove {
            return None;
        }
        if crate::ahead::only_held(self.publisher.store(), self.service.engine.run_name(id).sent_as()) {
            return None;
        }
        let asker = self.asker(id, spec);
        let mut request = self.request(id, None, Some((package.clone(), release.clone(), digest.clone(), card.clone())), hub.clone(), &asker, "", &[], "", &Value::Null);
        request.card = self.sent_card(actor, card).ok()?;
        if self.publisher.held_installation(&self.service, actor, &request).ok()?.is_some() {
            return None;
        }
        let fetch = crate::access::Fetch::new(self.publisher.machine().clone(), hub.clone(), u64::MAX);
        let wanted = (|| -> Result<(), Refused> {
            let installation = self.publisher.reading(&self.service, actor, &request).map_err(|(code, message)| refused(code, message))?;
            let interface: Value = serde_json::from_slice(&installation.interface)
                .map_err(|_| refused("package_interface_invalid", "The cached package metadata on this machine is corrupted. Retry the run to refresh it."))?;
            // Its static reading: other packages' functions come once its environment, which holds them, is built (`fetch_internal`).
            let reads = self.needs(id, &installation, hub, &asker, (&spec.entrypoint, asked(spec)), &wants_of(&interface, spec), (&spec.models, &spec.lane), None, None, Some(stop))?;
            self.want_reads(id, fetches_ahead(spec), &fetch, &reads, true)
        })();
        match wanted {
            Ok(()) => Some(fetch),
            Err(_) if stop.is_cancelled() => None,
            Err(refusal) => {
                crate::private_io::warning(&self.service.engine, id, format_args!("its weights aren't fetched before it installs: {}", refusal.message));
                None
            }
        }
    }

    /// Whether `coming`, which run `id` fetches ahead of any need, may come and fits as the disk is: it makes no room.
    fn fits(&self, id: &str, coming: &crate::reclaim::Coming) -> Result<(), Refused> {
        let store = self.publisher.store();
        crate::reclaim::agreed(store, &self.service.engine, id, coming).map_err(roomless)?;
        match coming.bytes() - coming.cut > crate::reclaim::for_models(store)?.free() {
            true => Err(refused("machine_disk_full", crate::reclaim::no_room(store, coming.bytes()))),
            false => Ok(()),
        }
    }

    /// `reads` in the machine's download line under `fetch` at run `id`'s place, nothing gated on them yet: what of its needs
    /// isn't here gets room as any run's need does (a fetch ahead's only where it fits); its extras come while they fit beside
    /// what comes first. `listed`: the machine lists the needed ones as run `id`'s download, as it will wait on them; not a
    /// running call's hint of its next call, which it doesn't wait on now.
    fn want_reads(&self, id: &str, ahead: bool, fetch: &Arc<crate::access::Fetch>, reads: &crate::access::Needs, listed: bool) -> Result<(), Refused> {
        // A caller's guess: what nothing of is here yet is its own to bring, the first to go on a short disk (`ahead::brought`). What
        // it needs is its function's, as a run's is (`record_reads`): a quote of the function here counts what of that is still
        // to come, so the machine a guess made ready is quoted nothing to download (cl-1104).
        let caller = self.service.engine.run_name(id);
        if crate::ahead::guess(caller.sent_as()) {
            crate::ahead::brought(self.publisher.store(), &all_of(reads), true);
            crate::ahead::needs(self.publisher.store(), caller.sent_as(), &reads.needed);
            self.record_reads(id, None, &reads.needed);
        }
        crate::ahead::lines(caller.sent_as(), fetch, reads);
        let free = crate::reclaim::for_models(self.publisher.store())?.free();
        // Preserve `priority::STARTED` when `fetch` belongs to an active GPU family (e.g.
        // `Runs::prefetch` with `family.is_some()`), rather than downgrading it into a queued-root
        // SRDF band via the parent's root_seq.
        let sure = |absent: u64, rank: u32| match fetch.is_started() {
            true => crate::origin::priority::next_sized(crate::origin::priority::STARTED, absent, rank),
            false => self.place_sized(id, ahead, absent, rank),
        };
        let lined = fetch.lined_sized(reads, &sure, &|rank| self.order_guess(id, rank), free)?;
        // What another download under way has taken its room for already isn't asked again (cl-1256).
        let coming = fetch.coming(&lined);
        match ahead {
            false => self.service.room_for(id, coming).map_err(roomless)?,
            true => self.fits(id, &coming)?,
        }
        for note in &lined.held_back {
            crate::private_io::warning(&self.service.engine, id, format_args!("{note}"));
        }
        if listed && !ahead {
            self.account(id, lined.account);
        }
        fetch.hint(lined, listed.then_some(caller.sent_as())).map_err(Refused::from)
    }

    /// A root gets the weights of the functions it calls on the way while it starts and imports (cl-905):
    /// what they all read at its place in the download line, then each one's own as a guess, while it fits
    /// beside what comes first. Nothing waits on them; they end with its call, or its cancel. `own`: its own
    /// plan, when it loads models too.
    fn fetch_internal(self: &Arc<Self>, id: &str, installation: &Installation, hub: Option<hub::Source>,
        spec: &Spec, own: Option<&Plan>) -> Arc<crate::access::Fetch> {
        let fetch = crate::access::Fetch::new(self.publisher.machine().clone(), hub.clone(), u64::MAX);
        let (runs, held, id, asker) = (self.clone(), fetch.clone(), id.to_string(), self.asker(id, spec));
        let (installation, models, lane, entrypoint) = (installation.clone(), spec.models.clone(), spec.lane.clone(), spec.entrypoint.clone());
        let interface: Value = serde_json::from_slice(&installation.interface).unwrap_or_default();
        let (private, wants, own) = (spec.local_private.clone(), wants_of(&interface, spec), own.cloned());
        let vault_scope = crate::sealed_vault::current_scope();
        let started = std::thread::Builder::new().name("internal-prefetch".into()).spawn(move || crate::sealed_vault::within_optional_scope(vault_scope, || crate::private_io::within(private, || {
            let wanted = runs.needs(&id, &installation, hub, &asker, (&entrypoint, &Value::Null), &wants, (&models, &lane), own.as_ref(), None, None)
                .and_then(|reads| runs.want_reads(&id, false, &held, &reads, true));
            if let Err(refusal) = wanted {
                crate::private_io::warning(&runs.service.engine, &id, format_args!("its functions' weights aren't fetched ahead: {}", refusal.message));
            }
        })));
        if let Err(error) = started {
            tracing::warn!("its functions' weights aren't fetched ahead: {error}");
        }
        fetch
    }

    /// A warm set member, built one way whether a warm run makes it or a restart brings it back
    /// (`restore_warm_sets`). Its weights come behind every run's, under `hub`: the run's access
    /// with its signer's newest capability. Without one (none survives a restart) they come from
    /// the rental's own Hub, else anonymously from its installation's Hub: a public release
    /// resumes, a private one waits for its owner's next run.
    fn member(&self, held: HeldGeneration, installation: &Installation, plan: Option<Plan>, level: Level,
        hub: Option<hub::Source>, payload: Option<api::machine::Json>) -> Arc<Member> {
        let hub = hub.or_else(|| {
            let own = self.own_hub.clone().filter(|own| {
                installation.hub.is_empty() || hub::origin_key(&own.origin).as_deref() == Some(installation.hub.as_str())
            });
            own.or_else(|| hub::Source::new(&installation.hub, None, None).ok())
        });
        let fetch = plan.is_some().then(|| crate::access::Fetch::new(self.publisher.machine().clone(), hub, u64::MAX));
        Member::new(held, plan, level, fetch, payload)
    }

    /// Each caller's warm set as the journal keeps it, built again (`member`) and brought up in
    /// the background: a restarted machine re-warms without its controller. A member whose
    /// installation is gone leaves the set. Whether each is in place (`Pool::restore_members`).
    pub(crate) fn restore_warm_sets(&self) -> io::Result<bool> {
        let Some(gpu) = self.service.gpu() else {
            return Ok(true);
        };
        let kept = self.service.engine.read_journal(|journal| journal.warm_sets())?;
        let actors: std::collections::BTreeSet<&String> = kept.iter().map(|(actor, _)| actor).collect();
        let mut whole = true;
        for actor in actors {
            let all = kept.iter().filter(|(of, _)| of == actor);
            let (records, members): (Vec<String>, Vec<Arc<Member>>) = all
                .clone()
                .filter_map(|(_, record)| Some((record.clone(), self.restore_member(&gpu, actor, record)?)))
                .unzip();
            if records.len() < all.count() {
                self.service.engine.with_journal(|journal| journal.replace_warm_set(actor, &records))?;
            }
            whole &= gpu.restore_members(actor, members);
        }
        self.service.rewarm(&gpu)?;
        Ok(whole)
    }

    /// One kept member, with its plan as it was bound while the store still holds its weights. That plan only loads ahead: a run
    /// makes its own build's (`resolution_key`), and finds these weights loaded when both construct the same.
    fn restore_member(&self, gpu: &Pool, actor: &str, record: &str) -> Option<Arc<Member>> {
        let kept: KeptMember = serde_json::from_str(record).ok()?;
        let installed = self.service.engine.installation(actor, &kept.installation).ok()??;
        let held = self.service.catalog.resolve(&installed.generation).ok()?;
        let bound = match kept.preparation.as_str() {
            "" => None,
            id => self.service.engine.preparation(actor, id).ok()?,
        };
        let plan = bound.and_then(|bound| gpu.plan(&bound).ok()).filter(|plan| gpu.holds(plan));
        let item: api::machine::WarmItem = serde_json::from_slice(&STANDARD.decode(&kept.item).ok()?).ok()?;
        Some(self.member(held, &installed, plan, Level::named(&kept.level)?, None, item.payload))
    }

    /// A warm run's set: every member installed and its weights downloaded as a warm run of it
    /// alone does, the set kept in the journal, and one pass to bring the members up. The
    /// result lists each member's `level` and why it is lower than asked (`held_back`).
    fn warm_set(
        &self,
        actor: &str,
        id: &str,
        spec: &Spec,
        items: &[SetItem],
        observe: &Arc<impl Fn(&str, u64, u64) + Send + Sync + 'static>,
        stoppable: &Stoppable,
    ) -> Result<Option<ResultRecord>, Refused> {
        let hub = spec.hub.clone().or_else(|| self.own_hub.clone());
        let (mut members, mut kept, mut rows) = (vec![], vec![], vec![]);
        // Every member's models, held from their resolution until the set's own fetches hold them (tfs-302).
        let mut resolving = vec![];
        let mut _resolving_holds = vec![];
        for item in items {
            let (held, release) = match &item.source {
                Source::Installation(alias) => {
                    let held = self.service.engine.installation(actor, alias)?;
                    let absent = || refused("installation_absent", "This package installation was not found on this machine for your account.");
                    (Some(held.ok_or_else(absent)?), None)
                }
                Source::Release { package, release, digest, card } => (None, Some((package.clone(), release.clone(), digest.clone(), card.clone()))),
                _ => return Err(refused("invalid_request", "a warm set member names a release or an installation")),
            };
            // `installed` stops at the code: nothing of the function is resolved or downloaded.
            let (entrypoint, choices) = match item.level {
                Level::Installed => ("", &[][..]),
                _ => (item.entrypoint.as_str(), &item.models[..]),
            };
            let report = observe.clone();
            let crate::published::Prepared { installation, plan, held: resolved, holds: resolved_holds, .. } = self.resolve(
                actor,
                id,
                held,
                release,
                hub.clone(),
                &self.asker(id, spec),
                entrypoint,
                choices,
                &item.lane,
                &Value::Null,
                Some(Box::new(move |stage: &str, done: u64, total: u64| report(stage, done, total))),
                Some(&stoppable.stop),
            )?;
            if item.level > Level::Installed && !declares(&installation, &item.entrypoint)? {
                return Err(refused(
                    "invalid_entrypoint",
                    format!("{} has no function called {:?}.", installation.package, item.entrypoint),
                ));
            }
            resolving.extend(resolved);
            _resolving_holds.extend(resolved_holds);
            // A request prepares a function's own GPU model; one with none warms what it calls, as ever.
            let unbound = item.payload.is_some() && plan.is_none();
            if unbound {
                let warning = format!("{} loads no GPU model of its own, so Cozy warmed only the models it calls, not its inputs.", item.entrypoint);
                if let Err(error) = self.service.engine.append_warning(id, &warning) {
                    crate::private_io::warning(&self.service.engine, id, format_args!("{warning} ({error})"));
                }
            }
            // A function that loads no model itself (an orchestrator) runs on the ones it calls: it brings the models of the
            // internal functions it calls, each a member of its own.
            let mut plans = vec![plan];
            if item.level > Level::Installed && plans[0].is_none() {
                for callee in internal_models(&installation, &item.entrypoint, &BTreeSet::new())? {
                    let own = predicted_choices(&installation, &item.entrypoint, &callee, &item.models)?;
                    let report = observe.clone();
                    let crate::published::Prepared { plan, held: more, holds: more_holds, .. } = self.resolve(
                        actor,
                        id,
                        Some(installation.clone()),
                        None,
                        hub.clone(),
                        &self.asker(id, spec),
                        &callee,
                        &own,
                        &item.lane,
                        &Value::Null,
                        Some(Box::new(move |stage: &str, done: u64, total: u64| report(stage, done, total))),
                        Some(&stoppable.stop),
                    )?;
                    plans.push(plan);
                    resolving.extend(more);
                    _resolving_holds.extend(more_holds);
                }
            }
            rows.push((json!({"package": installation.package, "release": installation.release,
                "entrypoint": item.entrypoint}), plans.len()));
            for plan in plans {
                // `downloaded` is all the function may read on this disk once its warm run ends, its on-demand models'
                // too, so its first call waits on no download (cl-790). Room is made for it as for a run.
                if let (Level::Downloaded, Some(plan)) = (item.level, &plan) {
                    let room = |coming| self.service.room_for(id, coming).map_err(roomless);
                    let reads = crate::access::Needs { needed: plan.read(), ..Default::default() };
                    let (sure, guess) = (|rank| self.order(id, spec, rank), |rank| self.order_guess(id, rank));
                    self.download(hub.clone(), &reads, (&sure, &guess), room, stoppable, id, &|| ())?;
                }
                kept.push(serde_json::to_string(&KeptMember {
                    installation: installation.alias.clone(),
                    level: item.level.name().into(),
                    preparation: plan.as_ref().map(|plan| plan.id.clone()).unwrap_or_default(),
                    item: STANDARD.encode(&item.sent),
                })
                .map_err(io::Error::other)?);
                let held = self.service.catalog.resolve(&installation.generation)?;
                members.push(self.member(held, &installation, plan, item.level, hub.clone(), item.payload.clone().filter(|_| !unbound)));
            }
        }
        self.service
            .engine
            .with_journal(|journal| journal.replace_warm_set(actor, &kept))?;
        observe("warming", 0, 0);
        let (holds, programs) = match self.service.gpu() {
            Some(gpu) => {
                gpu.set_members(actor, members);
                gpu.keep_preparing(&self.service.engine, actor, stoppable);
                (gpu.members(actor), gpu.prepared_members(actor))
            }
            None => (members.iter().map(|member| without_gpus(member.level)).collect(), vec![None; members.len()]),
        };
        // An item's level is its lowest member's, and why that one is held back.
        let mut holds = holds.into_iter();
        let mut programs = programs.into_iter();
        let rows: Vec<Value> = rows
            .into_iter()
            .map(|(mut row, count)| {
                let lowest = holds.by_ref().take(count).min_by_key(|(level, _)| *level);
                let prepared: Vec<bool> = programs.by_ref().take(count).flatten().collect();
                if !prepared.is_empty() { row["prepared"] = prepared.iter().all(|ready| *ready).into(); }
                if let Some((level, held_back)) = lowest {
                    row["level"] = level.name().into();
                    if !held_back.is_empty() {
                        row["held_back"] = held_back.into();
                    }
                }
                row
            })
            .collect();
        Ok(Some(ResultRecord {
            value: json!({"set": rows}),
            artifacts: vec![],
            asset_bindings: vec![],
            adjustments: vec![],
        }))
    }

    /// A remove run: the caller's installations its source names leave the journal, their
    /// warm set members and the GPU pool, and each environment no installation or unfinished
    /// run names any more is deleted unless a process still holds it (reclaim deletes it once
    /// that ends). A release names its package at the run's Hub (any Hub for local/ code, or
    /// for an installation recorded before installations named theirs).
    fn remove(&self, actor: &str, spec: &Spec) -> Result<ResultRecord, Refused> {
        let hub = spec.hub.clone().or_else(|| self.own_hub.clone());
        let origin = hub.and_then(|hub| hub::origin_key(&hub.origin)).unwrap_or_default();
        let named = |installed: &Installation| match &spec.source {
            Source::Installation(alias) => &installed.alias == alias,
            Source::Release { package, release, .. } => {
                &installed.package == package
                    && (release.is_empty() || &installed.release == release || api::builtins::is_builtin(package))
                    && (package.starts_with("local/") || installed.hub.is_empty() || installed.hub == origin)
            }
            Source::Models => false,
        };
        let (removed, reclaimed, retained) = self.service.uninstall(actor, named)?;
        let rows: Vec<Value> = removed
            .iter()
            .map(|i| json!({"package": i.package, "release": i.release, "installation": i.alias, "hub": i.hub}))
            .collect();
        Ok(ResultRecord {
            value: json!({"removed": rows, "reclaimed_bytes": reclaimed, "retained": retained}),
            artifacts: vec![],
            asset_bindings: vec![],
            adjustments: vec![],
        })
    }

    /// The run's installation, model plan and precision warnings, from the one resolver
    /// (`Publisher`): a release and a Hub-named model need the run's Hub access; held code and
    /// the models this machine holds (`local/` aliases, checkpoints by hash) do not. Unobserved,
    /// it is a hint's: its downloads go behind the ones calls wait on.
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &self,
        actor: &str,
        id: &str,
        held: Option<Installation>,
        release: Option<Published>,
        hub: Option<hub::Source>,
        asker: &Asker,
        entrypoint: &str,
        choices: &[stored::ModelChoice],
        lane: &str,
        input: &Value,
        observe: Option<crate::published::Observer>,
        stop: Option<&Stop>,
    ) -> Result<crate::published::Prepared, Refused> {
        let card = release.as_ref().map(|(_, _, _, card)| card.clone()).unwrap_or_default();
        let unpinned = |(package, _, digest, _): &&Published| held.is_none() && digest.is_empty() && !api::builtins::is_builtin(package);
        if let Some((package, version, ..)) = release.as_ref().filter(unpinned).filter(|_| self.service.begins_empty()) {
            let named = api::machine::Release { package: api::names::shown(package), release: version.clone(), ..Default::default() }.name();
            let said = format!("This machine runs a package only by its digest, and none came for {named}. The computer that sent the run couldn't read the package, or its Cozy is older. Try again once its Hub can be reached, or update Cozy there.");
            return Err(refused("release_unpinned", said));
        }
        let mut request = self.request(id, held, release, hub, asker, entrypoint, choices, lane, input);
        request.card = self.sent_card(actor, &card)?;
        request.module = request.card.as_deref().and_then(|card| self.sent_module(actor, card));
        self.publisher.prepare_now(&self.service, actor, &request, observe, stop).map_err(|(code, message)| refused(code, message))
    }

    /// Opens the `.wasm` module `card` names, as `actor` sent it here.
    fn sent_module(&self, actor: &str, card: &[u8]) -> Option<crate::published::Module> {
        let digest = format!("sha256:{}", crate::published::card_wasm_sha256(card)?);
        let (objects, actor) = (self.objects.clone(), actor.to_owned());
        Some(Box::new(move || Ok(objects.open(&actor, &digest)?.map(|(module, _)| module))))
    }

    /// The install card `digest` names, as `actor` wrote it here (cl-1127); empty: none.
    fn sent_card(&self, actor: &str, digest: &str) -> Result<Option<Vec<u8>>, Refused> {
        if digest.is_empty() {
            return Ok(None);
        }
        let bytes = self
            .objects
            .read(actor, digest)?
            .ok_or_else(|| {
                refused(
                    "release_card_incomplete",
                    format!("the release's install card {digest} was not written to this machine"),
                )
            })?;
        Ok(Some(bytes))
    }

    /// What the resolver is asked for run `id`: `held` code, else the release named, its function and model choices.
    #[allow(clippy::too_many_arguments)]
    fn request(&self, id: &str, held: Option<Installation>, release: Option<Published>, hub: Option<hub::Source>, asker: &Asker,
        entrypoint: &str, choices: &[stored::ModelChoice], lane: &str, input: &Value) -> Request {
        let (package, release, digest, _) = release.unwrap_or_default();
        Request {
            card: None,
            module: None,
            run: id.into(),
            source: hub,
            package,
            release,
            digest,
            installed: held,
            owner: asker.owner.clone(),
            providers: asker.providers.clone(),
            entrypoint: entrypoint.into(),
            choices: choices.to_vec(),
            gpus: asker.gpus,
            lane: lane.into(),
            order: asker.order,
            input: input.clone(),
        }
    }

    /// A child call of a running attempt: a run `<request>` under its parent's signer,
    /// idempotent on `intent`, preparing inside itself with its parent's context and the
    /// choices addressed to its callable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn child(
        self: &Arc<Self>,
        parent: &Execution,
        request: &str,
        intent: &str,
        target: &ChildTarget,
        entrypoint: &str,
        input: Value,
        inputs: Vec<InputFile>,
        passed: Vec<stored::ModelChoice>,
    ) -> Result<Execution, Refused> {
        // A project's run calls inside its project's scope, where its installations are (cl-984).
        let scope = self.service.engine.private_storage(&parent.id)?;
        if crate::private_io::current() != scope {
            return crate::private_io::within(scope, || {
                self.child(parent, request, intent, target, entrypoint, input, inputs, passed)
            });
        }
        let actor = parent.submission.as_ref().map(|s| s.actor.clone()).unwrap_or_default();
        // A call the same attempt made already is its run: nothing prepares.
        if let Some(existing) = self.existing(&actor, request, intent)? {
            return Ok(existing);
        }
        // Its caller's rule said this request doesn't call it (cl-1103), so nothing of it came ahead: that rule's miss.
        let parent_key = self.service.engine.run_key(&parent.id);
        let names = [entrypoint.to_owned(), needs::behind(&target.package, entrypoint)];
        if self.contexts.lock().unwrap().get(&parent_key).is_some_and(|context| names.iter().any(|name| context.uncalled.contains(name))) {
            self.warn(&parent.id, "needs_rule_missed", &format!("{entrypoint} is called, though its caller's needs rule says this request doesn't call it, so its weights weren't fetched ahead. The rule is wrong for this request."));
        }
        let spec =
            self.child_spec(&actor, &parent.id, target, entrypoint, input, inputs, intent, &passed)?;
        self.submit_child(parent, &actor, request, spec)
    }

    /// Ephemeral in-memory child admission (`cl-1495`): validates inputs against Engine's
    /// zero-copy `BlobStore` first (falling back to `objects.stat` only for non-blob uploads),
    /// inserts into `Engine::RunTable` via `accept_child` with ZERO synchronous SQLite writes,
    /// and starts preparation immediately.
    fn submit_child(
        self: &Arc<Self>,
        parent: &Execution,
        actor: &str,
        id: &str,
        spec: Spec,
    ) -> Result<Execution, Refused> {
        if let Some(run) = self.existing(actor, id, &spec.digest)? {
            return Ok(run);
        }
        if !spec.input.is_object() {
            return Err(refused(
                "invalid_request",
                "the payload is a JSON object of the function's parameters",
            ));
        }
        if let Some(ref private_scope) = parent.invocation.local_private {
            crate::private_io::resolve(private_scope)?;
        } else if self.service.engine.is_encrypted_fallback() {
            let _ = self.service.engine.active_scope()?;
        }
        let blobs = self.service.engine.blobs();
        let parent_blob_scope = self.service.engine.blob_scope_for_record(parent);
        let mut blob_pins: Vec<crate::blob_store::BlobKey> = Vec::new();
        let mut disk_refs = Vec::new();
        let unwritten = |input: &str| {
            refused(
                "input_unwritten",
                format!("input {input} was not written to this machine"),
            )
        };
        for input in &spec.inputs {
            // Only accept a `BlobStore` input if it lives in the parent's exact tenant scope AND
            // is actively owned/pinned by `parent.id` (never bypassing `objects.stat` for arbitrary
            // SHA-256 digests). Defer pinning until `accept_child` generates `record.id`!
            let blob_hit = crate::blob_store::BlobId::from_digest_str(&input.digest).and_then(
                |blob_id| {
                    let bk = parent_blob_scope.key(blob_id);
                    if blobs.is_owned_by(&bk, &parent.id)
                        && blobs.meta(&bk).is_some_and(|meta| meta.length == input.length)
                    {
                        Some(bk)
                    } else {
                        None
                    }
                },
            );
            if let Some(bk) = blob_hit {
                blob_pins.push(bk.clone());
                if input.media_type == api::tree::MEDIA {
                    let manifest = blobs.read_bytes(&bk)?;
                    let files = crate::trees::parse(&manifest).map_err(|e| {
                        refused("invalid_request", format!("input tree {}: {e}", input.input_id))
                    })?;
                    for (member, object) in files {
                        let member_blob =
                            crate::blob_store::BlobId::from_digest_str(&object.sha256).and_then(
                                |m_id| {
                                    let mbk = parent_blob_scope.key(m_id);
                                    if blobs.is_owned_by(&mbk, &parent.id)
                                        && blobs
                                            .meta(&mbk)
                                            .is_some_and(|m_meta| m_meta.length == object.length)
                                    {
                                        Some(mbk)
                                    } else {
                                        None
                                    }
                                },
                            );
                        if let Some(mbk) = member_blob {
                            blob_pins.push(mbk);
                        } else if self
                            .objects
                            .stat(actor, &format!("sha256:{}", object.sha256))?
                            .is_none_or(|stat| stat.length != object.length)
                        {
                            return Err(unwritten(&format!("{}/{member}", input.input_id)));
                        } else {
                            disk_refs.push(object);
                        }
                    }
                }
                continue;
            }
            match self.objects.stat(actor, &input.digest)? {
                Some(stat) if stat.length == input.length => {}
                _ => return Err(unwritten(&input.input_id)),
            }
            disk_refs.push(ObjectRef {
                sha256: input.digest.trim_start_matches("sha256:").into(),
                length: input.length,
            });
            if input.media_type == api::tree::MEDIA {
                let manifest = self
                    .objects
                    .read(actor, &input.digest)?
                    .ok_or_else(|| unwritten(&input.input_id))?;
                let files = crate::trees::parse(&manifest).map_err(|e| {
                    refused("invalid_request", format!("input tree {}: {e}", input.input_id))
                })?;
                for (member, object) in files {
                    if self
                        .objects
                        .stat(actor, &format!("sha256:{}", object.sha256))?
                        .is_none_or(|stat| stat.length != object.length)
                    {
                        return Err(unwritten(&format!("{}/{member}", input.input_id)));
                    }
                    disk_refs.push(object);
                }
            }
        }
        if !disk_refs.is_empty() {
            let _custody = self.objects.guard();
            self.objects.retain(&disk_refs)?;
        }
        if !spec.warm && !spec.remove && spec.set.is_none() && !spec.entrypoint.is_empty() {
            if let Some(interface) = self.draft_interface(actor, &spec)? {
                if let Some(entry) = api::interface::entrypoint(&interface, &spec.entrypoint) {
                    let package = match &spec.source {
                        Source::Release { package, .. } => Some(package.as_str()),
                        Source::Installation(alias) => Some(alias.as_str()),
                        Source::Models => None,
                    };
                    inputs::validate_request_inputs_with_interface(
                        Some(&interface),
                        entry,
                        package,
                        &spec.input,
                        &spec.inputs,
                    )?;
                }
            }
        }
        let package = match &spec.source {
            Source::Release { package, .. } => package.clone(),
            Source::Installation(alias) => alias.clone(),
            Source::Models => "models".into(),
        };
        let draft = crate::journal::Invocation {
            local_private: spec.local_private.clone(),
            package,
            generation: String::new(),
            module: String::new(),
            entrypoint: spec.entrypoint.clone(),
            input: spec.input.clone(),
            attention_kernel: spec.attention_kernel.clone(),
            attention_capture: spec.attention_capture.clone(),
            downloads: spec.downloads.clone(),
            project_scope: spec.project_scope.clone(),
            gpus: spec.gpus,
            lane: spec.lane.clone(),
            inputs: spec.inputs.clone(),
            parent: spec.parent.clone(),
            prepares: false,
            background: false,
            priority: spec.priority,
            ..Default::default()
        };
        let (record, is_new) = self
            .service
            .engine
            .accept_child(
                actor,
                id,
                &spec.digest,
                draft,
                parent,
                Some(crate::journal::PREPARING),
            )
            .map_err(|error| {
                if error.kind() == io::ErrorKind::AlreadyExists {
                    refused("run_id_conflict", error.to_string())
                } else {
                    refused("invalid_run_id", error.to_string())
                }
            })?;
        if is_new {
            // Pin validated input blobs under `record.id` (matching `release_owner(&record.id)`
            // on child termination/prune so zero `memfd` FDs ever leak).
            for bk in &blob_pins {
                blobs.pin_for_owner(bk, &record.id);
            }
            if let Err(err) = self.prepare_later(actor, &record.id, spec) {
                blobs.release_owner(parent_blob_scope.vault_scope.as_deref(), &record.id);
                return Err(err.into());
            }
        }
        Ok(record)
    }

    /// Direct local child run dispatched by an in-process `cozy:package@0.3.0` `.wasm` package
    /// (`cl-1497`): enforces `MAX_CHILD_DEPTH = 4`, inherits the parent's scope and access context,
    /// resolves locally installed packages or built-in/Hub releases, and submits onto the unified
    /// `Runs` table with `parent = parent.id`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn child_package_call(
        self: &Arc<Self>,
        parent: &Execution,
        request: &str,
        intent: &str,
        package: &str,
        release: Option<&str>,
        entrypoint: &str,
        input: Value,
        inputs: Vec<InputFile>,
    ) -> Result<Execution, Refused> {
        let scope = self.service.engine.private_storage(&parent.id)?;
        if crate::private_io::current() != scope {
            return crate::private_io::within(scope, || {
                self.child_package_call(
                    parent, request, intent, package, release, entrypoint, input, inputs,
                )
            });
        }
        let actor = parent
            .submission
            .as_ref()
            .map(|s| s.actor.clone())
            .unwrap_or_default();
        if let Some(existing) = self.existing(&actor, request, intent)? {
            return Ok(existing);
        }
        const MAX_CHILD_DEPTH: usize = 4;
        let mut depth = 1usize;
        let mut ancestor_id = parent.invocation.parent.clone();
        while !ancestor_id.is_empty() && depth <= MAX_CHILD_DEPTH {
            depth += 1;
            match self.service.engine.get(&ancestor_id) {
                Ok(ancestor) => ancestor_id = ancestor.invocation.parent,
                Err(_) => break,
            }
        }
        if depth > MAX_CHILD_DEPTH {
            return Err(refused(
                "child_depth_exceeded",
                format!("child call nesting depth exceeds maximum of {MAX_CHILD_DEPTH}"),
            ));
        }

        let parent_key = self.service.engine.run_key(&parent.id);
        let context = self.contexts.lock().unwrap().get(&parent_key).cloned();

        let canonical_pkg = canonical_child_package(package);
        let held = self.service.catalog.resolve(&parent.invocation.generation)?;
        let caller = (held.record.package.as_str(), held.record.version.as_str());
        let listed = listed_call(&held.record.interface, caller, &parent.invocation.entrypoint, &canonical_pkg, release, entrypoint)?;
        let said = |key: &str| listed.and_then(|call| call[key].as_str()).map(str::trim).filter(|said| !said.is_empty());
        let releases = context.as_ref().map(|c| c.releases.clone()).unwrap_or_default();
        let came = came_with(&releases, &canonical_pkg, said("release"), said("release_digest"));
        let release = said("release").or(came.map(|came| came.release.as_str()));
        let digest = said("release_digest").or(came.map(|came| came.digest.as_str()).filter(|digest| !digest.is_empty()));

        // Prefer a matching local actor installation if present (enabling `.wasm` -> `.wasm`
        // and offline local-package child calls without requiring a Hub round-trip).
        let matching_install = match listed {
            // Its own is the one that calls.
            None => Some(self.service.engine.installation_for_generation(&actor, &parent.invocation.generation)?
                .ok_or_else(|| refused("child_call_refused", "The parent run's package installation is no longer available. Retry the run."))?),
            Some(_) => self.service.engine.installations(&actor)?.into_iter().find(|inst| {
                inst.package == package
                    && release.is_none_or(|rel| rel.is_empty() || inst.release == rel)
                    && !self.is_builtin(inst)
                    && self.is_pinned(inst, digest)
            }),
        };
        let source = child_package_call_source(matching_install, package, release, digest, came.map_or("", |came| &came.card));
        let expected_schema_hash = said("schema_hash").and_then(api::registry::normalize_schema_hash);

        let spec = Spec {
            local_private: self.service.engine.private_storage(&parent.id)?,
            remove: false,
            warm: false,
            set: None,
            parent: parent.id.clone(),
            source,
            entrypoint: entrypoint.to_owned(),
            input,
            inputs,
            models: Vec::new(),
            attention_kernel: context
                .as_ref()
                .map(|c| c.attention_kernel.clone())
                .unwrap_or_default(),
            attention_capture: context
                .as_ref()
                .map(|c| c.attention_capture.clone())
                .unwrap_or_default(),
            downloads: Default::default(),
            project_scope: context.as_ref().and_then(|c| c.project_scope.clone()),
            calls: releases.clone(),
            gpus: context.as_ref().map_or(0, |c| c.gpus),
            lane: String::new(),
            priority: parent.invocation.priority,
            hub: context.as_ref().and_then(|c| c.hub.clone()),
            providers: context
                .as_ref()
                .map(|c| c.providers.clone())
                .unwrap_or_default(),
            tensorfs: context.as_ref().and_then(|c| c.tensorfs.clone()),
            weights_destination: String::new(),
            owner: context
                .as_ref()
                .map(|c| c.owner.clone())
                .unwrap_or_default(),
            application: String::new(),
            expected_schema_hash,
            digest: intent.to_owned(),
            by_owner: false,
            journaled: Vec::new(),
        };
        self.submit(&actor, request, spec)
    }

    /// Validates that `application` (if non-empty) matches `installed`'s generation application.
    fn callee_view(&self, installed: Installation, application: &str) -> Result<Installation, Refused> {
        if application.is_empty() {
            return Ok(installed);
        }
        let held = self.service.catalog.resolve(&installed.generation)?;
        if application == held.record.application {
            return Ok(installed);
        }
        Err(refused(
            "child_undeclared",
            format!("This machine does not have the app '{application}' installed."),
        ))
    }

    /// Enforce `MAX_CHILD_DEPTH` and call-chain cycle detection (`A -> A`, `A -> B -> A`, ...)
    /// uniformly for every child call regardless of `.wasm` vs built-in runtime (`cl-1497`).
    fn enforce_child_chain_limits(
        &self,
        parent_exec: &Execution,
        target_package: &str,
        target_entrypoint: &str,
    ) -> Result<(), Refused> {
        let mut chain: Vec<(String, String)> = Vec::new();
        let mut depth = 1usize;
        chain.push((
            canonical_child_package(&parent_exec.invocation.package),
            parent_exec.invocation.entrypoint.clone(),
        ));
        let mut ancestor_id = parent_exec.invocation.parent.clone();
        while !ancestor_id.is_empty() && depth <= MAX_CHILD_DEPTH {
            depth += 1;
            match self.service.engine.get(&ancestor_id) {
                Ok(ancestor) => {
                    chain.push((
                        canonical_child_package(&ancestor.invocation.package),
                        ancestor.invocation.entrypoint.clone(),
                    ));
                    ancestor_id = ancestor.invocation.parent;
                }
                Err(_) => break,
            }
        }
        if depth > MAX_CHILD_DEPTH {
            return Err(refused(
                "child_depth_exceeded",
                format!("child call nesting depth exceeds maximum of {MAX_CHILD_DEPTH}"),
            ));
        }

        let target_pkg = canonical_child_package(target_package);
        let immediate_parent_pkg = chain
            .first()
            .map(|(pkg, _)| pkg.as_str())
            .unwrap_or_default();
        let exact_cycle = chain
            .iter()
            .any(|(pkg, ep)| pkg == &target_pkg && ep == target_entrypoint);
        let cross_package_reentry = target_pkg != immediate_parent_pkg
            && chain.iter().any(|(pkg, _)| pkg == &target_pkg);
        if exact_cycle || cross_package_reentry {
            let mut path: Vec<String> = chain
                .into_iter()
                .rev()
                .map(|(pkg, ep)| format!("{pkg}/{ep}"))
                .collect();
            path.push(format!("{target_pkg}/{target_entrypoint}"));
            return Err(refused(
                "child_cycle_detected",
                format!("child call cycle detected: {}", path.join(" -> ")),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn child_spec(
        &self,
        actor: &str,
        parent: &str,
        target: &ChildTarget,
        entrypoint: &str,
        input: Value,
        inputs: Vec<InputFile>,
        digest: &str,
        passed: &[stored::ModelChoice],
    ) -> Result<Spec, Refused> {
        let parent_exec = self.service.engine.get(parent)?;
        let parent_actor = parent_exec
            .submission
            .as_ref()
            .map(|s| s.actor.as_str())
            .unwrap_or_default();
        if !parent_actor.is_empty() && parent_actor != actor {
            return Err(refused(
                "child_call_refused",
                "child call actor does not match parent run actor",
            ));
        }
        let parent_key = self.service.engine.run_key(parent);
        let context = self.contexts.lock().unwrap().get(&parent_key).cloned().ok_or_else(|| {
            refused("child_call_refused", "The parent run's setup context is no longer available. Retry the run.")
        })?;
        let installed_parent = if let Some(cached) = context.parent_installed {
            (*cached).clone()
        } else {
            self.service
                .engine
                .installation(actor, &context.installation)?
                .ok_or_else(|| {
                    refused(
                        "child_call_refused",
                        "The parent run's package installation is no longer available. Retry the run.",
                    )
                })?
        };
        let caller = installed_parent.package.clone();
        let caller_pkg = canonical_child_package(&caller);
        let parent_interface: Value = serde_json::from_slice(&installed_parent.interface)
            .map_err(|_| refused("package_interface_invalid", "The cached package metadata on this machine is corrupted. Retry the run to refresh it."))?;

        let requested_pkg = if !target.package.is_empty() {
            canonical_child_package(&target.package)
        } else if let Some(b) = api::builtins::find_by_application(&target.application) {
            b.package.to_owned()
        } else {
            caller_pkg.clone()
        };

        let compiled_caller = api::builtins::find(&caller_pkg)
            .filter(|_| requested_pkg != caller_pkg);
        if let Some(builtin) = compiled_caller {
            let invocation = &parent_exec.invocation;
            if installed_parent.generation != invocation.generation
                || builtin.package != invocation.package
                || builtin.application != invocation.module
                || !crate::calls::declared_children(builtin, Some(&invocation.entrypoint))
                    .contains(&(requested_pkg.as_str(), entrypoint))
            {
                return Err(refused("child_undeclared", format!(
                    "{requested_pkg}/{entrypoint} is not a declared public child of {caller}/{}",
                    invocation.entrypoint
                )));
            }
        }

        // Enforce general nesting depth and call-chain cycle invariants before resolution.
        self.enforce_child_chain_limits(&parent_exec, &requested_pkg, entrypoint)?;

        // One of Cozy's own is held to its compiled declarations above, and its list, if it has one.
        let function = &parent_exec.invocation.entrypoint;
        let own = api::builtins::find(&caller_pkg).is_some();
        let unlisted = api::interface::entrypoint(&parent_interface, function).is_none_or(|entry| !entry["calls"].is_array());
        let matched_declared_call = match own && unlisted {
            true => None,
            false => {
                // The caller names a function alone: `target.release` is of what's installed (`calls::invocables`).
                let caller = (caller.as_str(), installed_parent.release.as_str());
                listed_call(&parent_interface, caller, function, &requested_pkg, None, entrypoint)?
            }
        };
        // Nor does a package name a model that it wasn't given: it hands on its own by their checkpoints.
        let names = |choice: &stored::ModelChoice| {
            !choice.model.is_empty() || !choice.source.is_empty() || choice.adapters.iter().any(|adapter| !adapter.model.is_empty() || !adapter.source.is_empty())
        };
        if !own && passed.iter().any(names) {
            let caller = api::names::shown(&caller);
            return Err(refused("child_undeclared", format!("{caller}/{function} names a model for {requested_pkg}/{entrypoint}. A package can only hand on a model it was given.")));
        }

        // As the caller's manifest lists it, else as its run came with it, else as it's installed.
        let listed = |key: &str| matched_declared_call.and_then(|call| call[key].as_str()).map(str::trim).filter(|said| !said.is_empty());
        let came = came_with(&context.releases, &requested_pkg, listed("release"), listed("release_digest")).cloned().unwrap_or_default();
        let first = |listed: Option<&str>, came: &str, target: &Option<String>| {
            listed.into_iter().chain([came]).chain(target.as_deref()).find(|said| !said.trim().is_empty()).map(str::to_owned)
        };
        let pinned_release = first(listed("release"), &came.release, &target.release);
        let pinned_digest = first(listed("release_digest"), &came.digest, &target.digest);
        let expected_schema_hash = matched_declared_call
            .and_then(|c| c.get("schema_hash").and_then(Value::as_str))
            .and_then(api::registry::normalize_schema_hash)
            .or_else(|| {
                target
                    .expected_schema_hash
                    .as_deref()
                    .and_then(api::registry::normalize_schema_hash)
            });

        // Resolve child uniformly across: (1) own package, (2) actor-installed package (`.wasm` or
        // native), (3) built-in package (using pre-cached descriptor, `cl-1495`), and (4) declared
        // registered release.
        let same_package = requested_pkg == caller_pkg
            && pinned_release
                .as_deref()
                .is_none_or(|rel| rel == installed_parent.release);

        // An installation with the same name must not shadow a compiled dependency.
        let installed = if same_package || compiled_caller.is_some() {
            None
        } else {
            self.resolve_actor_installed_callee(
                actor,
                &requested_pkg,
                entrypoint,
                target.installation.as_deref(),
                pinned_release.as_deref(),
                pinned_digest.as_deref(),
            )?
        };
        let (installed_package, callee_interface, child_source, child_application) = if same_package {
            let view = self.callee_view(installed_parent, &target.application)?;
            (
                view.package,
                Arc::new(parent_interface),
                Source::Installation(context.installation.clone()),
                target.application.clone(),
            )
        } else if let Some(found) = installed {
            let iface: Value = serde_json::from_slice(&found.interface).map_err(|_| {
                refused(
                    "package_interface_invalid",
                    "The cached package metadata on this machine is corrupted. Retry the run to refresh it.",
                )
            })?;
            let alias = found.alias.clone();
            (
                found.package,
                Arc::new(iface),
                Source::Installation(alias),
                String::new(),
            )
        } else if let Some(builtin) = api::builtins::find(&requested_pkg)
            .or_else(|| api::builtins::find_by_application(&target.application))
        {
            let cached = builtin.cached_descriptor();
            let entry = api::interface::entrypoint(&cached.interface, entrypoint).ok_or_else(|| {
                refused(
                    "invalid_entrypoint",
                    format!("{} has no function called {entrypoint:?}.", builtin.package),
                )
            })?;
            public_root(entry)?;
            let src = Source::Release {
                package: builtin.package.to_owned(),
                release: api::release().to_owned(),
                digest: pinned_digest.unwrap_or_default(),
                card: String::new(),
            };
            (
                builtin.package.to_owned(),
                Arc::clone(&cached.interface),
                src,
                String::new(),
            )
        } else if matched_declared_call.is_some() {
            let src = Source::Release {
                package: requested_pkg.clone(),
                release: pinned_release.unwrap_or_default(),
                digest: pinned_digest.unwrap_or_default(),
                card: came.card,
            };
            (
                requested_pkg,
                Arc::new(serde_json::json!({})),
                src,
                String::new(),
            )
        } else {
            return Err(refused(
                "child_undeclared",
                format!(
                    "package {requested_pkg} is not a built-in, is not installed for this actor, and is not declared in manifest calls"
                ),
            ));
        };
        let prefix = format!("{entrypoint}.");
        let mut spec = Spec {
            local_private: self.service.engine.private_storage(parent)?,
            remove: false,
            warm: false,
            set: None,
            parent: parent.into(),
            source: child_source,
            entrypoint: entrypoint.into(),
            input,
            inputs,
            models: if compiled_caller.is_some() {
                external_choices(&context.models, &installed_package, &callee_interface, entrypoint)
            } else {
                child_choices(&context.models, &installed_package, &callee_interface, entrypoint)
            },
            attention_kernel: context.attention_kernel,
            attention_capture: context.attention_capture,
            downloads: Default::default(),
            project_scope: context.project_scope,
            calls: context.releases,
            // The caller's count caps a child's group, else the GPUs its root took; the child's own
            // declaration picks within it.
            gpus: match context.gpus {
                0 => self.root_width(parent),
                gpus => gpus,
            },
            // The asked lane follows the main model into the package's own children (long_form's
            // segments); another package's model (qwen-image-2 for references) takes its default.
            lane: if installed_package == caller { context.lane.clone() } else { String::new() },
            priority: parent_exec.invocation.priority,
            hub: context.hub,
            providers: context.providers,
            tensorfs: context.tensorfs,
            weights_destination: String::new(),
            owner: context.owner,
            application: child_application,
            expected_schema_hash,
            digest: digest.into(),
            // It uploads no model: it has no destination.
            by_owner: false,
            journaled: vec![],
        };
        // Both demand and prefetch overlay the call's choices on the same inherited ones. One
        // naming a model replaces the slot's; one of LoRAs alone keeps the slot's model and stacks
        // them after its LoRAs: the same LoRA again takes the new strength, and strength 0 drops
        // it. Declaration and data-access validation stay in the existing resolver.
        for choice in passed {
            let Some(path) = addressed(&choice.parameter, &installed_package, &callee_interface)
                .filter(|path| path.starts_with(&prefix))
            else {
                crate::private_io::warning(&self.service.engine, parent, format_args!("{installed_package}: a call's model choice {} names no slot of {entrypoint}: ignored", choice.parameter));
                continue;
            };
            let prior = spec.models.iter().position(|prior| prior.parameter == path).map(|at| spec.models.remove(at));
            let names_model = !choice.model.is_empty() || choice.manifest.is_some() || !choice.source.is_empty();
            let mut chosen = match prior {
                Some(prior) if !names_model => prior,
                _ => stored::ModelChoice { parameter: path, adapters: vec![], ..choice.clone() },
            };
            for adapter in &choice.adapters {
                let named = |held: &&mut stored::DownloadAdapterRef| {
                    stored::DownloadAdapterRef { strength: adapter.strength.clone(), ..(*held).clone() } == *adapter
                };
                match chosen.adapters.iter_mut().find(named) {
                    Some(held) => held.strength = adapter.strength.clone(),
                    None => chosen.adapters.push(adapter.clone()),
                }
            }
            chosen.adapters.retain(|adapter| adapter.strength != "0");
            spec.models.push(chosen);
        }
        Ok(spec)
    }

    /// Whether `installed` is a built-in's. It may be from before an update: preparing the built-in's release finds it, or
    /// brings it up to date.
    fn is_builtin(&self, installed: &Installation) -> bool {
        self.service.catalog.record(&installed.generation).is_ok_and(|held| held.builtin())
    }

    /// Whether `installed` is the release that a call pins, by the checked release beside it.
    fn is_pinned(&self, installed: &Installation, digest: Option<&str>) -> bool {
        let released = || crate::published::release_digest(&self.service.catalog.directory(&installed.generation).ok()?);
        digest.is_none_or(|digest| released().as_deref() == Some(digest))
    }

    /// Resolve an actor-owned installed package matching `requested_pkg` and optional
    /// `pinned_release`, verifying the target `entrypoint` exists and is public (`!internal`).
    fn resolve_actor_installed_callee(
        &self,
        actor: &str,
        requested_pkg: &str,
        entrypoint: &str,
        preferred_alias: Option<&str>,
        pinned_release: Option<&str>,
        pinned_digest: Option<&str>,
    ) -> Result<Option<Installation>, Refused> {
        let mut candidates: Vec<Installation> = Vec::new();
        if let Some(alias) = preferred_alias.filter(|a| !a.is_empty()) {
            if let Some(inst) = self.service.engine.installation(actor, alias)? {
                candidates.push(inst);
            }
        }
        for inst in self.service.engine.installations(actor)? {
            if !candidates.iter().any(|c| c.alias == inst.alias) {
                candidates.push(inst);
            }
        }
        for inst in candidates {
            if canonical_child_package(&inst.package) != requested_pkg {
                continue;
            }
            if let Some(rel) = pinned_release {
                if inst.release != rel {
                    continue;
                }
            }
            if self.is_builtin(&inst) || !self.is_pinned(&inst, pinned_digest) {
                continue;
            }
            let Ok(iface) = serde_json::from_slice::<Value>(&inst.interface) else {
                continue;
            };
            let Some(entry) = api::interface::entrypoint(&iface, entrypoint) else {
                continue;
            };
            public_root(entry)?;
            return Ok(Some(inst));
        }
        Ok(None)
    }

    /// `model_prefetch`: an acknowledged hint about a future child call. Engine resolves
    /// its models, downloading behind every download a call waits on, and asks the GPU pool
    /// to prewarm a Runtime construction when admitted.
    pub(crate) fn prefetch(
        self: &Arc<Self>, parent: &Execution, target: &ChildTarget, entrypoint: &str,
        passed: Vec<stored::ModelChoice>,
    ) -> Result<(), Refused> {
        let scope = self.service.engine.private_storage(&parent.id)?;
        if crate::private_io::current() != scope {
            return crate::private_io::within(scope, || self.prefetch(parent, target, entrypoint, passed));
        }
        let actor = parent.submission.as_ref().map(|s| s.actor.clone()).unwrap_or_default();
        let spec = self.child_spec(&actor, &parent.id, target, entrypoint,
            json!({}), vec![], "", &passed)?;
        let Some(gpu) = self.service.gpu() else {
            return Ok(());
        };
        // Downloads may outlast the hint's GPU phase; the GPU load waits for its root's lane.
        let root_seq = parent.root_seq();
        let root_key = self.service.engine.root_key(root_seq);
        let family_key = parent.family().map(|fam| self.service.engine.run_key(fam));
        let owner = parent.id.clone();
        let (runs, entrypoint) = (self.clone(), entrypoint.to_string());
        let application = spec.application.clone();
        let vault_scope = root_key.scope.clone();
        let started = std::thread::Builder::new().name("child-prefetch".into()).spawn(move || crate::sealed_vault::within_optional_scope(vault_scope, || crate::private_io::within(spec.local_private.clone(), || {
            let prepared = (|| {
                    let (held, release) = match &spec.source {
                        Source::Installation(alias) => {
                            let held = match runs.service.engine.installation(&actor, alias)? {
                                Some(installed) => Some(runs.callee_view(installed, &spec.application)?),
                                None => None,
                            };
                            (held, None)
                        }
                        Source::Release { package, release, digest, card } => (
                            None,
                            Some((package.clone(), release.clone(), digest.clone(), card.clone())),
                        ),
                        Source::Models => return Err(refused("invalid_request", "prefetch requires a runnable package")),
                    };
                    let (hub, models) = (spec.hub.clone(), spec.models.clone());
                    runs.resolve(&actor, "", held, release, hub, &runs.asker("", &spec), &spec.entrypoint, &models, &spec.lane, &Value::Null, None, None)
                })();
            match prepared {
                Ok(crate::published::Prepared { installation, plan: Some(plan), held: resolved, holds: prepared_holds, .. }) if plan.degree > 0 && !plan.slots.is_empty() => {
                    // A called function's own rules read its own request, which only its call brings: none answers here.
                    let interface: Value = serde_json::from_slice(&installation.interface).unwrap_or_default();
                    let wants = needs::wants(&interface, &[], &entrypoint, &needs::Answers::default());
                    match runs.service.catalog.resolve(&installation.generation)
                        .and_then(|held| held.application(&application)) {
                        Ok(held) => {
                            // Its call's place (`call_order`), under the child's access.
                            let hub = spec.hub.clone().or_else(|| runs.own_hub.clone());
                            let order = if family_key.is_some() { crate::origin::priority::STARTED } else { root_seq };
                            let fetch = crate::access::Fetch::new(runs.publisher.machine().clone(), hub, order);
                            fetch.hold(resolved);
                            fetch.hold_pins(prepared_holds);
                            // What the call it names needs comes now, at its run's place in the download line (cl-1102): its run
                            // said it will call it (H3's `prefetch(ref2va_segment)` while a text-only segment renders), and nothing
                            // was wanted for it until its call came. No one waits on it yet.
                            if let Err(refusal) = runs.want_reads(&owner, false, &fetch, &plan.needs(&wants), false) {
                                crate::private_io::warning(&runs.service.engine, &owner, format_args!("prefetch of {entrypoint}: its weights aren't fetched ahead: {}", refusal.message));
                            }
                            gpu.prefetch(&runs.service.engine, held, plan, (root_key.clone(), family_key.clone()), owner.clone(), fetch)
                        }
                        Err(error) => crate::private_io::warning(&runs.service.engine, &owner, format_args!("prefetch of {entrypoint}: {error}")),
                    }
                }
                Ok(_) => (),
                Err(refusal) => crate::private_io::warning(&runs.service.engine, &owner, format_args!("prefetch of {entrypoint}: {}: {}", refusal.code, refusal.message)),
            }
        })));
        if let Err(error) = started {
            tracing::warn!("prefetch of a child: {error}");
        }
        Ok(())
    }

    /// Run `id`'s function reads checkpoint `manifest`'s `components` (or explicit `object`
    /// fallback when `components` is empty; all components when both are empty) now: what of them
    /// isn't here comes at once, before every other download (`priority::EMERGENCY`, cl-966), and
    /// this returns once it has landed, so its executor reads it from disk. Nothing to fetch when
    /// it's all here or never came from a Hub. Answers it open with a live [`tensorfs::store::retention::Hold`]
    /// acquired *before* fetching, for its call to hold until its executor has it (tfs-302).
    pub(crate) fn need(
        &self,
        id: &str,
        need: &crate::device_executor::ModelNeed,
    ) -> Result<(tensorfs::store::Checkpoint, Arc<tensorfs::store::retention::Hold>), Refused> {
        let manifest = need.manifest.as_str();
        let components = need.components.as_slice();
        // Its rule said this request doesn't read it (cl-1103), so nothing of it came ahead: that rule's miss.
        let run_key = self.service.engine.run_key(id);
        let missed = self.contexts.lock().unwrap().get(&run_key).and_then(|context| {
            context.unneeded.iter().find(|(held, read, _)| held == manifest && read.as_slice() == components).map(|(_, _, parameter)| parameter.clone())
        });
        if let Some(parameter) = missed {
            self.warn(id, "needs_rule_missed", &format!("{parameter} is read, though its needs rule says this request doesn't use it, so its weights weren't fetched ahead. The rule is wrong for this request."));
        }
        let store = self.publisher.store();
        let mut checkpoint = crate::storage::checkpoint(store, manifest)?;
        let pulled_info = crate::access::hub_pull(store, checkpoint.id())?;
        let tree_doc = pulled_info
            .as_ref()
            .and_then(|pulled| store.tree(&pulled.tree).ok());
        if let Some(ref pulled) = pulled_info {
            if let Ok(with_tree) = store.at_checkpoint(&pulled.tree) {
                checkpoint = with_tree;
            }
        }
        crate::ahead::brought(store, &[(manifest.to_owned(), vec![])], false);
        let wanted = need_wanted_objects_filtered(
            &checkpoint,
            tree_doc.as_ref().map(|t| &t.files),
            need,
        )?;
        // Acquire a store Hold BEFORE downloading so GC/LRU eviction can never race the
        // arrival of emergency read-through blobs.
        let hold = crate::storage::hold_components(store, &checkpoint.id().sha256, components)
            .or_else(|_| crate::storage::hold_checkpoint(store, &checkpoint.id().sha256))?;
        let _ = hold.extend(wanted.iter().map(|o| o.sha256.clone()));
        self.publisher.machine().answers(&wanted).map_err(crate::access::failed)?;
        let absent: Vec<ObjectRef> = wanted
            .into_iter()
            .filter(|object| !store.holds(object))
            .collect();
        let Some(hub) = self.hub(id).filter(|_| !absent.is_empty()) else { return Ok((checkpoint, hold)) };
        let machine = self.publisher.machine();
        let Some(mut remote) = crate::access::remote(machine, &hub, checkpoint.id(), components)? else { return Ok((checkpoint, hold)) };
        let base_model = pulled_info
            .as_ref()
            .map_or_else(|| manifest.to_string(), |pulled| pulled.model.clone());
        let model = if components.is_empty() {
            base_model
        } else {
            format!("{base_model} ({})", components.join(", "))
        };
        let (engine, bytes, began) = (&self.service.engine, absent.iter().map(|object| object.length).sum::<u64>(), std::time::Instant::now());
        let run_stop = engine.run_stop(id);
        if run_stop.is_cancelled() {
            return Err(refused("cancelled", format!("{model}: cancelled")));
        }
        // If a component-scoped grant omits any requested object (e.g. a commit repository
        // side-file or exact object outside `components`), upgrade to a commit-level grant while
        // still downloading ONLY `absent` (zero Hub server changes required).
        if !need.objects.is_empty() && !components.is_empty() {
            if let Ok(Some(listing)) = machine.listing(&remote, &run_stop) {
                let listed: std::collections::HashSet<&str> = listing
                    .objects
                    .iter()
                    .map(|l| l.object.sha256.as_str())
                    .collect();
                if absent.iter().any(|o| !listed.contains(o.sha256.as_str())) {
                    if let Some(commit_remote) = crate::access::remote(machine, &hub, checkpoint.id(), &[])? {
                        remote = commit_remote;
                    }
                }
            }
        }
        crate::reclaim::agreed(store, engine, id, &crate::reclaim::Coming::of(store, &machine.to_come(absent.clone()).map_err(crate::access::failed)?)).map_err(roomless)?;
        crate::private_io::info(engine, id, format_args!("emergency: {model} is read now, before every other download: {}", crate::reclaim::size(bytes)));
        // What it waits on shows on its run and its root's, as a run's own weights do, while it lands (tfs-300, LAB2-47829: an
        // edit's prompt enhancer, 10 GiB on demand, showed as its stage with no progress for 2 minutes).
        let progress_stop = Stop::default();
        let vault_scope = crate::sealed_vault::current_scope();
        let private = crate::private_io::current();
        let fetched = std::thread::scope(|scope| {
            scope.spawn(|| {
                crate::sealed_vault::within_optional_scope(vault_scope, || {
                    crate::private_io::within(private, || {
                        let root = engine.get(id).ok().map(|record| record.invocation.root).filter(|root| !root.is_empty() && root.as_str() != id);
                        // The machine's download of it, waited on under its root, the run its caller knows (cl-1205).
                        let wait = crate::activity::wait(crate::activity::Kind::Download, &model, engine.run_name(root.as_deref().unwrap_or(id)).sent_as());
                        wait.objects(machine, &remote, &absent);
                        let waits = std::collections::BTreeMap::from([(model.clone(), wait)]);
                        let tell = |waits: Option<crate::journal::Waits>| {
                            for run in root.iter().map(String::as_str).chain([id]) {
                                if let Err(error) = engine.observe_waits(run, waits.clone()) {
                                    crate::private_io::failed(&engine, run, "what it waits on to read now", &error);
                                }
                            }
                        };
                        loop {
                            let states = machine.fetching(&remote, &absent);
                            let done: u64 = (absent.iter().zip(states))
                                .map(|(object, state)| match store.placed(object) {
                                    true => object.length,
                                    false => state.map_or(0, |state| state.reached.min(object.length)),
                                })
                                .sum();
                            waits.values().for_each(crate::activity::Waiting::look);
                            tell(crate::access::waits_of(&waits, bytes.saturating_sub(done)));
                            if !progress_stop.sleep(std::time::Duration::from_millis(250)) {
                                break;
                            }
                        }
                        tell(None);
                    })
                })
            });
            let mut key_objects: Vec<String> = absent.iter().map(|o| o.sha256.clone()).collect();
            key_objects.sort();
            key_objects.dedup();
            let fetch_key = NeedFetchKey {
                origin: model.to_owned(),
                objects: key_objects,
            };
            let fetch_machine = Arc::clone(machine);
            let fetch_remote = remote.clone();
            let fetch_absent = absent.clone();
            let fetched = self.need_fetches.fetch_or_join(
                fetch_key,
                &run_stop,
                move |stop| {
                    fetch_machine
                        .weights(&fetch_remote, &fetch_absent, crate::origin::priority::EMERGENCY, &stop)
                        .map(|_| ())
                },
            );
            progress_stop.cancel();
            fetched
        });
        fetched.map_err(|(code, msg)| refused(code, format!("{model}: {msg}")))?;
        let seconds = began.elapsed().as_secs_f64();
        crate::private_io::info(engine, id, format_args!("emergency: {model} is here: {} in {seconds:.1} s", crate::reclaim::size(bytes)));
        Ok((checkpoint, hold))
    }

    /// Observe required-input readiness without consuming the existing fetch owner. None: this engine didn't prepare the run.
    pub(crate) fn source_ready(&self, key: &RunKey) -> Option<crate::access::Ready> {
        self.contexts.lock().unwrap().get(key)
            .map(|context| context.ahead.as_ref().map_or(crate::access::Ready::Yes, |fetch| fetch.ready()))
    }

    /// The fetches a run's preparation started, for its call to end once its executor asks.
    pub(crate) fn ahead(&self, id: &str) -> Option<Arc<crate::access::Fetch>> {
        let key = self.service.engine.run_key(id);
        self.contexts.lock().unwrap().get_mut(&key).and_then(|context| context.ahead.take())
    }

    /// The run's TensorFS options for its executors: its Hub through the gateway when it reads
    /// there under its signer's run capability, so they hold no token of the Hub's (cl-675).
    pub(crate) fn tensorfs(&self, id: &str) -> Option<api::machine::TensorFSOptions> {
        let key = self.service.engine.run_key(id);
        let contexts = self.contexts.lock().unwrap();
        let context = contexts.get(&key)?;
        let options = context.tensorfs.clone()?;
        let Some(capability) = context.hub.as_ref().and_then(|hub| hub.capability_at(&options.endpoint)) else {
            return Some(options);
        };
        match crate::gateway::url() {
            Ok(endpoint) => Some(api::machine::TensorFSOptions { endpoint, token: capability.secret().into(), ..Default::default() }),
            Err(error) => {
                tracing::warn!("the Hub gateway: {error}");
                Some(options)
            }
        }
    }

    /// A run's weights output, the commit `tree` its Runtime wrote here, as a new commit of its
    /// weights destination in lane `lane` (the output's name): that commit; none when the run
    /// has no Hub destination.
    pub(crate) fn publish(&self, id: &str, tree: &str, lane: &str) -> Result<Option<(String, ObjectRef)>, Refused> {
        let key = self.service.engine.run_key(id);
        let (destination, options, hub) = {
            let contexts = self.contexts.lock().unwrap();
            let Some(context) = contexts.get(&key) else { return Ok(None) };
            let destination = context.weights_destination.trim_start_matches("model://").to_owned();
            if destination.is_empty() || destination.starts_with("local/") {
                return Ok(None);
            }
            let options = context.tensorfs.clone().ok_or_else(|| refused("upload_endpoint_absent",
                format!("uploading to {destination} takes the run's TensorFS endpoint, and it carries none")))?;
            (destination, options, context.hub.clone())
        };
        // The Runtime wrote it where the run writes: a project's run in its project's own store (`store_for`), not the machine's.
        let store = self.service.engine.store_for(id).map_err(|e| refused("checkpoint_absent", e.to_string()))?;
        let tree = crate::storage::held(&store, tree).map_err(|e| refused("checkpoint_absent", format!("{tree}: {e}")))?;
        let parsed = store.tree(&tree).map_err(|e| refused("checkpoint_invalid", e.to_string()))?;
        let header = parsed.header().map_err(|e| refused("checkpoint_invalid", e.to_string()))?.1.clone();
        let files = parsed.repo_files().map(|(p, r)| (p.to_owned(), r.clone())).collect();
        let engine = self.service.engine.clone();
        let run = id.to_string();
        let stage = format!("uploading {lane} to {destination}");
        // Byte counts arrive per chunk: a new stage and a finished count show at once, bytes at
        // most 4 times a second.
        let last = std::sync::Mutex::new((String::new(), std::time::Instant::now()));
        let observe = |stage: &str, done: u64, total: u64| {
            {
                let mut last = last.lock().unwrap();
                if last.0 == stage && last.1.elapsed() < std::time::Duration::from_millis(250) && (total == 0 || done < total) {
                    return;
                }
                *last = (stage.to_string(), std::time::Instant::now());
            }
            let detail = json!({"stage": stage, "bytes_done": done, "bytes_total": total});
            let _ = engine.observe_progress_detail(&run, detail.to_string());
        };
        let cancelled = || engine.is_canceled(&run);
        let control = tensorfs::fetch::UploadControl {
            cancelled: &cancelled,
            progress: &|done, total| observe(&stage, done, total),
            retrying: &|line| observe(&format!("{stage}: {line}"), 0, 0),
            commit: &|| !cancelled(),
        };
        let uploaded = upload(&options, hub.as_ref(), &destination, lane, &header, &files, &store, &control, &Stop::default())
            .map_err(|error| match cancelled() {
                true => refused(crate::published::CANCELED, "the upload was canceled before its commit; admitted objects remain available"),
                false => error,
            })?;
        Ok(Some((destination, uploaded.checkpoint)))
    }

    /// The Hub a run reads and writes: its own access, else the machine's.
    pub(crate) fn hub(&self, id: &str) -> Option<hub::Source> {
        let key = self.service.engine.run_key(id);
        let context = self.contexts.lock().unwrap().get(&key).and_then(|c| c.hub.clone());
        context.or_else(|| self.own_hub.clone())
    }

    /// A run ended: its children prepare no more, and its access is forgotten.
    pub(crate) fn end(&self, key: &RunKey) {
        self.contexts.lock().unwrap().remove(key);
    }
}

/// Resolve the exact set of objects to fetch for a `Request::ModelNeed`, validating explicit
/// `need.objects` digests against the checkpoint's authoritative closure (header objects +
/// commit `repo_files`) so selective/side-file fetches never round-trip lossy `Selection` specs
/// (`tfs-313` / TV-3), while preserving exact legacy behavior when `need.objects` is empty.
fn need_wanted_objects_filtered(
    checkpoint: &tensorfs::store::Checkpoint,
    tree_files: Option<&std::collections::BTreeMap<String, ObjectRef>>,
    need: &crate::device_executor::ModelNeed,
) -> Result<Vec<ObjectRef>, Refused> {
    if need.objects.is_empty() {
        return Ok(need_wanted_objects(checkpoint, &need.components, &need.object));
    }
    let header = checkpoint.header();
    let repo_map = tree_files.unwrap_or_else(|| checkpoint.repo_files());
    let mut closure: HashMap<&str, &ObjectRef> = HashMap::new();
    for obj in header.objects().chain(repo_map.values()) {
        closure.entry(obj.sha256.as_str()).or_insert(obj);
    }
    let mut wanted = Vec::with_capacity(need.objects.len());
    let mut seen = BTreeSet::new();
    for raw in &need.objects {
        let sha = raw.trim().strip_prefix("sha256:").unwrap_or(raw.trim());
        let Some(&obj) = closure.get(sha) else {
            return Err(refused(
                "model_fetch_failed",
                format!(
                    "requested object {sha:?} is not in checkpoint {}'s closure",
                    checkpoint.id().id()
                ),
            ));
        };
        if seen.insert(obj.sha256.as_str()) {
            wanted.push(obj.clone());
        }
    }
    Ok(wanted)
}

/// Resolve the exact set of objects to fetch for a `Request::ModelNeed(manifest, components, object)`:
/// - If `components` is empty and `object` names a specific digest, fetch ONLY that object (lookup
///   in `checkpoint.header().objects()`) so an unowned object miss never pulls unrelated trunks.
/// - If `components` is non-empty, fetch the entire requested component(s) (+ companion weightless
///   tokenizer/processor assets via `storage::chunks`), plus `object` if explicitly given and not
///   already included.
/// - If both `components` and `object` are empty, fetch every object of `checkpoint` (legacy full
///   checkpoint need).
fn need_wanted_objects(
    checkpoint: &tensorfs::store::Checkpoint,
    components: &[String],
    object: &str,
) -> Vec<ObjectRef> {
    let want_sha = object.trim().strip_prefix("sha256:").unwrap_or(object.trim());
    if components.is_empty() && !want_sha.is_empty() {
        return checkpoint
            .header()
            .objects()
            .find(|o| o.sha256 == want_sha)
            .cloned()
            .into_iter()
            .collect();
    }
    let mut wanted = crate::storage::chunks(checkpoint, components);
    if !want_sha.is_empty() && !wanted.iter().any(|o| o.sha256 == want_sha) {
        if let Some(found) = checkpoint.header().objects().find(|o| o.sha256 == want_sha) {
            wanted.push(found.clone());
        }
    }
    wanted
}

#[cfg(test)]
mod model_need_tests {
    use super::*;
    use std::collections::BTreeMap;
    use tensorfs::format::{Body, ClassRef, Component, ComponentV2, Config, Dtype, GroupKind, GroupMeta, Header, Location, Tensor};

    /// cl-1650: a project's folder goes once a run of it is accepted, as that prepares. Nothing holds the run, and the project's next
    /// opening takes it up.
    #[cfg(unix)]
    #[test]
    fn a_run_that_cannot_be_prepared_waits_for_its_project() {
        use crate::execution::tests::Silent;
        let dir = tempfile::tempdir().unwrap();
        let view = platform::durable::canonical(dir.path()).unwrap().join("project");
        std::fs::create_dir(&view).unwrap();
        let project = api::machine::LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: view.clone(), ordinary: true };
        let marker = api::machine::LocalPrivateMarker { format_version: 1, storage: project.clone(), token: "a".repeat(64) };
        let (at, held) = (view.join(api::machine::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap());
        std::fs::write(&at, &held).unwrap();
        let runs = Arc::new(read::lease_tests::test_runs_and_pool(dir.path()).0);
        let engine = &runs.service.engine;
        let opens = || open_private(&runs, &project, &marker.token, "actor").unwrap();
        opens();
        let accepted = || engine.read_journal(|journal| journal.private_active_ids(&project.project_id)).unwrap();
        // Whoever asks the folder waits for its answer here, until the run is accepted. One that got all its answers before that has ended, or
        // was refused as two shared one, and another is sent.
        let silent = Silent::at(&view);
        let goes = |n: usize| std::thread::scope(|threads| {
            let spec = Spec { local_private: Some(project.clone()), journaled: b"{}".to_vec(), ..asked_of("", json!({}), &[], (true, "")) };
            let sent = threads.spawn(|| crate::private_io::within(Some(project.clone()), || runs.submit("actor", &format!("run{n}"), spec)).map(drop));
            let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let caught = loop {
                assert!(std::time::Instant::now() < until, "nobody asks for the folder of a run that was accepted");
                match silent.looks() {
                    Ok(_asks) if !accepted().is_empty() => {
                        std::fs::remove_file(&at).unwrap();
                        break true;
                    }
                    Ok(mut asks) => {
                        silent.again();
                        std::io::Write::write_all(&mut asks, &held).unwrap();
                    }
                    Err(_) if sent.is_finished() && accepted().is_empty() => break false,
                    Err(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
                }
            };
            let _ = sent.join().unwrap();
            caught
        });
        assert!((0..100).any(goes), "each run ended before its folder went");
        let run = accepted().remove(0);
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while engine.owns_key(&engine.run_key(&run)) {
            assert!(std::time::Instant::now() < until, "something holds it");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        std::fs::write(&at, &held).unwrap();
        // Taken up, it ends: nothing it was sent with says what to run. One that opens the project just as the run is let go finds it open, and
        // the next one takes the run up.
        while engine.get(&run).unwrap().state != crate::journal::State::Failed {
            assert!(std::time::Instant::now() < until, "nothing took it up: {:?}", engine.get(&run).unwrap().state);
            opens();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// A run that comes again under its id, while it goes on or once it has ended, is the one that's here: nothing of it is prepared or made again,
    /// and what it ended with stays. Another request under that id is refused.
    #[test]
    fn a_run_that_comes_again_is_the_one_that_is_here() {
        let dir = tempfile::tempdir().unwrap();
        let (runs, pool) = read::lease_tests::test_runs_and_pool(dir.path());
        let (engine, runs) = (runs.service.engine.clone(), Arc::new(runs));
        let run = read::lease_tests::accept_claimed(&runs, "actor", "segment", 1, "", 0).id;
        let comes = |n: u64| {
            let spec = Spec { warm: false, digest: format!("sha256:{n:064x}"), ..asked_of("generate", json!({}), &[], (true, "")) };
            runs.admit("actor", vec![("segment".into(), spec)]).unwrap().remove(0).map(|(same, new)| (same.id, new)).map_err(|refused| refused.code)
        };
        let now = || engine.get(&run).map(|run| (run.state, run.revision)).unwrap();
        for ended in [false, true] {
            if ended { engine.finish(&run, read::lease_tests::empty_completed()).unwrap(); }
            let before = now();
            assert_eq!(before.0 == crate::journal::State::Completed, ended);
            assert_eq!((comes(1), now()), (Ok((run.clone(), false)), before));
            assert_eq!((comes(2).unwrap_err().to_string().as_str(), now()), ("run_id_conflict", before));
        }
        pool.stop().unwrap();
    }

    /// `package`, or H3 under that name, installed over `local/` checkpoints of one or two small tensors each: no Hub, no GPU.
    fn local_package(dir: &std::path::Path, package: &str) -> Arc<Runs> {
        std::fs::create_dir_all(dir).unwrap();
        let (runs, pool) = read::lease_tests::test_runs_and_pool(dir);
        runs.service.configure_pool(pool).unwrap();
        let store = runs.publisher.store();
        let chunk = store.put_bytes(&[0u8; 2 * 4096]).unwrap();
        // Each part's tensors are in a chunk of its own.
        let hold_as = |arch: &str, name: &str, parts: &[(&str, &[(&str, u64, u64)])]| {
            let components = (0..).zip(parts).map(|(chunk, (part, tensors))| ComponentV2 {
                component: Component {
                    name: (*part).into(),
                    class: ClassRef::new("test", "1", "Weights"),
                    tensors: (0..).zip(*tensors).map(|(n, (key, rows, columns))| {
                        let at = Location { chunk, offset: n * 4096, length: rows * columns * 4 };
                        Tensor { key: (*key).into(), dtype: Dtype::F32, shape: vec![*rows, *columns], body: Body::Data(at) }
                    }).collect(),
                    ..Default::default()
                },
                arch: arch.into(),
                groups: [(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 2 * 4096 })].into(),
                tensor_groups: vec![0; tensors.len()],
            }).collect();
            let header = Header::new_v2(vec![chunk.clone(); parts.len()], None, components, Default::default()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            crate::storage::set_local(store, name, &header, &BTreeMap::new(), "bf16").unwrap();
        };
        let hold = |name: &str, parts: &[(&str, &[(&str, u64, u64)])]| hold_as("cozy.unrecognized/1", name, parts);
        let (trunk, other) = (("blocks.0.to_q.weight", 8, 8), ("conv.weight", 4, 4));
        hold("base", &[("transformer", &[trunk]), ("transformer_ref", &[trunk]), ("vae", &[other]), ("audio_vae", &[other])]);
        hold("other", &[("text_encoder", &[other]), ("fl2va_turbo", &[other]), ("ref2va_turbo", &[other])]);
        hold("single", &[("model", &[other])]);
        hold_as("cozy.minimax_h3_image.dit/1", "h3-image-whole", &[("transformer", &[trunk]), ("vae", &[other])]);
        hold_as("cozy.minimax_h3_image.dit/1", "h3-image-halves", &[("transformer", &[trunk]), ("vae_decoder", &[other]), ("vae_encoder", &[other])]);
        hold_as("cozy.minimax_h3.dit/1", "h3-video", &[("transformer", &[trunk]), ("vae", &[other])]);
        for (name, rank) in [("look", 2), ("grain", 4)] {
            hold(name, &[("transformer", &[("blocks.0.to_q.lora_A.weight", rank, 8), ("blocks.0.to_q.lora_B.weight", 8, rank)])]);
        }
        let runtime = dir.join("gpu-worker");
        std::fs::write(&runtime, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&runtime, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let (generation, card) = ("a".repeat(32), api::builtins::find(package).or(api::builtins::find("_/minimax-h3")).unwrap().interface_value());
        let native = crate::native_executor::NativeExecutor::Strassen(runtime);
        crate::published::publish_native_generation(&dir.join("gens"), &generation, package, "0.1.0", &card, "", &native).unwrap();
        let interface = serde_json::to_vec(&runs.service.catalog.resolve(&generation).unwrap().record.interface).unwrap();
        runs.service.engine.bind_installation(Installation {
            actor: "actor".into(), alias: "held".into(), generation, package: package.into(), release: "0.1.0".into(), interface, ..Default::default()
        }).unwrap();
        Arc::new(runs)
    }

    /// The plan a run of `function` prepares, and what it warned of. It is a warm run: the same plan, without a call's staged files.
    fn prepared(runs: &Arc<Runs>, function: &str, input: Value, models: &[stored::ModelChoice]) -> Result<(Plan, String), Refused> {
        prepared_for(runs, function, input, models, (true, ""))
    }

    /// A run of `function` by the machine's owner or another caller, uploading what it makes to `destination`.
    fn asked_of(function: &str, input: Value, models: &[stored::ModelChoice], (by_owner, destination): (bool, &str)) -> Spec {
        Spec {
            local_private: None, warm: true, remove: false, set: None, parent: String::new(), source: Source::Installation("held".into()),
            entrypoint: function.into(), input, inputs: vec![], models: models.to_vec(), attention_kernel: String::new(),
            attention_capture: String::new(), downloads: Default::default(), project_scope: None, calls: Default::default(), gpus: 0, lane: String::new(),
            priority: Default::default(), hub: None, providers: Default::default(), tensorfs: None, weights_destination: destination.into(),
            owner: String::new(), by_owner, application: String::new(), expected_schema_hash: None, digest: String::new(), journaled: vec![],
        }
    }

    /// `spec` as a run, prepared.
    fn prepare(runs: &Arc<Runs>, spec: Spec) -> Result<String, Refused> {
        static RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let run = RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let run = read::lease_tests::accept_claimed(runs, "actor", &format!("run-{run}"), run, "", 0).id;
        runs.prepare("actor", &run, spec, &runs.service.engine.stoppable(&run))?;
        Ok(run)
    }

    /// `prepared`, for a caller of `asked_of`.
    fn prepared_for(
        runs: &Arc<Runs>, function: &str, input: Value, models: &[stored::ModelChoice], caller: (bool, &str),
    ) -> Result<(Plan, String), Refused> {
        let engine = &runs.service.engine;
        let plans = || engine.planned(|at| crate::plans::all(at, "actor", "held")).unwrap();
        let before: Vec<String> = plans().into_iter().map(|plan| plan.id).collect();
        let run = prepare(runs, asked_of(function, input, models, caller))?;
        let plan = plans().into_iter().find(|plan| !before.contains(&plan.id)).expect("a plan of its own");
        let said = engine.logs(&run).unwrap().iter().map(|line| String::from_utf8_lossy(&line.product).into_owned()).collect();
        Ok((serde_json::from_slice(&plan.document).unwrap(), said))
    }

    fn local_choice(parameter: &str, model: &str, loras: &[&str]) -> stored::ModelChoice {
        let lora = |name: &&str| stored::DownloadAdapterRef { model: format!("local/{name}"), strength: "1".into(), ..Default::default() };
        let model = if model.is_empty() { String::new() } else { format!("local/{model}") };
        stored::ModelChoice { parameter: parameter.into(), model, adapters: loras.iter().map(lora).collect(), ..Default::default() }
    }

    /// Each slot of `plan` its LoRAs adapt: the slot, the LoRAs and the components they adapt.
    fn composed(plan: &Plan) -> Vec<(&str, Vec<&str>, Vec<&str>)> {
        plan.slots.iter().filter_map(|slot| {
            let adapted = slot.adapted.as_ref()?;
            Some((
                slot.binding.model_parameter_name.as_str(),
                adapted.adapters.iter().map(|lora| lora.model.as_str()).collect(),
                adapted.adapters.iter().flat_map(|lora| &lora.components).map(String::as_str).collect(),
            ))
        }).collect()
    }

    /// cr-760: with an empty store, 38 GB came first and the package's no after them. In a process of its own: a process declares its
    /// local origins once.
    #[test]
    fn what_a_package_refuses_asks_nothing_of_the_hub() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "runs::model_need_tests::refused_before_the_hub", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let said = [ran.stdout, ran.stderr].map(|said| String::from_utf8_lossy(&said).into_owned()).concat();
        assert!(ran.status.success() && said.contains("1 passed"), "{said}");
    }

    #[ignore = "run by what_a_package_refuses_asks_nothing_of_the_hub"]
    #[test]
    fn refused_before_the_hub() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        api::builtins::asked_through(|package, _, _, request| (package == "_/ltx-2.5" && request["duration_s"] == 20).then(|| "up to 12 seconds".into()));
        let hub = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        // Its connections count, whatever is said on them.
        let (origin, asked) = (format!("http://{}", hub.local_addr().unwrap()), Arc::new(AtomicUsize::new(0)));
        tensorfs::fetch::declare_local([&origin]).unwrap();
        std::thread::spawn({
            let asked = asked.clone();
            move || hub.incoming().for_each(|_| _ = asked.fetch_add(1, Ordering::SeqCst))
        });
        let dir = tempfile::tempdir().unwrap();
        let (runs, pool) = read::lease_tests::test_runs_and_pool(dir.path());
        runs.service.configure_pool(pool).unwrap();
        let runs = Arc::new(runs);
        // A guess ahead of its render, which a rental would download for, is asked about as the run itself is.
        for (at, id) in (1..).zip(["sent", "cozy:prepare:guess"]) {
            let source = Source::Release { package: "_/ltx-2.5".into(), release: String::new(), digest: String::new(), card: String::new() };
            let hub = Some(hub::Source::new(&origin, None, None).unwrap());
            let request = json!({"prompt": "Rain.", "resolution": "1080p", "duration_s": 20});
            let spec = Spec { source, hub, warm: false, ..asked_of("generate", request, &[], (true, "")) };
            let run = read::lease_tests::accept_claimed(&runs, "actor", id, at, "", 0).id;
            let no = runs.prepare("actor", &run, spec, &runs.service.engine.stoppable(&run)).map(drop).unwrap_err();
            assert_eq!((no.code, no.message.as_str(), asked.load(Ordering::SeqCst)), ("invalid_request", "up to 12 seconds", 0), "{id}");
        }
    }

    /// cr-760: a field that there isn't is refused by Cozy as it was before anybody asked the package, not in the package's words.
    #[test]
    fn a_field_that_does_not_exist_is_refused_in_the_same_words() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let request = json!({"prompt": "Rain.", "nonsense": 1});
        let interface = api::builtins::find("_/minimax-h3").unwrap().interface_value();
        let entry = api::interface::entrypoint(&interface, "generate").unwrap();
        let today = inputs::validate_and_normalize_request_with_interface(Some(&interface), entry, Some("_/minimax-h3"), &mut request.clone(), &[]).unwrap_err();
        assert_eq!(request_refused("_/minimax-h3", "generate", "", &request, &[]), None);
        let mut models = vec![local_choice("text_encoder", "other", &[]), local_choice("turbo_lora", "other", &[])];
        models.extend(["fl2va_segment.models.base_model", "ref2va_segment.models.base_model"].map(|slot| local_choice(slot, "base", &[])));
        let refused = prepare(&runs, Spec { warm: false, ..asked_of("generate", request, &models, (true, "")) }).unwrap_err();
        assert_eq!((refused.code, refused.message), (today.code, today.message));
    }

    /// cl-1671: a run, or a call whose caller goes on, is canceled while it's prepared, after the last look at its stop. Its preparation ends
    /// all the same, and nothing is held for it.
    #[test]
    fn a_run_canceled_as_it_was_prepared_holds_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/qwen4");
        let engine = &runs.service.engine;
        let held = |id: &str| runs.contexts.lock().unwrap().contains_key(&engine.run_key(id));
        let model = crate::storage::local(runs.publisher.store(), "local/other").unwrap().unwrap().header;
        let spec = || {
            let manifest = Some(stored::Ref { digest: crate::products::unhex(&model.sha256).unwrap(), length: model.length });
            Spec { warm: false, ..asked_of("ask", json!({"prompt": "Hello"}), &[stored::ModelChoice { manifest, ..local_choice("model", "", &[]) }], (true, "")) }
        };
        let goes = prepare(&runs, spec()).unwrap();
        assert!(held(&goes));

        let caller = engine.get(&goes).unwrap();
        let accepting = crate::journal::Accepting { id: "canceled", digest: "sha256:canceled", invocation: caller.invocation.clone(), objects: &[], spec: b"{}" };
        let run = engine.accept_runs("actor", vec![accepting], false).unwrap().remove(0).unwrap().0;
        let invocation = crate::journal::Invocation { parent: goes.clone(), root: goes.clone(), ..caller.invocation.clone() };
        let call = engine.accept_child("actor", "call", "sha256:call", invocation, &caller, Some(crate::journal::PREPARING)).unwrap().0;
        for id in [&run.id, &call.id] {
            assert_eq!(engine.get(id).unwrap().waiting_reason.as_deref(), Some(crate::journal::PREPARING));
            engine.cancel(id, "actor").unwrap();
            runs.prepare("actor", id, spec(), &engine.stoppable("nobody stops it")).unwrap();
            assert_eq!((engine.get(id).unwrap().state, held(id)), (crate::journal::State::Canceled, false));
        }
        assert!(held(&goes));
    }

    /// The same checkpoint with another of its parts chosen is another plan and another memo, however short ago the last run was.
    #[test]
    fn a_run_with_another_part_chosen_takes_no_kept_plan() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/qwen4");
        let held = crate::storage::local(runs.publisher.store(), "local/other").unwrap().unwrap().header;
        let ask = |parts: &[&str]| {
            let manifest = Some(stored::Ref { digest: crate::products::unhex(&held.sha256).unwrap(), length: held.length });
            let components = parts.iter().map(|part| part.to_string()).collect();
            prepared(&runs, "ask", json!({"prompt": "Hello"}), &[stored::ModelChoice { manifest, components, ..local_choice("model", "", &[]) }]).unwrap().0
        };
        let plans = [ask(&[]), ask(&["text_encoder"]), ask(&["ref2va_turbo"])];
        assert_eq!(plans[0].slots[0].binding.components.len(), 3);
        assert_eq!([1, 2].map(|n: usize| plans[n].slots[0].binding.components.concat()), ["text_encoder", "ref2va_turbo"]);
        let memos: BTreeSet<String> = plans.iter().map(|plan| call_memo::models(Some(plan), &[]).to_string()).collect();
        assert_eq!(memos.len(), plans.len());
    }

    /// The machine stops while its Hub is asked for a LoRA's strength: no later run gets the 1 that stands in for an unread one.
    #[test]
    fn a_strength_the_stop_left_unread_is_read_again() {
        use std::io::{Read as _, Write as _};
        let dir = tempfile::tempdir().unwrap();
        let hub = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let source = hub::Source { origin: format!("http://{}", hub.local_addr().unwrap()), ca_der: None, capability: None, local: Default::default(), known_as: String::new() };
        let (ask, asked) = std::sync::mpsc::channel();
        std::thread::spawn(move || for (nth, socket) in hub.incoming().enumerate() {
            let (mut socket, ask) = (socket.unwrap(), ask.clone());
            std::thread::spawn(move || {
                let mut head = [0; 4096];
                while let Ok(1..) = socket.read(&mut head) {
                    let _ = ask.send(());
                    if nth > 0 {
                        let card = r#"{"model": {"org": "author", "name": "look", "strength": 0.5}}"#;
                        write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{card}", card.len()).unwrap();
                    }
                }
            });
        });
        let spec = |runs: &Arc<Runs>| {
            let store = runs.publisher.store();
            let look = crate::storage::local(store, "local/look").unwrap().unwrap();
            crate::held_models::Pulled { model: "author/look".into(), release: "0.1.0".into(), lane: "bf16".into(), tree: look.tree.clone() }.record(store, "https://hub.example", true).unwrap();
            let mut models = vec![local_choice("text_encoder", "other", &[]), local_choice("turbo_lora", "other", &[])];
            models.extend(["fl2va_segment.models.base_model", "ref2va_segment.models.base_model"].map(|slot| local_choice(slot, "base", &[])));
            models[2].adapters = vec![stored::DownloadAdapterRef { manifest: look.header.id(), ..Default::default() }];
            Spec { hub: Some(source.clone()), ..asked_of("generate", json!({}), &models, (true, "")) }
        };
        let strengths = |runs: &Arc<Runs>| -> Vec<f64> {
            let plans = runs.service.engine.planned(|at| crate::plans::all(at, "actor", "held")).unwrap();
            let plans = plans.iter().map(|plan| serde_json::from_slice::<Plan>(&plan.document).unwrap());
            plans.flat_map(|plan| plan.slots).filter_map(|slot| slot.adapted).flat_map(|adapted| adapted.adapters).map(|lora| lora.strength).collect()
        };

        let first = local_package(dir.path(), "_/minimax-h3");
        let (runs, asks) = (first.clone(), spec(&first));
        let preparing = std::thread::spawn(move || prepare(&runs, asks).map_err(|refused| refused.code));
        asked.recv_timeout(std::time::Duration::from_secs(30)).expect("its strength is asked");
        first.stop_preparing();
        assert_eq!(preparing.join().unwrap(), Err(crate::published::CANCELED));
        assert!(strengths(&first).is_empty());
        drop(first);

        let next = local_package(dir.path(), "_/minimax-h3");
        let _ = prepare(&next, spec(&next)); // its plan is made; this Hub has nothing more for it
        let read = strengths(&next);
        assert!(!read.is_empty() && read.iter().all(|strength| *strength == 0.5), "{read:?}");
    }

    /// Once a preparation is stopped, its reads may have been cut, so no plan is made of them.
    #[test]
    fn a_stopped_preparation_comes_to_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let mut models = vec![local_choice("text_encoder", "other", &[]), local_choice("turbo_lora", "other", &[])];
        models.extend(["fl2va_segment.models.base_model", "ref2va_segment.models.base_model"].map(|slot| local_choice(slot, "base", &[])));
        let run = read::lease_tests::accept_claimed(&runs, "actor", "canceled", 0, "", 0).id;
        let stoppable = runs.service.engine.stoppable(&run);
        stoppable.stop.cancel();
        let answer = runs.prepare("actor", &run, asked_of("generate", json!({}), &models, (true, "")), &stoppable);
        assert_eq!(answer.map(drop).map_err(|refused| refused.code), Err(crate::published::CANCELED));
        assert!(runs.service.engine.planned(|at| crate::plans::all(at, "actor", "held")).unwrap().is_empty());
        assert!(prepared(&runs, "generate", json!({}), &models).is_ok());

        // Nor does a video run take an ffmpeg it stopped waiting for as one that works.
        assert_eq!(runs.writes_video(&stoppable.stop).map_err(|refused| refused.code), Err(crate::published::CANCELED));
        assert_eq!(runs.writes_video(&Stop::default()).map_err(|refused| refused.code), Err("ffmpeg_missing"));
    }

    /// In a process of its own: a process declares its local origins once.
    #[test]
    fn what_a_stop_cuts_short_is_not_written_down() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "runs::model_need_tests::cut_short", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let said = [ran.stdout, ran.stderr].map(|said| String::from_utf8_lossy(&said).into_owned()).concat();
        assert!(ran.status.success() && said.contains("1 passed"), "{said}");
    }

    #[ignore = "run by what_a_stop_cuts_short_is_not_written_down"]
    #[test]
    fn cut_short() {
        use std::{io::Read as _, time::{Duration, Instant}};
        let dir = tempfile::tempdir().unwrap();
        // Its Hub never answers.
        let hub = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", hub.local_addr().unwrap());
        tensorfs::fetch::declare_local([&origin]).unwrap();
        let (ask, asked) = std::sync::mpsc::channel();
        std::thread::spawn(move || for socket in hub.incoming() {
            let (mut socket, ask) = (socket.unwrap(), ask.clone());
            std::thread::spawn(move || {
                while let Ok(1..) = socket.read(&mut [0; 4096]) {
                    let _ = ask.send(());
                }
            });
        });
        let runs = local_package(dir.path(), "_/minimax-h3");
        let store = runs.publisher.store();
        let base = crate::storage::local(store, "local/base").unwrap().unwrap();
        crate::held_models::Pulled { model: "author/first".into(), release: "0.1.0".into(), lane: "bf16".into(), tree: base.tree }.record(store, "https://hub.example", true).unwrap();
        let card = json!({"format": "cozy.package.interface/1", "application": "two:app", "entrypoints": [
            {"name": "make", "models": [{"path": "make.models.first", "class": "Model", "components": ["transformer"]}], "calls": [{"package": "acme/two", "function": "draw"}]},
            {"name": "draw", "internal": true, "models": [{"path": "draw.models.second", "class": "Model", "default": "author/second@0.1.0"}]},
        ]});
        let (generation, native) = ("b".repeat(32), crate::native_executor::NativeExecutor::Strassen(dir.path().join("gpu-worker")));
        crate::published::publish_native_generation(&dir.path().join("gens"), &generation, "acme/two", "0.1.0", &card, "", &native).unwrap();
        let engine = runs.service.engine.clone();
        let interface = serde_json::to_vec(&runs.service.catalog.resolve(&generation).unwrap().record.interface).unwrap();
        engine.bind_installation(Installation {
            actor: "actor".into(), alias: "two".into(), generation, package: "acme/two".into(), release: "0.1.0".into(), interface, ..Default::default()
        }).unwrap();
        let submit = |id: &str, source, function: &str, remove| {
            let hub = Some(hub::Source::new(&origin, None, None).unwrap());
            let spec = Spec { source, hub, remove, ..asked_of(function, json!({}), &[local_choice("first", "base", &[])], (true, "")) };
            runs.submit("actor", id, spec).map_err(|refused| refused.message).unwrap().id
        };
        let two = || Source::Installation("two".into());
        // The run once its preparation's thread is done.
        let prepared = |run: &str| {
            let until = Instant::now() + Duration::from_secs(30);
            loop {
                let record = engine.get(run).unwrap();
                if record.state.terminal() || (record.progress.is_some() && !engine.is_preparing(run)) {
                    return engine.get(run).unwrap().state;
                }
                assert!(Instant::now() < until, "run {run} still prepares");
                std::thread::sleep(Duration::from_millis(10));
            }
        };

        // `make`'s own model is here, and the Hub is asked for that of the function it calls.
        let cut = ["warm", "cozy:prepare:guess"].map(|id| {
            let run = submit(id, two(), "make", false);
            asked.recv_timeout(Duration::from_secs(30)).expect("the Hub is asked");
            run
        });
        runs.stop_preparing();
        for run in cut {
            assert_eq!(prepared(&run), crate::journal::State::Queued);
        }
        assert_eq!(engine.function_reads().unwrap(), [], "what a guess read is only part of what its function reads");
        // One whose work was done as the machine stopped is done again at the next start; a removal, which would find nothing, isn't.
        assert_eq!(prepared(&submit("install", Source::Models, "", false)), crate::journal::State::Queued);
        assert_eq!(prepared(&submit("remove", two(), "", true)), crate::journal::State::Completed);
    }

    /// Runs in `dir` of a function of `signer`'s whose model and LoRA aren't here, but on the Hub in `at`; what's published there; and a call
    /// of it. A signer's lists are the whole process's.
    fn models_at_a_hub(signer: crate::api::auth::VerifiedActor, dir: &std::path::Path, at: &std::path::Path) -> (Arc<Runs>, [ObjectRef; 2], api::machine::RunSpec) {
        use api::machine as v1;
        use tensorfs::format::{Model, Tree};
        let mut runs = local_package(dir, "_/minimax-h3");
        // Its Hub holds a model and a LoRA that aren't here.
        let mut writer = tensorfs::store::StoreWriter::open_exclusive(at).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let hub = writer.store().clone();
        let released = [("base", 1), ("look", 2)].map(|(name, byte)| {
            let store = runs.publisher.store();
            let mine = crate::storage::local(store, &format!("local/{name}")).unwrap().unwrap();
            let read = Header::from_cbor(&store.read(&mine.header).unwrap()).unwrap();
            let parts: Vec<_> = read.components().iter().map(|part| read.component_v2(&part.name).unwrap()).collect();
            let weights = hub.put_bytes(&[byte; 2 * 4096]).unwrap();
            let header = Header::new_v2(vec![weights; parts.len()], None, parts, Default::default()).unwrap();
            let header = hub.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = hub.put_tree(&Tree::of("bf16", header, &Default::default()).unwrap()).unwrap();
            let name = format!("author/{name}");
            hub.update_ref(&name, |_| {
                let mut model = Model::new(&name);
                model.set_lane("1.0", "bf16", tree.clone());
                model.add_checkpoint(tree.clone());
                Some(model)
            }).unwrap();
            tree
        });
        Arc::get_mut(&mut runs).unwrap().own_hub = Some(hub::Source { origin: at.to_string_lossy().into_owned(), ca_der: None, capability: None, local: Default::default(), known_as: String::new() });
        let engine = runs.service.engine.clone();
        let slots = ["first", "second"].map(|name| json!({"path": format!("make.models.{name}"), "class": "Model", "components": ["transformer"]}));
        let card = json!({"format": "cozy.package.interface/1", "application": "two:app", "entrypoints": [{"name": "make", "models": slots}]});
        let (generation, native) = ("b".repeat(32), crate::native_executor::NativeExecutor::Strassen(dir.join("gpu-worker")));
        crate::published::publish_native_generation(&dir.join("gens"), &generation, "acme/two", "0.1.0", &card, "", &native).unwrap();
        let interface = serde_json::to_vec(&runs.service.catalog.resolve(&generation).unwrap().record.interface).unwrap();
        engine.bind_installation(Installation {
            actor: actor_id(signer), alias: "two".into(), generation, package: "acme/two".into(), release: "0.1.0".into(), interface, ..Default::default()
        }).unwrap();
        // One by its release with a LoRA, the other by its commit.
        let look = v1::Adapter { model: "author/look".into(), release: "1.0".into(), strength: "1".into(), ..Default::default() };
        let base = |parameter: &str| v1::ModelChoice { parameter: parameter.into(), model: "author/base".into(), ..Default::default() };
        let first = v1::ModelChoice { release: "1.0".into(), adapters: vec![look], ..base("first") };
        let second = v1::ModelChoice { manifest: released[0].id(), ..base("second") };
        let spec = v1::RunSpec {
            kind: v1::RunKind::Call,
            source: Some(v1::Source::Installation("two".into())),
            entrypoint: "make".into(),
            payload: Some(v1::Json::parse("{}").unwrap()),
            models: vec![first, second],
            ..Default::default()
        };
        (runs, released, spec)
    }

    /// What's planned ahead, what the Hub answered for it and what its function reads are nowhere in the journal. Quotes know what it reads,
    /// but for an item kept only while its computer is connected, or on no list any more.
    #[test]
    fn what_is_planned_ahead_stays_in_memory() {
        use api::machine as v1;
        let signer = crate::api::auth::VerifiedActor { public_key: [7; 32], owner: true, owns_machine: true };
        let actor = actor_id(signer);
        for connected in [false, true] {
            let (dir, at) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            let (runs, released, spec) = models_at_a_hub(signer, dir.path(), at.path());
            let engine = runs.service.engine.clone();
            let lifecycle = crate::machine::lifecycle::Lifecycle::open(dir.path().join("idle.json"), false, true, 900_000, false).unwrap();
            let item = v1::Predicted { key: "guess".into(), spec, connected, ..Default::default() };
            let prepared = |runs: &Arc<Runs>, item: v1::Predicted| {
                let id = format!("{}{}", crate::ahead::PREPARE, item.key);
                crate::ahead::put(runs, signer, crate::ahead::PREPARE, vec![item], lifecycle.admit().unwrap()).unwrap();
                let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
                let run = loop {
                    match runs.service.engine.get_public(Some(&actor), &id) {
                        Ok(run) if run.state.terminal() => break run,
                        _ => std::thread::sleep(std::time::Duration::from_millis(10)),
                    }
                    assert!(std::time::Instant::now() < until);
                };
                assert_eq!(run.state, crate::journal::State::Completed, "{:?}", run.failure);
            };
            prepared(&runs, item.clone());
            let told = [released[0].sha256.as_str(), "author/base", "author/look", "resolve-v2", "commit-v1"];
            let written = || told.map(|text| crate::journal::holds(dir.path(), text));
            let journal = engine.root.join("executions.sqlite3");
            let open = || rusqlite::Connection::open(&journal).unwrap();
            let rows = || ["preparations", "resolutions", "held_names", "function_reads"]
                .map(|table| open().query_row(&format!("SELECT EXISTS(SELECT 1 FROM {table})"), [], |row| row.get::<_, bool>(0)).unwrap());
            assert_eq!((rows(), written()), ([false; 4], [false; 5]));
            let nobodys = || engine.lists.unwritten("cozy:prepare:guess");
            assert_eq!(nobodys(), connected);
            let until = |what: &str, done: &dyn Fn() -> bool| {
                let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
                while !done() {
                    assert!(std::time::Instant::now() < until, "{what}");
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            };
            if connected {
                assert_eq!(engine.function_reads().unwrap(), []);
                assert!(engine.lists.answers(true) > 0);
                // An item of an ordinary project takes its place: what the Hub answered for it goes all the same.
                prepared(&runs, v1::Predicted { key: "other".into(), connected: false, ..item });
                until("its answers go", &|| engine.lists.answers(true) == 0);
                assert!(engine.lists.answers(false) > 0);
                assert_eq!(written(), [false; 5]);
            } else {
                // A run that reads the same has it in the journal, and one that reads more of a checkpoint says so from then on.
                let function = crate::journal::function_key("acme/two", "make");
                let noted = engine.function_reads().unwrap();
                let mut read = noted.iter().find(|(of, _)| *of == function).unwrap().1.clone();
                let invocation = crate::journal::Invocation { package: "acme/two".into(), entrypoint: "make".into(), ..Default::default() };
                let run = crate::journal::Accepting { id: "a run", digest: "sha256:1", invocation, objects: &[], spec: b"{}" };
                let run = engine.accept_runs(&actor, vec![run], true).unwrap().remove(0).unwrap().0.id;
                runs.record_reads(&run, None, &[(read.checkpoint.clone(), read.components.clone())]);
                assert_eq!((rows()[3], engine.function_reads().unwrap()), (true, noted));
                read.components.push("more".into());
                engine.record_reads("a run", &function, std::slice::from_ref(&read)).unwrap();
                let reads = engine.function_reads().unwrap();
                let its: Vec<_> = reads.iter().filter(|(of, held)| *of == function && held.checkpoint == read.checkpoint).collect();
                assert_eq!(its, [&(function.clone(), read.clone())]);
            }
            crate::ahead::put(&runs, signer, crate::ahead::PREPARE, vec![], lifecycle.admit().unwrap()).unwrap();
            until("it's on no list", &nobodys);
            drop((engine, runs));
            // The run above wrote its own.
            if connected { assert_eq!(written(), [false; 5]); }
        }
    }

    /// On a person's own computer a guess downloads nothing, neither a model nor its LoRA. Once they're here, it makes its function ready (cl-1762).
    #[test]
    fn a_guess_brings_no_model_to_a_persons_own_computer() {
        use api::machine as v1;
        let (dir, at) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let signer = crate::api::auth::VerifiedActor { public_key: [8; 32], owner: true, owns_machine: true };
        let (runs, released, with_lora) = models_at_a_hub(signer, dir.path(), at.path());
        let (engine, store) = (runs.service.engine.clone(), runs.publisher.store());
        store.share_disk(1, std::time::Duration::MAX, |_| true);
        let mut plain = with_lora.clone();
        plain.models[0].adapters.clear();
        let lifecycle = crate::machine::lifecycle::Lifecycle::open(dir.path().join("idle.json"), false, true, 900_000, false).unwrap();
        // Lists them, and waits until their runs have ended.
        let listed = |list: &'static str, items: &[(&str, &v1::RunSpec)]| {
            let predicted = items.iter().map(|(key, spec)| v1::Predicted { key: (*key).into(), spec: (*spec).clone(), ..Default::default() }).collect();
            crate::ahead::put(&runs, signer, list, predicted, lifecycle.admit().unwrap()).unwrap();
            let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
            let over = |key: &str| engine.get_public(Some(&actor_id(signer)), &format!("{list}{key}")).is_ok_and(|run| run.state.terminal());
            while !items.iter().all(|(key, _)| over(key)) {
                assert!(std::time::Instant::now() < until);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        };
        let stands = |id: &str| {
            let said = crate::ahead::standing(&engine.store, false, vec![runs.listed_state(signer, id).unwrap()]).remove(0);
            (said.state, said.waiting, said.reason.map(|reason| reason.code))
        };
        let weights = || [1u8, 2].map(|byte| store.holds(&ObjectRef::of(&[byte; 2 * 4096])));
        let waits = || ("evicted".to_owned(), v1::ITS_RENDER.to_owned(), None);

        listed(crate::ahead::PREPARE, &[("lora", &with_lora), ("plain", &plain)]);
        assert_eq!((["cozy:prepare:lora", "cozy:prepare:plain"].map(stands), weights()), ([waits(), waits()], [false; 2]));

        // Nor does a render bring what it only may read.
        let may = crate::access::Needs { needed: vec![], extras: vec![("draw".into(), vec![(released[0].id(), vec![])])] };
        let fetch = crate::access::Fetch::new(runs.publisher.machine().clone(), runs.own_hub.clone(), u64::MAX);
        let lined = fetch.lined(&may, &|_| 0, &|_| 0, u64::MAX).unwrap();
        assert_eq!((lined.account.extras, lined.held_back.len()), (0, 0));
        drop(fetch);

        // While a person is asked first, neither does a render that waits, until it's sent.
        listed(crate::ahead::UPCOMING, &[("waits", &with_lora)]);
        assert_eq!((stands("cozy:upcoming:waits"), weights()), (waits(), [false; 2]));

        // Within a budget both come once they're asked for.
        store.set_budget(Some(1 << 60));
        listed(crate::ahead::UPCOMING, &[("asked", &with_lora)]);
        assert_eq!((stands("cozy:upcoming:asked").0.as_str(), weights()), ("succeeded", [true; 2]));
        assert_eq!(stands("cozy:prepare:plain"), ("evicted".to_owned(), String::new(), None), "its caller sends it again");
        listed(crate::ahead::PREPARE, &[("again", &with_lora)]);
        assert_eq!(stands("cozy:prepare:again"), ("succeeded".to_owned(), String::new(), None));
    }

    /// Only a project has its runs' plan, what they came to and what the Hub answered, and there's one for all that ask the same.
    #[test]
    fn a_projects_runs_are_planned_in_the_project() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let engine = &runs.service.engine;
        let view = platform::durable::canonical(dir.path()).unwrap().join("film");
        std::fs::create_dir(&view).unwrap();
        let storage = api::machine::LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: view.clone(), ordinary: true };
        let marker = api::machine::LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: "a".repeat(64) };
        std::fs::write(view.join(api::machine::LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        crate::private_io::register(&storage, &marker.token, "actor").unwrap();
        let mut models = vec![local_choice("text_encoder", "other", &[]), local_choice("turbo_lora", "other", &[])];
        models.extend(["fl2va_segment.models.base_model", "ref2va_segment.models.base_model"].map(|slot| local_choice(slot, "base", &[])));
        let count = |at: &rusqlite::Connection| -> rusqlite::Result<[i64; 3]> {
            let of = |table: &str| at.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| row.get::<_, i64>(0));
            Ok([of("preparations")?, of("resolutions")?, of("held_names")?])
        };
        for number in 1..=2 {
            let run = read::lease_tests::accept_claimed(&runs, "actor", &format!("project-{number}"), number, "", 0).id;
            let stoppable = engine.stoppable(&run);
            crate::private_io::within(Some(storage.clone()), || runs.prepare("actor", &run, asked_of("generate", json!({}), &models, (true, "")), &stoppable)).unwrap();
            assert_eq!(engine.planned(count).unwrap(), [0; 3]);
            let [plans, resolutions, names] = crate::private_io::within(Some(storage.clone()), || engine.planned(count)).unwrap();
            assert_eq!((plans, resolutions, names >= 1), (1, 1, true));
        }
        let request: String = crate::private_io::within(Some(storage), || engine.planned(|at| at.query_row("SELECT key FROM resolutions", [], |row| row.get(0)))).unwrap();
        assert!(!crate::journal::holds(dir.path(), &request));
        prepare(&runs, asked_of("generate", json!({}), &models, (true, ""))).unwrap();
        assert!(crate::journal::holds(dir.path(), &request), "of the same request in no project");
    }

    /// A peer's run that uploads what it makes reads none of the owner's weights, though it names them by a hash made since.
    #[test]
    fn a_peers_upload_is_made_of_none_of_the_owners_local_weights() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let store = runs.publisher.store();
        // The weights of the owner's model under another hash, as a cut or a conversion leaves them; each its own, so each run makes
        // a plan of its own.
        let again = |name: &str, note: &str| {
            let mine = crate::storage::local(store, name).unwrap().unwrap();
            let read = Header::from_cbor(&store.read(&mine.header).unwrap()).unwrap();
            let parts = read.components().iter().map(|part| read.component_v2(&part.name).unwrap()).collect();
            let made = Header::new_v2(read.chunks.clone(), None, parts, [("made".to_owned(), note.into())].into()).unwrap();
            store.put_bytes(&made.to_cbor().unwrap()).unwrap()
        };
        let trunks = ["fl2va_segment.models.base_model", "ref2va_segment.models.base_model"];
        let ask = |note: &str, lora: bool, caller| {
            let mut models = vec![local_choice("text_encoder", "other", &[]), local_choice("turbo_lora", "other", &[])];
            let made = again(if lora { "local/look" } else { "local/base" }, note);
            models.extend(trunks.map(|slot| match lora {
                true => {
                    let mut choice = local_choice(slot, "base", &["look"]);
                    (choice.adapters[0].model, choice.adapters[0].manifest) = (String::new(), made.id());
                    choice
                }
                false => {
                    let digest = crate::products::unhex(&made.sha256).unwrap();
                    stored::ModelChoice { model: String::new(), manifest: Some(stored::Ref { digest, length: made.length }), ..local_choice(slot, "", &[]) }
                }
            }));
            prepared_for(&runs, "generate", json!({}), &models, caller).map(|_| ()).map_err(|refused| (refused.code, refused.message))
        };
        let (peer, hub) = (false, "someone/copy");
        for lora in [false, true] {
            assert_eq!(ask("sent", lora, (peer, hub)).unwrap_err().0, "local_model_owner_only");
            assert_eq!(ask("run", lora, (peer, "")), Ok(()), "it may run them");
            assert_eq!(ask("owner", lora, (true, hub)), Ok(()), "they are the owner's");
        }

        // An adapter view of them, named by the id a run of the peer's own showed it.
        let mut models = vec![local_choice("text_encoder", "other", &[]), local_choice("turbo_lora", "other", &[])];
        models.extend(trunks.map(|slot| local_choice(slot, "base", &["look"])));
        let (plan, _) = prepared_for(&runs, "generate", json!({}), &models, (peer, "")).unwrap();
        let slot = plan.slots.iter().find(|slot| slot.view.is_some()).unwrap();
        let view = crate::storage::held(store, &slot.binding.snapshot).unwrap();
        let digest = crate::products::unhex(&view.sha256).unwrap();
        let choice = stored::ModelChoice { model: String::new(), manifest: Some(stored::Ref { digest, length: view.length }), ..local_choice("source", "", &[]) };
        let sent = |models: &[stored::ModelChoice]| prepared_for(&runs, "quantize", json!({"recipe": ""}), models, (peer, hub)).map(|_| ()).map_err(|refused| refused.code);
        assert_eq!(sent(&[choice]), Err("local_model_owner_only".into()));

        // What the run imported from the sources that serve it is the peer's own, each part of a view by itself. A file it wrote is one.
        let parts: Vec<String> = slot.view.iter().flat_map(|view| view.parts()).chain(["text_encoder", "turbo_lora"].map(|_| crate::storage::local(store, "local/other").unwrap().unwrap().header.id())).collect();
        let spec = asked_of("generate", json!({}), &models, (peer, hub));
        let read = |parts: &[String]| {
            let imported = parts.iter().map(|header| (header.clone(), "object://sent".to_owned())).collect();
            runs.reads_no_local(&spec, &plan, &imported, &Stop::default()).map_err(|refused| refused.code)
        };
        assert_eq!(read(&parts), Ok(()));
        assert_eq!(read(&parts[1..]), Err("local_model_owner_only".into()));
    }

    /// A file written to two machines is one checkpoint, whose header says its name and neither machine's folder (tfs-327); another file
    /// of that name is another.
    #[test]
    fn a_written_file_is_one_checkpoint_on_any_machine() {
        let file = |value: u8| {
            let head = br#"{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
            [&(head.len() as u64).to_le_bytes()[..], head, &[value]].concat()
        };
        let [alice, bob] = ["alice", "bob"].map(|home| {
            let dir = tempfile::Builder::new().prefix(home).tempdir().unwrap();
            let (runs, _pool) = read::lease_tests::test_runs_and_pool(dir.path());
            [7, 9].map(|value| {
                let digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&file(value)));
                runs.objects.carried("actor", &digest, &file(value)).unwrap();
                let source = format!("object://{digest}/face.safetensors");
                let choice = stored::ModelChoice { parameter: "model".into(), source, ..Default::default() };
                let run = read::lease_tests::accept_claimed(&runs, "actor", &format!("run-{value}"), value.into(), "", 0).id;
                let stoppable = runs.service.engine.stoppable(&run);
                let made = runs.warm_models("actor", &run, &asked_of("", json!({}), &[choice], (true, "")), &|_, _, _| {}, &stoppable).unwrap();
                let id = made[0]["checkpoint"].as_str().unwrap().to_owned();
                let store = runs.publisher.store();
                let bytes = store.read(&crate::storage::held(store, id.trim_start_matches("sha256:")).unwrap()).unwrap();
                let said = String::from_utf8_lossy(&bytes);
                for place in [home, "written-", dir.path().to_str().unwrap()] {
                    assert!(!said.contains(place), "the header says {place}: {said}");
                }
                assert_eq!(Header::from_cbor(&bytes).unwrap().metadata["source"].as_str(), Some("face.safetensors"));
                id
            })
        });
        assert_eq!(alice, bob);
        assert_ne!(alice[0], alice[1]);
    }

    /// Nor through a slot whose default is one of them, though the peer's run names no model.
    #[test]
    fn a_peers_upload_is_made_of_no_local_default() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let mut card = api::builtins::find("_/minimax-h3").unwrap().interface_value();
        let quantize = card["functions"].as_array_mut().unwrap().iter_mut().find(|function| function["name"] == "quantize").unwrap();
        let slot = quantize["models"].as_array_mut().unwrap().iter_mut().find(|slot| slot["path"] == "quantize.models.source").unwrap();
        slot["default"] = "local/base".into();
        let generation = "b".repeat(32);
        let native = crate::native_executor::NativeExecutor::Strassen(dir.path().join("gpu-worker"));
        crate::published::publish_native_generation(&dir.path().join("gens"), &generation, "_/minimax-h3", "0.1.0", &card, "", &native).unwrap();
        let interface = serde_json::to_vec(&runs.service.catalog.resolve(&generation).unwrap().record.interface).unwrap();
        runs.service.engine.bind_installation(Installation {
            actor: "actor".into(), alias: "held".into(), generation, package: "_/minimax-h3".into(), release: "0.1.0".into(), interface, ..Default::default()
        }).unwrap();
        let ask = |caller| prepared_for(&runs, "quantize", json!({"recipe": ""}), &[], caller).map(|_| ()).map_err(|refused| refused.code);
        assert_eq!(ask((true, "someone/copy")), Ok(()), "it is the owner's");
        assert_eq!(ask((false, "someone/copy")), Err("local_model_owner_only".into()), "whether planned anew or held");
    }

    /// A video run is refused before its models load unless its model process starts an ffmpeg that works: the first on that process's
    /// own `PATH`, not one cozy finds elsewhere. A plugin may write its video itself.
    #[cfg(unix)]
    #[test]
    fn a_video_run_is_refused_when_its_model_process_starts_no_ffmpeg() {
        let refusal = |package: &str, ffmpegs: &[(&str, &str)]| {
            let dir = tempfile::tempdir().unwrap();
            let runs = local_package(dir.path(), package);
            for (folder, lines) in ffmpegs {
                std::fs::create_dir(dir.path().join(folder)).unwrap();
                for name in ["ffmpeg", "ffprobe"] {
                    let file = dir.path().join(folder).join(name);
                    std::fs::write(&file, format!("#!/bin/sh\n{lines}\n")).unwrap();
                    std::fs::set_permissions(&file, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
                }
            }
            let mut models = vec![local_choice("text_encoder", "other", &[]), local_choice("turbo_lora", "other", &[])];
            models.extend(["fl2va_segment", "ref2va_segment"].map(|child| local_choice(&format!("{child}.models.base_model"), "base", &[])));
            let refused = prepare(&runs, Spec { warm: false, ..asked_of("generate", json!({"prompt": {"text": "she waves"}}), &models, (true, "")) }).err()?;
            Some((refused.code.to_string(), refused.message.to_string())).filter(|(code, _)| code == "ffmpeg_missing")
        };
        let works = "echo 'ffmpeg version 1'; echo ' V....D libx264 H.264'";
        assert!(refusal("_/minimax-h3", &[]).is_some());
        assert_eq!(refusal("_/minimax-h3", &[("first", works)]), None);
        assert_eq!(refusal("_/minimax-h3", &[("second", works)]), None);
        let (_, message) = refusal("_/minimax-h3", &[("first", "exit 1"), ("second", works)]).expect("its process starts the first");
        assert!(message.contains("`cozy restart`"), "{message}");
        assert_eq!(refusal("acme/clips", &[]), None);
    }

    #[test]
    fn h3_generate_composes_a_lora_on_the_one_trunk_its_request_runs() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        // What the CLI sends for `--lora base_model=…`: both trunks, by their paths.
        let mut models = vec![local_choice("text_encoder", "other", &[]), local_choice("turbo_lora", "other", &[])];
        models.extend(["fl2va_segment", "ref2va_segment"].map(|child| local_choice(&format!("{child}.models.base_model"), "base", &["look"])));
        let hero = json!([{"name": "hero", "file": "ref_1"}]);
        let take = json!({"take": {"file": "take_1"}, "out_frame": 124});
        for (strength, input, slot, trunk) in [
            ("0.1", json!({"prompt": {"text": "she waves", "references": hero}}), "ref2va_segment_base_model", "transformer_ref"),
            ("0.2", json!({"prompt": {"text": "she waves"}, "pickup": take}), "ref2va_segment_base_model", "transformer_ref"),
            ("0.3", json!({"prompt": {"text": "she waves"}}), "base_model", "transformer"),
        ] {
            // Its own strength, so each run makes a plan of its own.
            models.iter_mut().flat_map(|choice| &mut choice.adapters).for_each(|lora| lora.strength = strength.into());
            let (plan, said) = prepared(&runs, "generate", input.clone(), &models).unwrap();
            assert_eq!(composed(&plan), [(slot, vec!["local/look"], vec![trunk])], "{input}");
            let bases: Vec<_> = plan.slots.iter().filter(|slot| slot.binding.components.contains(&"vae".to_string())).collect();
            assert_eq!(bases.len(), 1, "one trunk: {input}");
            // The one `--lane` and the plan's precision go by.
            assert_eq!(plan.slots[0].binding.model_parameter_name, slot);
            assert!(!plan.slots[0].on_demand && !said.contains("ignored it"), "{input}: {said}");
        }
        // A warm run of no request may be for either.
        let (plan, _) = prepared(&runs, "generate", json!({}), &models).unwrap();
        assert_eq!(composed(&plan).len(), 2);
    }

    /// H3's `generate`, on local models but for its text encoder.
    fn with_encoder(encoder: stored::ModelChoice) -> Vec<stored::ModelChoice> {
        let trunks = ["fl2va_segment", "ref2va_segment"].map(|child| local_choice(&format!("{child}.models.base_model"), "base", &[]));
        [encoder, local_choice("turbo_lora", "other", &[])].into_iter().chain(trunks).collect()
    }

    /// A GGUF's only part is called `model`, whatever slot it is for. Of a model with other parts, the person says which.
    #[test]
    fn a_text_encoder_is_read_from_a_single_file() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let reads = |encoder: stored::ModelChoice| {
            let (plan, _) = prepared(&runs, "generate", json!({}), &with_encoder(encoder))?;
            let slot = plan.slots.into_iter().find(|slot| slot.binding.model_parameter_name == "text_encoder").unwrap();
            Ok::<_, Refused>(slot.binding.components)
        };
        assert_eq!(reads(local_choice("text_encoder", "single", &[])).unwrap(), ["model"]);
        let refused = reads(local_choice("text_encoder", "look", &[])).unwrap_err().message;
        assert!(refused.ends_with("(it holds transformer). To use another of its parts, name it, as in local/look:transformer"), "{refused}");
        let named = stored::ModelChoice { components: vec!["transformer".into()], ..local_choice("text_encoder", "look", &[]) };
        assert_eq!(reads(named).unwrap(), ["transformer"]);
    }

    /// MiniMax-H3-Image's `bf16-full` has its VAE in one part, its other lanes in two. H3's video model has the same parts and is refused.
    /// A slot for a VAE alone takes no whole one unless it's named.
    #[test]
    fn a_models_vae_is_read_whole_or_by_halves() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3-image");
        let plan = |model: &str, vae: stored::ModelChoice| {
            let models = [local_choice("model", model, &[]), local_choice("text_encoder", "other", &[]), vae];
            prepared(&runs, "generate", json!({}), &models).map(|(plan, _)| plan)
        };
        let whole_vae = |components: Vec<String>| stored::ModelChoice { components, ..local_choice("vae", "h3-image-whole", &[]) };
        let read = |plan: &Plan, name: &str| plan.slots.iter().find(|slot| slot.binding.model_parameter_name == name).map(|slot| slot.binding.components.clone());
        let whole = plan("h3-image-whole", whole_vae(vec![])).unwrap();
        assert_eq!(read(&whole, "model").unwrap(), ["transformer", "vae"]);
        assert_eq!(read(&whole, "vae"), None);
        assert!(whole.unbound["vae"].1.contains("does not hold (it holds transformer, vae)"), "{:?}", whole.unbound);
        let halves = plan("h3-image-halves", whole_vae(vec!["vae".into()])).unwrap();
        assert_eq!(read(&halves, "model").unwrap(), ["transformer", "vae_decoder"]);
        assert_eq!(read(&halves, "vae").unwrap(), ["vae"]);
        let refused = plan("h3-video", whole_vae(vec![])).unwrap_err();
        assert_eq!(refused.code, "model_arch_unsupported");
        assert_eq!(refused.message, "local/h3-video in bf16 can't run: its transformer is of a kind that this version of Cozy can't run here. Take minimaxai/minimax-h3-image@0.1.1 instead");
    }

    /// A lane of a Hub's model that can't run is refused when its header is here, before its weights. A plain download only says so.
    #[test]
    fn a_lane_that_cant_run_is_refused_before_its_weights_come() {
        use tensorfs::format::{Encoding, Model, Part, Tree, Value as Param};
        let (dir, at) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let runs = local_package(dir.path(), "_/minimax-h3");
        let mut writer = tensorfs::store::StoreWriter::open_exclusive(at.path()).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let hub = writer.store().clone();
        let mut model = Model::new("acme/encoder");
        let [(header, weights), _] = [("q3_k", 256, 110), ("q8_0", 32, 34)].map(|(lane, block, size): (&str, u64, u64)| {
            let weights = hub.put_bytes(lane.repeat(4096).as_bytes()).unwrap();
            let blocks = Part { role: "blocks".into(), dtype: Dtype::U8, shape: vec![2, 512 / block, size], chunk: 0, offset: 0, length: 2 * 512 / block * size };
            let whole = || [(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: weights.length })].into();
            let encoding = Encoding { scheme: format!("ggml.{lane}"), params: [("block_size".to_owned(), Param::Int(block.into()))].into() };
            let tensor = Tensor { key: "layers.0.mlp.up_proj.weight".into(), dtype: Dtype::BF16, shape: vec![2, 512], body: Body::Encoded { encoding, parts: vec![blocks] } };
            // The part the run uses is one that runs: it's the other one that doesn't.
            let used = Tensor { key: "embed.weight".into(), dtype: Dtype::BF16, shape: vec![2, 512], body: Body::Data(Location { chunk: 1, offset: 0, length: 2048 }) };
            let parts = [("drafter", tensor), ("text_encoder", used)].map(|(name, tensor)| ComponentV2 {
                component: Component { name: name.into(), class: ClassRef::new("test", "1", "Weights"), tensors: vec![tensor], ..Default::default() },
                arch: "test.weights/1".into(), groups: whole(), tensor_groups: vec![0],
            });
            let header = Header::new_v2(vec![weights.clone(); 2], None, parts.into(), Default::default()).unwrap();
            let header = hub.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = hub.put_tree(&Tree::of(lane, header.clone(), &Default::default()).unwrap()).unwrap();
            model.set_lane("1.0", lane, tree.clone());
            model.add_checkpoint(tree);
            (header, weights)
        });
        hub.update_ref("acme/encoder", |_| Some(model)).unwrap();
        let source = || hub::Source { origin: at.path().to_str().unwrap().into(), ca_der: None, capability: None, local: Default::default(), known_as: String::new() };
        let chosen = |lane: &str| stored::ModelChoice { release: "1.0".into(), lane: lane.into(), model: "acme/encoder".into(), ..local_choice("text_encoder", "", &[]) };
        let ask = |lane: &str| prepare(&runs, Spec { hub: Some(source()), ..asked_of("generate", json!({}), &with_encoder(chosen(lane)), (true, "")) });

        let refused = ask("q3_k").unwrap_err();
        assert_eq!(refused.code, "model_encoding_unsupported");
        let says = "acme/encoder@1.0 in q3_k can't run: its drafter is stored as Q3_K, which this version of Cozy can't compute with. A model opens only when all its parts can run, also those this run doesn't use. ";
        assert!(refused.message.starts_with(says), "{}", refused.message);
        let store = runs.publisher.store();
        assert!(store.holds(&header) && !store.holds(&weights));
        ask("q8_0").unwrap();

        let run = read::lease_tests::accept_claimed(&runs, "actor", "download", 1 << 20, "", 0).id;
        let download = Spec { hub: Some(source()), ..asked_of("", json!({}), &[chosen("q3_k")], (true, "")) };
        runs.warm_models("actor", &run, &download, &|_, _, _| {}, &runs.service.engine.stoppable(&run)).unwrap();
        assert!(store.holds(&weights));
        let said: String = runs.service.engine.logs(&run).unwrap().iter().map(|line| String::from_utf8_lossy(&line.product).into_owned()).collect();
        assert_eq!(said.matches("acme/encoder@1.0 in q3_k can't run").count(), 1, "{said}");
    }

    /// A chat says which language models it runs: another is refused when its header is here, before its weights. One that nobody recognized may be one.
    #[test]
    fn a_language_model_of_another_kind_is_refused_before_its_weights_come() {
        use tensorfs::format::{Model, Tree};
        let (dir, at) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let [runs, names_a_part] = ["_/qwen4", "_/qwen3"].map(|package| local_package(&dir.path().join(package), package));
        let mut writer = tensorfs::store::StoreWriter::open_exclusive(at.path()).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let hub = writer.store().clone();
        let mut model = Model::new("acme/chat");
        let (other, runs_here) = ("cozy.qwen4_hf.mm/1", "cozy.qwen4.lm/1");
        // Two whose experts Cozy stored otherwise before 0.1.0.
        let (apart, from_a_gguf) = ("cozy.qwen3_5.lm/1", "cozy.qwen3_5_moe.lm/1");
        let releases: [(&str, &[(&str, &str, bool)]); 12] = [
            ("1.0", &[("model", other, true)]), ("2.0", &[("model", runs_here, true)]), ("3.0", &[("model", "cozy.unrecognized/1", true)]),
            ("4.0", &[("model", "cozy.metadata/1", false), ("text_encoder", runs_here, true)]), ("5.0", &[("model", other, true), ("text_encoder", runs_here, true)]),
            ("6.0", &[("model", other, true), ("mmproj", "cozy.qwen3_vl.vision/1", true)]), ("7.0", &[("model", other, true), ("text_encoder", runs_here, true)]),
            ("8.0", &[("model", apart, true)]), ("9.0", &[("model", apart, true), ("text_encoder", runs_here, true)]), ("10.0", &[("model", from_a_gguf, true)]),
            ("11.0", &[("model", "cozy.qwen5.lm/1", true)]), ("12.0", &[("model", "cozy.qwen5.lm/1", true), ("mmproj", "cozy.qwen3_vl.vision/1", true)]),
        ];
        let [(header, weights), ..] = releases.map(|(release, parts)| {
            let weights = hub.put_bytes(release.repeat(4096).get(..4096).unwrap().as_bytes()).unwrap();
            let parts = (0..).zip(parts).map(|(chunk, (name, arch, filled))| {
                let key = match *arch {
                    arch if arch == apart => "layers.0.mlp.experts.0.gate_and_up_proj.weight",
                    arch if arch == from_a_gguf => "blk.0.ffn_gate_exps",
                    _ => "w.weight",
                };
                let tensor = Tensor { key: key.into(), dtype: Dtype::BF16, shape: vec![32, 64], body: Body::Data(Location { chunk, offset: 0, length: 4096 }) };
                let component = Component { name: (*name).into(), class: ClassRef::new("test", "1", "Weights"), tensors: filled.then_some(tensor).into_iter().collect(), ..Default::default() };
                let groups = filled.then_some((0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 4096 })).into_iter().collect();
                ComponentV2 { component, arch: (*arch).into(), groups, tensor_groups: filled.then_some(0).into_iter().collect() }
            }).collect::<Vec<_>>();
            let header = Header::new_v2(vec![weights.clone(); parts.len()], None, parts, Default::default()).unwrap();
            let header = hub.put_bytes(&header.to_cbor().unwrap()).unwrap();
            let tree = hub.put_tree(&Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
            model.set_lane(release, "bf16", tree.clone());
            model.add_checkpoint(tree);
            (header, weights)
        });
        hub.update_ref("acme/chat", |_| Some(model)).unwrap();
        let ask_of = |runs: &Arc<Runs>, release: &str, parts: &[&str]| {
            let components = parts.iter().map(|part| part.to_string()).collect();
            let chosen = stored::ModelChoice { release: release.into(), lane: "bf16".into(), model: "acme/chat".into(), components, ..local_choice("model", "", &[]) };
            let source = hub::Source { origin: at.path().to_str().unwrap().into(), ca_der: None, capability: None, local: Default::default(), known_as: String::new() };
            let said = json!({"messages": [{"role": "user", "content": "Hello"}]});
            prepare(runs, Spec { hub: Some(source), ..asked_of("write", said, &[chosen], (true, "")) })
        };
        let ask = |release: &str, parts: &[&str]| ask_of(&runs, release, parts);
        let refused = ask("1.0", &[]).unwrap_err();
        assert_eq!(refused.code, "model_arch_unsupported");
        let says = "acme/chat@1.0 in bf16 can't run: its model is of a kind that this version of Cozy can't run here. Take openuncensored/qwen4-";
        assert!(refused.message.starts_with(says) && refused.message.ends_with(" instead"), "{}", refused.message);
        let store = runs.publisher.store();
        assert!(store.holds(&header) && !store.holds(&weights));
        // A language model of a kind that this version doesn't know may run in a newer one.
        for release in ["11.0", "12.0"] {
            let refused = ask(release, &[]).unwrap_err().message;
            assert!(refused.contains(" here. A newer Cozy may run it (`cozy update`). Take openuncensored/qwen4-"), "{refused}");
        }
        ask("2.0", &[]).unwrap();
        ask("3.0", &[]).unwrap();
        // Only parts with weights count. Qwen4's chat takes whichever part it can load, unless the person names one; Qwen3's takes `model`.
        ask("4.0", &[]).unwrap();
        ask("5.0", &[]).unwrap();
        assert!(ask("6.0", &[]).unwrap_err().message.contains("can't run: none of its parts is of a kind that this version of Cozy can run here."));
        assert_eq!(ask("7.0", &["model"]).unwrap_err().code, "model_arch_unsupported");
        assert_eq!(ask_of(&names_a_part, "5.0", &[]).unwrap_err().code, "model_arch_unsupported");
        let experts = "can't run: its model's experts are stored in a way that this version of Cozy doesn't read. Install it again from its original files.";
        for refused in [ask("8.0", &[]), ask("10.0", &[]), ask("9.0", &[]), ask("9.0", &["model"]), ask_of(&names_a_part, "9.0", &[])] {
            let refused = refused.unwrap_err();
            assert!(refused.code == "model_arch_unsupported" && refused.message.contains(experts), "{}", refused.message);
        }
        // Its other part runs, if a person names it: the loader takes the first one it knows.
        ask("9.0", &["text_encoder"]).unwrap();
        ask_of(&names_a_part, "2.0", &[]).unwrap();
    }

    /// A model's file from before its conversion is no answer any more: the Hub is asked for the one it has now. Where there is none, a
    /// run is refused before any weights come, and says of which model.
    #[test]
    fn a_file_from_before_its_models_conversion_is_replaced_or_refused() {
        use tensorfs::format::{Model, Tree};
        let at = tempfile::tempdir().unwrap();
        let mut writer = tensorfs::store::StoreWriter::open_exclusive(at.path()).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let hub = writer.store().clone();
        let weights = hub.put_bytes(&[7; 4096]).unwrap();
        let tensor = Tensor { key: "w.weight".into(), dtype: Dtype::BF16, shape: vec![32, 64], body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }) };
        let part = Component { name: "model".into(), class: ClassRef::new("test", "1", "Weights"), tensors: vec![tensor], ..Default::default() };
        let before = Header::new(vec![weights.clone()], None, vec![part.clone()], Default::default()).unwrap();
        let groups = [(0, GroupMeta { kind: GroupKind::PinnedShared, aligned_bytes: 4096 })].into();
        let part = ComponentV2 { component: part, arch: "cozy.qwen4.lm/1".into(), groups, tensor_groups: vec![0] };
        let now = Header::new_v2(vec![weights.clone()], None, vec![part], Default::default()).unwrap();
        let [(before_tree, before), (now_tree, now)] = [before, now].map(|header| {
            let header = hub.put_bytes(&header.to_cbor().unwrap()).unwrap();
            (hub.put_tree(&Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap(), header)
        });
        let publish = |tree: Option<&ObjectRef>| {
            let model = tree.map(|tree| {
                let mut model = Model::new("acme/chat");
                model.set_lane("1.0", "bf16", tree.clone());
                model.add_checkpoint(tree.clone());
                model
            });
            hub.update_ref("acme/chat", |_| model).unwrap();
        };
        let named = stored::ModelChoice { model: "acme/chat".into(), release: "1.0".into(), ..local_choice("model", "", &[]) };
        let digest = crate::products::unhex(&before_tree.sha256).unwrap();
        let by_hash = stored::ModelChoice { release: String::new(), manifest: Some(stored::Ref { digest, length: before_tree.length }), ..named.clone() };
        let outdated = "This copy of acme/chat is from before its conversion on the Hub. Choose acme/chat again, by its name. If you read this again then, it's still being converted, and this works once that's done.";

        // A chat, and what rewrites a prompt before a picture is made.
        for (function, input) in [("write", json!({"messages": [{"role": "user", "content": "Hello"}]})), ("ask", json!({"prompt": "Hello"}))] {
            let dir = tempfile::tempdir().unwrap();
            let runs = local_package(dir.path(), "_/qwen4");
            let store = runs.publisher.store();
            let ask = |choice: &stored::ModelChoice| {
                let source = hub::Source { origin: at.path().to_str().unwrap().into(), ca_der: None, capability: None, local: Default::default(), known_as: String::new() };
                let spec = Spec { hub: Some(source), ..asked_of(function, input.clone(), std::slice::from_ref(choice), (true, "")) };
                prepare(&runs, spec).map(drop).map_err(|refused| (refused.code, refused.message))
            };
            publish(Some(&before_tree));
            assert_eq!(ask(&named), Err(("model_outdated", outdated.into())), "still on the Hub");
            publish(None);
            let (_, why) = ask(&named).unwrap_err();
            assert!(why.starts_with("This copy of acme/chat is from before its conversion on the Hub, and the new one couldn't be fetched: "), "{why}");
            assert!(!store.holds(&weights));
            publish(Some(&now_tree));
            ask(&named).unwrap();
            let plans = runs.service.engine.planned(|at| crate::plans::all(at, "actor", "held")).unwrap();
            let mut plans: Vec<Plan> = plans.iter().map(|plan| serde_json::from_slice(&plan.document).unwrap()).collect();
            let files = plans.iter().flat_map(|plan| &plan.slots).map(|slot| slot.binding.snapshot.to_string());
            assert_eq!(files.collect::<Vec<_>>(), [now.id()], "the answer kept from before isn't used");
            // What a warm model comes back with at a start.
            let pool = runs.service.pool().unwrap();
            assert!(pool.holds(&plans[0]));
            plans[0].slots[0].binding.snapshot = before.id();
            assert!(!pool.holds(&plans[0]));

            assert_eq!(ask(&by_hash), Err(("model_outdated", outdated.into())), "its hash names that one file");
            crate::storage::set_local(store, "mine", &before, &BTreeMap::new(), "bf16").unwrap();
            let mine = "local/mine was imported by an earlier version of Cozy. Import it again, then run this again: cozy model install <its source> local/mine";
            assert_eq!(ask(&local_choice("model", "mine", &[])), Err(("model_outdated", mine.into())));
        }
    }

    /// A LoRA from before the conversion still goes into a LoRA's slot and onto a model.
    #[test]
    fn a_lora_from_before_its_conversion_still_runs() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let store = runs.publisher.store();
        for (name, before) in [("other", "other_before"), ("look", "look_before")] {
            let held = crate::storage::local(store, &format!("local/{name}")).unwrap().unwrap();
            let read = Header::from_cbor(&store.read(&held.header).unwrap()).unwrap();
            let header = Header::new(read.chunks.clone(), None, read.components().to_vec(), Default::default()).unwrap();
            let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            crate::storage::set_local(store, before, &header, &BTreeMap::new(), "bf16").unwrap();
        }
        let mut models = with_encoder(local_choice("text_encoder", "other", &[]));
        models[1] = local_choice("turbo_lora", "other_before", &[]);
        models[2] = local_choice(&models[2].parameter, "base", &["look_before"]);
        prepared(&runs, "generate", json!({}), &models).unwrap();
        let encoder = prepared(&runs, "generate", json!({}), &with_encoder(local_choice("text_encoder", "other_before", &[]))).map(drop);
        assert_eq!(encoder.unwrap_err().code, "model_outdated");
    }

    /// In a process of its own: a process declares its local origins once.
    #[test]
    fn a_file_that_cant_run_is_refused_by_the_address_its_person_wrote() {
        let ran = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "runs::model_need_tests::a_file_in_q3_k", "--ignored", "--nocapture"])
            .output()
            .unwrap();
        let said = [ran.stdout, ran.stderr].map(|said| String::from_utf8_lossy(&said).into_owned()).concat();
        assert!(ran.status.success() && said.contains("1 passed"), "{said}");
    }

    #[ignore = "run by a_file_that_cant_run_is_refused_by_the_address_its_person_wrote"]
    #[test]
    fn a_file_in_q3_k() {
        use std::io::{BufRead as _, Write as _};
        // One tensor of 2 × 256 in ggml's type 11, Q3_K: 110 bytes a row.
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        [1u64, 0, 8].iter().for_each(|n| file.extend(n.to_le_bytes()));
        file.extend(b"w.weight");
        file.extend(2u32.to_le_bytes());
        [256u64, 2].iter().for_each(|n| file.extend(n.to_le_bytes()));
        file.extend(11u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.resize(file.len().next_multiple_of(32) + 220, 0);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        tensorfs::fetch::declare_local([&origin]).unwrap();
        std::thread::spawn(move || for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let asked = std::io::BufReader::new(stream.try_clone().unwrap()).lines().map_while(|line| line.ok());
            asked.take_while(|line| !line.is_empty()).for_each(drop);
            let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", file.len());
            let _ = stream.write_all(&file);
        });
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let chosen = stored::ModelChoice { source: format!("{origin}/toy.gguf?token=secret"), ..local_choice("text_encoder", "", &[]) };
        let refused = || prepare(&runs, asked_of("generate", json!({}), &with_encoder(chosen.clone()), (true, ""))).map_err(|refused| (refused.code, refused.message)).unwrap_err();
        let says = format!("{origin}/toy.gguf can't run: its model is stored as Q3_K, which this version of Cozy can't compute with. Take the model in another precision; of GGUF files, Q8_0, Q6_K, Q5_K, Q4_K, Q4_0 and Q4_1 run");
        let made = || runs.publisher.store().refs().unwrap().iter().filter(|model| model.name.starts_with("local/source-")).count();
        assert_eq!(refused(), ("model_encoding_unsupported", says.clone()));
        assert_eq!(made(), 0);

        // A plain download stores it as it is. A run that finds it here says the same.
        let run = read::lease_tests::accept_claimed(&runs, "actor", "download", 1 << 20, "", 0).id;
        runs.warm_models("actor", &run, &asked_of("", json!({}), std::slice::from_ref(&chosen), (true, "")), &|_, _, _| {}, &runs.service.engine.stoppable(&run)).unwrap();
        assert_eq!(made(), 1);
        assert_eq!(refused(), ("model_encoding_unsupported", says));

        // The same file, said to be a kind of model that a chat doesn't run.
        let chat = local_package(&dir.path().join("chat"), "_/qwen4");
        let other = stored::ModelChoice { source: chosen.source, archs: [("*".into(), "alice/chat/1".into())].into(), ..local_choice("model", "", &[]) };
        let said = json!({"messages": [{"role": "user", "content": "Hello"}]});
        let refused = prepare(&chat, asked_of("write", said, &[other], (true, ""))).unwrap_err();
        let says = format!("{origin}/toy.gguf can't run: its model is of a kind that this version of Cozy can't run here. Take ");
        assert!(refused.code == "model_arch_unsupported" && refused.message.starts_with(&says), "{}: {}", refused.code, refused.message);
    }

    #[test]
    fn a_choice_reaches_its_slot_under_every_name_or_is_refused() {
        let shared = ["text_encoder", "turbo_lora"].map(|slot| local_choice(slot, "other", &[]));
        let child = ["base_model", "ref2va_segment.models.base_model", "_/minimax-h3/ref2va_segment.models.base_model"];
        let reaches = |runs: &Arc<Runs>, function: &str, rest: &[stored::ModelChoice]| {
            for (n, name) in child.iter().enumerate() {
                let mut choice = local_choice(name, "base", &["look"]);
                choice.adapters[0].strength = format!("0.{}", n + 1);
                let (plan, said) = prepared(runs, function, json!({"edit": "motion_transfer"}), &[rest, &[choice]].concat()).unwrap();
                assert_eq!(composed(&plan), [("base_model", vec!["local/look"], vec!["transformer_ref"])], "{function} {name}");
                assert!(!said.contains("ignored it"), "{function} {name}: {said}");
            }
        };
        let dir = tempfile::tempdir().unwrap();
        let orbit = local_package(&dir.path().join("orbit"), "_/orbit");
        reaches(&orbit, "orbit", &[&shared[..], &[local_choice("lora", "other", &[])]].concat());

        let runs = local_package(&dir.path().join("h3"), "_/minimax-h3");
        let raw = api::builtins::find("_/minimax-h3").unwrap().interface_value();
        let plates = api::interface::models(api::interface::entrypoint(&raw, "edit").unwrap()).iter()
            .map(|slot| local_choice(api::interface::slot_param(slot).unwrap(), "other", &[]));
        let rest: Vec<_> = plates.chain(shared).collect();
        reaches(&runs, "edit", &rest);

        let refused = |choices: &[stored::ModelChoice]| {
            prepared(&runs, "edit", json!({"edit": "motion_transfer"}), &[&rest[..], choices].concat()).map(|_| ()).unwrap_err()
        };
        // `edit` runs the reference trunk only: a model or a LoRA for the other would do nothing.
        let base = local_choice("base_model", "base", &[]);
        for unused in [local_choice("fl2va_segment.models.base_model", "grain", &[]), local_choice("fl2va_segment.models.base_model", "", &["look"])] {
            let error = refused(&[base.clone(), unused]);
            assert_eq!(error.code, "model_choice_unused");
            assert!(error.message.contains("fl2va_segment.models.base_model") && error.message.contains("base_model, text_encoder"), "{}", error.message);
        }
        assert!(refused(&[local_choice("typo", "base", &[])]).message.contains("Unknown model slot 'typo'"));
        // Two LoRA lists for one slot, however each names it. Each LoRA counts: one that applies doesn't hide the other.
        let grain = local_choice(child[1], "base", &["grain"]);
        assert_eq!(refused(&[local_choice("base_model", "base", &["look"]), grain.clone()]).code, "model_choice_conflict");
        let both = local_choice("fl2va_segment.models.base_model", "base", &["grain", "look"]);
        assert!(refused(&[grain, both]).message.contains("LoRA local/look"));
    }

    /// Nobody can look up another edit's LoRA here: there's no Hub.
    #[test]
    fn an_h3_edit_asks_only_for_its_own_lora() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let shared = [("base_model", "base"), ("text_encoder", "other"), ("turbo_lora", "other")].map(|(slot, model)| local_choice(slot, model, &[]));
        let kinds = ["character_swap", "head_swap", "style_transfer", "vfx_edit", "motion_transfer", "previs"];
        let installation = runs.service.engine.installation("actor", "held").unwrap().unwrap();
        let interface: Value = serde_json::from_slice(&installation.interface).unwrap();
        let ahead = |input: Value, models: &[stored::ModelChoice]| {
            let spec = asked_of("edit", input, models, (true, ""));
            runs.needs("ahead", &installation, None, &runs.asker("ahead", &spec), ("edit", asked(&spec)), &wants_of(&interface, &spec), (&spec.models, ""), None, None, None)
                .map_err(|refused| refused.message)
        };
        for edit in kinds {
            let plan = prepared(&runs, "edit", json!({"edit": edit}), &[&shared[..], &[local_choice(edit, "other", &[])]].concat()).unwrap().0;
            assert_eq!(plan.sources.iter().map(|source| source.parameter.as_str()).collect::<Vec<_>>(), [edit]);
            // Nor does what's looked up before its package is installed: there it would wait for the others.
            let models = [&shared[..], &[local_choice(edit, "other", &[])]].concat();
            assert!(!ahead(json!({"edit": edit}), &models).unwrap().needed.is_empty());
            // A warm run with no request is for any kind.
            assert!(ahead(json!({}), &models).is_err());
            // Its own is still asked for, by name, though every other one is here.
            let others: Vec<_> = kinds.iter().filter(|other| **other != edit).map(|other| local_choice(other, "other", &[])).collect();
            let refused = prepared(&runs, "edit", json!({"edit": edit}), &[&shared[..], &others].concat()).unwrap_err().message;
            assert!(refused.contains(edit), "{edit}: {refused}");
        }
        // Without a word of the kind, that of `vfx_edit`.
        let refused = prepared(&runs, "edit", json!({"seed": 1}), &shared).unwrap_err().message;
        assert!(refused.contains("vfx_edit"), "{refused}");
    }

    /// The strength of an edit's own LoRA reaches the plan, and with it the executor and the memo: no run gets what another strength made.
    #[test]
    fn a_lora_in_a_slot_of_its_own_runs_at_the_strength_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        let runs = local_package(dir.path(), "_/minimax-h3");
        let shared = ["base_model", "text_encoder", "turbo_lora"].map(|slot| local_choice(slot, if slot == "base_model" { "base" } else { "other" }, &[]));
        // What's chosen for the other kinds of edit, a strength included, has no part in this one.
        let beside = |strength: Option<&str>, others: &str| {
            let slot = |slot: &str, strength: Option<&str>| stored::ModelChoice { strength: strength.map(Into::into), ..local_choice(slot, "other", &[]) };
            let others = ["character_swap", "head_swap", "style_transfer", "motion_transfer", "previs"].map(|kind| slot(kind, Some(others)));
            [&shared[..], &others, &[slot("vfx_edit", strength)]].concat()
        };
        let ask = |strength: Option<&str>| prepared(&runs, "edit", json!({"edit": "vfx_edit"}), &beside(strength, "0.3"));
        let plans = || runs.service.engine.planned(|at| crate::plans::all(at, "actor", "held")).unwrap().len();
        let mut memos = BTreeSet::new();
        for (asked, strength) in [(None, None), (Some("0.7"), Some(0.7)), (Some("0"), Some(0.0))] {
            let plan = ask(asked).unwrap().0;
            assert_eq!(plan.sources.iter().map(|source| (source.parameter.as_str(), source.strength)).collect::<Vec<_>>(), [("vfx_edit", strength)]);
            let memo = call_memo::models(Some(&plan), &[]).to_string();
            let made = plans();
            prepare(&runs, asked_of("edit", json!({"edit": "vfx_edit"}), &beside(asked, "0.9"), (true, ""))).unwrap();
            assert_eq!(plans(), made, "another kind's strength makes no other plan");
            assert_eq!(memo.contains("strength"), strength.is_some(), "one that says nothing keeps its memo");
            memos.insert(memo);
        }
        assert_eq!(memos.len(), 3);
        for wrong in ["1e39", "1e-50", "strong"] {
            assert!(ask(Some(wrong)).unwrap_err().message.contains(wrong));
        }
    }

    #[test]
    fn child_prediction_resolves_h3_edit_slots_without_inheriting_the_plate() {
        use crate::gpu_service::ModelGrant;

        let package = "_/minimax-h3";
        let raw = api::builtins::find_by_application("h3:app").unwrap().interface_value();
        let interface = crate::published::promote_native_parent_entrypoint_models(package, &raw);
        let installed = Installation {
            package: package.into(),
            interface: serde_json::to_vec(&interface).unwrap(),
            ..Default::default()
        };
        let edit = api::interface::entrypoint(&interface, "edit").unwrap();
        let answers = needs::answers(edit, &json!({"edit": "motion_transfer"}));
        let wants = needs::wants(&interface, &[], "edit", &answers);
        let child = "ref2va_segment";
        assert!(wants.functions().contains(&child));
        assert!(!wants.functions().contains(&"fl2va_segment"));
        assert!(wants.needed.iter().any(|p| p == "edit.models.motion_transfer"));

        // The request pins its plate LoRA. The three child slots use their defaults.
        let choices = [stored::ModelChoice {
            parameter: "motion_transfer".into(),
            model: "alissonerdx/minimax-h3-motion-transfer".into(),
            release: "0.1.1".into(),
            ..Default::default()
        }];
        let dir = tempfile::tempdir().unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let config = serde_json::from_value(json!({"devices": ""})).unwrap();
        let pool = Pool::new(&dir.path().join("pool"), config, store.clone()).unwrap();
        let segment = api::interface::entrypoint(&interface, child).unwrap();
        let mut grants = vec![];
        for slot in api::interface::models(segment) {
            let (model, release) = slot["default"].as_str().unwrap().rsplit_once('@').unwrap();
            let components: Vec<String> = serde_json::from_value(slot["components"].clone()).unwrap();
            let parts = components.iter().map(|name| Component {
                name: name.clone(),
                class: ClassRef::new("test", "1", "Weights"),
                ..Default::default()
            }).collect();
            let header = Header::new(vec![], None, parts, Default::default()).unwrap();
            let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            grants.push(ModelGrant {
                package: package.into(),
                slot: api::interface::slot_path(slot).unwrap().into(),
                model: model.into(),
                release: release.into(),
                lane: "bf16".into(),
                manifest: id.id(),
                tree: None,
                components,
                adapted: None,
            });
        }
        let predict = |name: &str, choices: &[stored::ModelChoice]| {
            let own = predicted_choices(&installed, "edit", name, choices).unwrap();
            pool.prepare_root(&installed, name, &own, &grants, BTreeMap::new(), 1, false, None)
        };
        assert_eq!(predicted_choices(&installed, "edit", "edit", &choices).unwrap(), choices);
        let plan = predict(child, &choices).unwrap();
        assert_eq!(plan.slots.len(), 3);
        for grant in &grants {
            assert_eq!(plan.reads(&grant.slot), Some(vec![(grant.manifest.clone(), grant.components.clone())]));
        }

        let invalid = [stored::ModelChoice { parameter: "typo".into(), ..Default::default() }];
        let error = predict("edit", &invalid).unwrap_err();
        // Updated from cryptic "model choice does not name a declared root slot" to plain user-facing wording.
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("Unknown model slot 'typo'"), "unexpected error: {error}");
        assert_eq!(predict(child, &[]).unwrap().id, plan.id);
        let missing = pool.prepare_root(&installed, child, &[], &[], BTreeMap::new(), 1, false, None).unwrap_err();
        assert_eq!(missing.kind(), io::ErrorKind::InvalidData);
        assert!(missing.to_string().contains("No model checkpoint was resolved"), "unexpected error: {missing}");
    }

    #[test]
    fn child_prediction_respects_slot_ownership_and_explicit_package_paths() {
        let interface = json!({"entrypoints": [
            {"name": "parent", "models": [{"path": "parent.models.model"}]},
            {"name": "child", "models": [{"path": "child.models.model"}]},
            {"name": "sibling", "models": [{"path": "sibling.models.model"}]},
        ]});
        let installation = Installation {
            package: "org/main".into(),
            interface: serde_json::to_vec(&interface).unwrap(),
            ..Default::default()
        };
        let choice = |slot: &str, name: &str| stored::ModelChoice {
            parameter: slot.into(), model: name.into(), ..Default::default()
        };
        let mut models = vec![
            choice("model", "parent"),
            choice("sibling.models.model", "sibling"),
            choice("org/other/child.models.model", "external"),
        ];
        let predict = |models: &[stored::ModelChoice]| predicted_choices(&installation, "parent", "child", models).unwrap();
        assert!(predict(&models).is_empty());
        assert_eq!(child_choices(&models, "org/other", &interface, "child"), [choice("child.models.model", "external")]);
        let mut inherited = models.clone();
        inherited.push(choice("child.models.model", "same-slot-in-parent"));
        assert_eq!(
            external_choices(&inherited, "org/other", &interface, "child"),
            [choice("child.models.model", "external")],
        );
        assert!(external_choices(&inherited, "org/else", &interface, "child").is_empty());
        models.push(choice("org/main/child.models.model", "override"));
        assert_eq!(predict(&models), [choice("child.models.model", "override")]);
    }

    #[test]
    fn child_prediction_preserves_promoted_model_and_lora_precedence() {
        let package = "_/minimax-h3";
        let raw = api::builtins::find_by_application("h3:app").unwrap().interface_value();
        let interface = crate::published::promote_native_parent_entrypoint_models(package, &raw);
        let installation = Installation {
            package: package.into(),
            interface: serde_json::to_vec(&interface).unwrap(),
            ..Default::default()
        };
        let predict = |models: &[stored::ModelChoice]| predicted_choices(&installation, "generate", "ref2va_segment", models).unwrap();
        let source = "ref2va_segment.models.base_model";
        let canonical = stored::ModelChoice {
            parameter: "base_model".into(), model: "custom/base".into(),
            ..Default::default()
        };
        let lora = stored::DownloadAdapterRef { model: "custom/look".into(), strength: "0.6".into(), ..Default::default() };
        let overlay = stored::ModelChoice {
            parameter: "ref2va_segment_base_model".into(), adapters: vec![lora.clone()], ..Default::default()
        };
        let explicit = stored::ModelChoice {
            parameter: source.into(), model: "custom/child".into(), ..Default::default()
        };
        let mut choices = vec![canonical.clone(), overlay];
        let projected = predict(&choices);
        assert_eq!(projected.len(), 1);
        assert_eq!(projected[0].parameter, source);
        assert_eq!(projected[0].model, "custom/base");
        assert_eq!(projected[0].adapters, [lora.clone()]);

        // Child-scoped model override wins over parent canonical model, and keeps parent LoRA
        // when the child choice specifies no adapters of its own.
        choices.push(explicit.clone());
        assert_eq!(
            predict(&choices),
            [stored::ModelChoice { adapters: vec![lora], ..explicit.clone() }]
        );

        // Without a parent LoRA, explicit child model override stays clean.
        assert_eq!(predict(&[canonical, explicit.clone()]), [explicit]);
    }

    #[test]
    fn child_prediction_projects_deduplicated_promoted_slot_to_shared_children() {
        let package = "_/minimax-h3";
        let raw = api::builtins::find_by_application("h3:app").unwrap().interface_value();
        let interface = crate::published::promote_native_parent_entrypoint_models(package, &raw);
        let installation = Installation {
            package: package.into(),
            interface: serde_json::to_vec(&interface).unwrap(),
            ..Default::default()
        };
        let te_override = [stored::ModelChoice {
            parameter: "text_encoder".into(),
            model: "custom/te".into(),
            ..Default::default()
        }];
        let ref_projected =
            predicted_choices(&installation, "generate", "ref2va_segment", &te_override).unwrap();
        assert_eq!(
            ref_projected,
            [stored::ModelChoice {
                parameter: "ref2va_segment.models.text_encoder".into(),
                model: "custom/te".into(),
                ..Default::default()
            }]
        );
        let fl_projected =
            predicted_choices(&installation, "generate", "fl2va_segment", &te_override).unwrap();
        assert_eq!(
            fl_projected,
            [stored::ModelChoice {
                parameter: "fl2va_segment.models.text_encoder".into(),
                model: "custom/te".into(),
                ..Default::default()
            }]
        );

        // An explicit sibling-scoped override on `fl2va_segment.models.text_encoder` must NOT
        // leak onto `ref2va_segment`.
        let fl_only = [stored::ModelChoice {
            parameter: "fl2va_segment.models.text_encoder".into(),
            model: "custom/fl-only-te".into(),
            ..Default::default()
        }];
        assert!(
            predicted_choices(&installation, "generate", "ref2va_segment", &fl_only)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn child_prediction_merges_split_child_and_promoted_model_and_lora_overrides() {
        let package = "_/minimax-h3";
        let raw = api::builtins::find_by_application("h3:app").unwrap().interface_value();
        let interface = crate::published::promote_native_parent_entrypoint_models(package, &raw);
        let installation = Installation {
            package: package.into(),
            interface: serde_json::to_vec(&interface).unwrap(),
            ..Default::default()
        };
        let predict = |models: &[stored::ModelChoice]| {
            predicted_choices(&installation, "generate", "ref2va_segment", models).unwrap()
        };
        let source = "ref2va_segment.models.base_model";
        let parent_lora = stored::DownloadAdapterRef {
            model: "custom/parent-look".into(),
            strength: "0.6".into(),
            ..Default::default()
        };
        let child_lora = stored::DownloadAdapterRef {
            model: "custom/child-look".into(),
            strength: "0.8".into(),
            ..Default::default()
        };

        // Case A: child-scoped model override + promoted parent LoRA override.
        let case_a = [
            stored::ModelChoice {
                parameter: source.into(),
                model: "custom/child-base".into(),
                release: "1.0.0".into(),
                ..Default::default()
            },
            stored::ModelChoice {
                parameter: "ref2va_segment_base_model".into(),
                adapters: vec![parent_lora.clone()],
                ..Default::default()
            },
        ];
        assert_eq!(
            predict(&case_a),
            [stored::ModelChoice {
                parameter: source.into(),
                model: "custom/child-base".into(),
                release: "1.0.0".into(),
                adapters: vec![parent_lora.clone()],
                ..Default::default()
            }]
        );

        // Case B: promoted parent model override + child-scoped LoRA override (child LoRA also
        // beats any parent LoRA while inheriting the parent model override).
        let case_b = [
            stored::ModelChoice {
                parameter: "base_model".into(),
                model: "custom/parent-base".into(),
                release: "2.0.0".into(),
                ..Default::default()
            },
            stored::ModelChoice {
                parameter: "ref2va_segment_base_model".into(),
                adapters: vec![parent_lora],
                ..Default::default()
            },
            stored::ModelChoice {
                parameter: source.into(),
                adapters: vec![child_lora.clone()],
                ..Default::default()
            },
        ];
        assert_eq!(
            predict(&case_b),
            [stored::ModelChoice {
                parameter: source.into(),
                model: "custom/parent-base".into(),
                release: "2.0.0".into(),
                adapters: vec![child_lora.clone()],
                ..Default::default()
            }]
        );

        // Explicit child model + adapters wins over both parent model and parent LoRA.
        let explicit_both = stored::ModelChoice {
            parameter: source.into(),
            model: "custom/child-base".into(),
            adapters: vec![child_lora],
            ..Default::default()
        };
        let mut with_both = vec![
            stored::ModelChoice {
                parameter: "base_model".into(),
                model: "custom/parent-base".into(),
                ..Default::default()
            },
            explicit_both.clone(),
        ];
        with_both.push(stored::ModelChoice {
            parameter: "ref2va_segment_base_model".into(),
            adapters: vec![stored::DownloadAdapterRef {
                model: "custom/parent-look".into(),
                strength: "0.5".into(),
                ..Default::default()
            }],
            ..Default::default()
        });
        assert_eq!(predict(&with_both), [explicit_both]);
    }

    #[test]
    fn need_wanted_objects_handles_component_object_fallback_and_full_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();

        let fl2va = ObjectRef::of(&[1u8; 64]);
        let ref2va = ObjectRef::of(&[2u8; 64]);
        let unowned = ObjectRef::of(&[3u8; 64]);
        let tok = ObjectRef::of(b"{\"vocab\":{}}");
        let mut tok_assets = BTreeMap::new();
        tok_assets.insert("tokenizer.json".into(), tok.clone());

        let header = Header::new(
            vec![fl2va.clone(), ref2va.clone(), unowned.clone()],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("diffusers", "0", "Transformer"),
                    config: Config::new(),
                    tensors: vec![Tensor {
                        key: "a".into(),
                        dtype: Dtype::U8,
                        shape: vec![64],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "transformer_ref".into(),
                    class: ClassRef::new("diffusers", "0", "TransformerRef"),
                    config: Config::new(),
                    tensors: vec![Tensor {
                        key: "b".into(),
                        dtype: Dtype::U8,
                        shape: vec![64],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 64 }),
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "tokenizer".into(),
                    class: ClassRef::new("transformers", "5", "Tokenizer"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: tok_assets,
                    config_file: None,
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        // 1. Component-scoped need pulls `transformer_ref` + companion `tokenizer`, NOT `transformer`.
        let comp_objs = need_wanted_objects(&ck, &["transformer_ref".into()], &ref2va.sha256);
        assert!(comp_objs.contains(&ref2va));
        assert!(comp_objs.contains(&tok));
        assert!(!comp_objs.contains(&fl2va));

        // 2. Explicit object fallback when `components` is empty pulls ONLY that object.
        let obj_only = need_wanted_objects(&ck, &[], &unowned.sha256);
        assert_eq!(obj_only, vec![unowned.clone()]);

        // 3. Empty `components` + empty `object` pulls every component's objects (legacy full need).
        let all_objs = need_wanted_objects(&ck, &[], "");
        assert!(all_objs.contains(&fl2va));
        assert!(all_objs.contains(&ref2va));
        assert!(all_objs.contains(&tok));
    }

    #[test]
    fn need_wanted_objects_filtered_skips_excluded_tensors_and_selects_only_requested_repo_files() {
        let dir = tempfile::tempdir().unwrap();
        let store = tensorfs::store::Store::shared(dir.path()).unwrap();

        let core_chunk = ObjectRef::of(&[1u8; 64]);
        let adaln_chunk = ObjectRef::of(&[2u8; 64]);
        let table_idx = ObjectRef::of(b"{\"format\":\"cozy.tables/1\",\"tables\":{}}");
        let table_bin = ObjectRef::of(b"adaln-table-bytes");
        let extra_doc = ObjectRef::of(b"extra-unused-readme");

        let header = Header::new(
            vec![core_chunk.clone(), adaln_chunk.clone()],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0", "MiniMaxH3"),
                config: Config::new(),
                tensors: vec![
                    Tensor {
                        key: "transformer_blocks.0.attn.to_q.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![64],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
                    },
                    Tensor {
                        key: "transformer_blocks.0.adaln_proj.linear.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![64],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 64 }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let mut files = BTreeMap::new();
        files.insert("tables/index.json".into(), table_idx.clone());
        files.insert("tables/adaln_fl2va.safetensors".into(), table_bin.clone());
        files.insert("README.md".into(), extra_doc.clone());
        let tree_ref = store
            .put_tree(&tensorfs::format::Tree::of("bf16", header_ref.clone(), &files).unwrap())
            .unwrap();
        let ck = store.at_checkpoint(&tree_ref).unwrap();

        let req = crate::device_executor::ModelNeed {
            manifest: header_ref.id(),
            components: Vec::new(),
            object: String::new(),
            objects: vec![
                core_chunk.sha256.clone(),
                table_idx.sha256.clone(),
                table_bin.sha256.clone(),
            ],
        };
        let wanted = need_wanted_objects_filtered(&ck, None, &req).unwrap();
        assert!(wanted.contains(&core_chunk));
        assert!(!wanted.contains(&adaln_chunk), "excluded adaln chunk must be skipped");
        assert!(wanted.contains(&table_idx));
        assert!(wanted.contains(&table_bin));
        assert!(!wanted.contains(&extra_doc), "unrequested repo files must be skipped");

        // Repo-file-only need skips all weight chunks.
        let repo_only = crate::device_executor::ModelNeed {
            manifest: header_ref.id(),
            components: Vec::new(),
            object: String::new(),
            objects: vec![table_idx.sha256.clone()],
        };
        assert_eq!(
            need_wanted_objects_filtered(&ck, None, &repo_only).unwrap(),
            vec![table_idx]
        );
    }

    #[test]
    fn what_nobody_asked_for_gives_way_and_an_unknown_priority_is_normal() {
        let guess = crate::journal::Invocation { background: true, ..Default::default() };
        assert_eq!(guess.priority(), api::machine::Priority::Batch);
        let mut newer = serde_json::to_value(crate::journal::Invocation::default()).unwrap();
        newer["priority"] = "later".into();
        assert_eq!(serde_json::from_value::<crate::journal::Invocation>(newer).unwrap().priority, api::machine::Priority::Normal);
    }

    #[test]
    fn cr358_need_fetch_coordinator_cancels_shared_stop_only_when_last_waiter_cancels() {
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        let coord = Arc::new(NeedFetchCoordinator::default());
        let key = NeedFetchKey {
            origin: "https://hub.example".into(),
            objects: vec!["sha-heavy-blob".into()],
        };

        let (fetch_started_tx, fetch_started_rx) = mpsc::channel();
        let (fetch_stopped_tx, fetch_stopped_rx) = mpsc::channel();
        let fetch_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        let stop_a = Stop::default();
        let stop_b = Stop::default();

        // Waiter A starts the fetch.
        let coord_a = Arc::clone(&coord);
        let key_a = key.clone();
        let stop_a_bg = stop_a.clone();
        let calls_a = Arc::clone(&fetch_calls);
        let waiter_a = std::thread::spawn(move || {
            coord_a.fetch_or_join(key_a, &stop_a_bg, move |fetch_stop| {
                calls_a.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let _ = fetch_started_tx.send(fetch_stop.clone());
                // Wait until cancelled.
                while !fetch_stop.is_cancelled() {
                    fetch_stop.sleep(Duration::from_millis(10));
                }
                let _ = fetch_stopped_tx.send(());
                tensorfs::err::refuse(tensorfs::err::Code::TRANSFER_FAILED, "stopped")
            })
        });

        let shared_fetch_stop = fetch_started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(fetch_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // Waiter B joins the exact same in-flight fetch (no second fetch started!).
        let coord_b = Arc::clone(&coord);
        let key_b = key.clone();
        let stop_b_bg = stop_b.clone();
        let calls_b = Arc::clone(&fetch_calls);
        let waiter_b = std::thread::spawn(move || {
            coord_b.fetch_or_join(key_b, &stop_b_bg, move |_| {
                calls_b.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(())
            })
        });
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(fetch_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // Cancel Waiter A -> Waiter A returns "cancelled" immediately, while shared fetch stays alive for B!
        let t_a = Instant::now();
        stop_a.cancel();
        let res_a = waiter_a.join().unwrap();
        assert_eq!(res_a.unwrap_err().0, "cancelled");
        assert!(t_a.elapsed() < Duration::from_millis(500));
        assert!(
            !shared_fetch_stop.is_cancelled(),
            "shared fetch must NOT be stopped while Waiter B is still waiting"
        );

        // Cancel Waiter B (last waiter) -> Waiter B returns "cancelled" AND shared fetch stops immediately!
        let t_b = Instant::now();
        stop_b.cancel();
        let res_b = waiter_b.join().unwrap();
        assert_eq!(res_b.unwrap_err().0, "cancelled");
        assert!(t_b.elapsed() < Duration::from_millis(500));
        assert!(
            shared_fetch_stop.is_cancelled(),
            "cancelling the last waiter must stop the shared fetch immediately"
        );
        fetch_stopped_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_machine_that_keeps_projects_runs_a_package_only_by_its_digest() {
        for keeps in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let store = crate::storage::open(&dir.path().join("store")).unwrap();
            let machine = crate::origin::Machine::new(store.clone(), None).unwrap();
            let service = crate::service::Service::open_with_options(
                &dir.path().join("engine"), &dir.path().join("gens"), 1, store, true, api::config::EncryptObjects::Ephemeral, false, crate::sealed_vault::no_swap, keeps,
            ).unwrap();
            service.engine.sealed_vault().unwrap().unlock_scope("project:a", [1; 32], "actor").unwrap();
            let runs = Runs {
                objects: Arc::new(crate::objects::Objects::new(service.engine.clone())),
                publisher: crate::published::Publisher::new(machine),
                service,
                own_hub: None,
                contexts: Default::default(),
                projection: Default::default(),
                wasm_memo: Default::default(),
                need_fetches: Default::default(),
            };
            let asker = Asker { owner: String::new(), providers: Default::default(), gpus: 0, order: 0 };
            let refused = |digest: &str| {
                let release = ("acme/tool".to_owned(), "1.0.0".to_owned(), digest.to_owned(), String::new());
                crate::sealed_vault::within_scope("project:a".into(), || {
                    runs.resolve("actor", "a-run", None, Some(release), None, &asker, "run", &[], "", &json!({}), None, None).err().unwrap().code
                })
            };
            assert_eq!(refused("") == "release_unpinned", keeps);
            // With one it's asked for at its Hub, which this run has none of.
            assert_ne!(refused(&format!("sha256:{}", "a".repeat(64))), "release_unpinned");
        }
    }

    #[test]
    fn cl1497_wasm_to_wasm_child_spec_resolution_cycle_depth_allowlist_and_actor_isolation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (engine_dir, gens_dir) = (dir.path().join("engine"), dir.path().join("gens"));
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&gens_dir).unwrap();
        let store = crate::storage::open(&dir.path().join("store")).unwrap();
        let machine = crate::origin::Machine::new(store.clone(), None).unwrap();
        let service =
            crate::service::Service::open(&engine_dir, &gens_dir, 1, store.clone()).unwrap();
        let runs = Arc::new(Runs {
            objects: Arc::new(crate::objects::Objects::new(service.engine.clone())),
            publisher: crate::published::Publisher::new(machine),
            service: service.clone(),
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            wasm_memo: Default::default(),
            need_fetches: Default::default(),
        });

        let write_wasm_gen = |id: &str, pkg: &str, ver: &str, iface: &Value| {
            let gen_dir = gens_dir.join(id);
            std::fs::create_dir_all(&gen_dir).unwrap();
            std::fs::write(gen_dir.join(".hold"), b"").unwrap();
            let wasm_path = gen_dir.join("module.wasm");
            std::fs::write(&wasm_path, b"\0asm\x01\x00\x00\x00").unwrap();
            let rec = crate::catalog::Generation {
                identity: id.into(),
                package: pkg.into(),
                version: ver.into(),
                application: "wasm:app".into(),
                native_executor: Some(crate::native_executor::NativeExecutor::StrassenWasm {
                    binary: std::env::current_exe().unwrap(),
                    multi_call: false,
                    wasm_module: wasm_path,
                    wasm_sha256: "a".repeat(64),
                    uses_custom_gpu_kernels: false,
                }),
                dependencies: vec![],
                interface: iface.clone(),
                source_digest: String::new(),
                environment: id.into(),
            };
            std::fs::write(
                gen_dir.join("generation.json"),
                serde_json::to_vec(&rec).unwrap(),
            )
            .unwrap();
            let module = ::api::hub::release::Module { sha256: "a".repeat(64), length: 8 };
            std::fs::write(gen_dir.join("release.json"), serde_json::to_vec(&::api::hub::release::Release::own(iface, Some(&module))).unwrap()).unwrap();
        };

        let parent_iface = json!({
            "format": "cozy.package/1",
            "package": "acme/parent-wf",
            "release": "0.1.0",
            "module": { "sha256": "a".repeat(64), "length": 8, "world": "cozy:package@0.3.0" },
            "functions": [{
                "name": "orchestrate",
                "accelerator": false,
                "request": { "fields": [{ "name": "prompt", "type": "str", "wire": "required" }] },
                "result": { "fields": [{ "name": "text", "type": "str" }] },
                "calls": [
                    { "package": "acme/child-filter", "function": "apply" },
                    { "package": "acme/remote-pkg", "function": "render", "release": "0.3.0", "release_digest": format!("sha256:{}", "b".repeat(64)), "schema_hash": "aabbccddeeff0011" },
                    { "package": "_/flux.3-klein", "function": "image", "release": "0.13.2" }
                ]
            },
            {
                "name": "locked_down",
                "accelerator": false,
                "request": { "fields": [] },
                "result": { "fields": [] },
                "calls": []
            }]
        });
        let child_iface = json!({
            "format": "cozy.package/1",
            "package": "acme/child-filter",
            "release": "0.2.0",
            "module": { "sha256": "a".repeat(64), "length": 8, "world": "cozy:package@0.3.0" },
            "functions": [
                {
                    "name": "apply",
                    "accelerator": false,
                    "request": { "fields": [{ "name": "strength", "type": "float", "wire": "optional", "default": 0.5 }] },
                    "result": { "fields": [{ "name": "text", "type": "str" }] },
                    "calls": [{ "package": "_/flux.3-klein", "function": "image" }]
                },
                {
                    "name": "secret_internal",
                    "internal": true,
                    "accelerator": false,
                    "request": { "fields": [] },
                    "result": { "fields": [] }
                }
            ]
        });
        let bob_iface = json!({
            "format": "cozy.package/1",
            "package": "bob/private-tool",
            "release": "0.1.0",
            "module": { "sha256": "a".repeat(64), "length": 8, "world": "cozy:package@0.3.0" },
            "functions": [{
                "name": "run",
                "accelerator": false,
                "request": { "fields": [] },
                "result": { "fields": [] }
            }]
        });

        let gen_parent = "1".repeat(32);
        let gen_child = "2".repeat(32);
        let gen_bob = "3".repeat(32);
        write_wasm_gen(&gen_parent, "acme/parent-wf", "0.1.0", &parent_iface);
        write_wasm_gen(&gen_child, "acme/child-filter", "0.2.0", &child_iface);
        write_wasm_gen(&gen_bob, "bob/private-tool", "0.1.0", &bob_iface);

        service
            .engine
            .bind_installation(Installation {
                actor: "alice".into(),
                alias: "inst-parent".into(),
                generation: gen_parent.clone(),
                package: "acme/parent-wf".into(),
                release: "0.1.0".into(),
                interface: serde_json::to_vec(&parent_iface).unwrap(),
                ..Default::default()
            })
            .unwrap();
        service
            .engine
            .bind_installation(Installation {
                actor: "alice".into(),
                alias: "inst-child".into(),
                generation: gen_child.clone(),
                package: "acme/child-filter".into(),
                release: "0.2.0".into(),
                interface: serde_json::to_vec(&child_iface).unwrap(),
                ..Default::default()
            })
            .unwrap();
        service
            .engine
            .bind_installation(Installation {
                actor: "bob".into(),
                alias: "inst-bob".into(),
                generation: gen_bob.clone(),
                package: "bob/private-tool".into(),
                release: "0.1.0".into(),
                interface: serde_json::to_vec(&bob_iface).unwrap(),
                ..Default::default()
            })
            .unwrap();

        let accept_exec = |actor: &str, id: &str, parent_id: &str, pkg: &str, gen_id: &str, ep: &str, inst_alias: &str| {
            let inv = crate::journal::Invocation {
                package: pkg.into(),
                generation: gen_id.into(),
                module: "wasm:app".into(),
                entrypoint: ep.into(),
                input: json!({}),
                parent: parent_id.into(),
                priority: api::machine::Priority::Interactive,
                ..Default::default()
            };
            let accepted = service
                .engine
                .with_journal(|j| {
                    j.accept_runs(
                        actor,
                        vec![crate::journal::Accepting {
                            id,
                            digest: id,
                            invocation: inv.clone(),
                            objects: &[],
                            spec: &[],
                        }],
                    )
                })
                .unwrap();
            let exec = accepted.into_iter().next().unwrap().unwrap().0;
            let key = service.engine.run_key(&exec.id);
            runs.contexts.lock().unwrap().insert(
                key,
                RunContext {
                    installation: inst_alias.into(),
                    ..Default::default()
                },
            );
            exec
        };

        let root_a = accept_exec("alice", "req-a", "", "acme/parent-wf", &gen_parent, "orchestrate", "inst-parent");
        // What's here serves the calls of its owner's run too, which nobody sends again with a sign-in (cr-798).
        let owners = hub::Source { local: hub::Local::Signs, ..hub::Source::new("https://hub.example", None, None).unwrap() };
        runs.contexts.lock().unwrap().get_mut(&service.engine.run_key(&root_a.id)).unwrap().hub = Some(owners.for_calls());

        // 1. `.wasm` parent calling another installed `.wasm` child succeeds via `Runs::child_spec`!
        let child_target = ChildTarget {
            package: "acme/child-filter".into(),
            application: "wasm:app".into(),
            installation: Some("inst-child".into()),
            ..Default::default()
        };
        let spec = runs
            .child_spec("alice", &root_a.id, &child_target, "apply", json!({ "strength": 0.4 }), vec![], "d1", &[])
            .expect("wasm parent -> installed wasm child must succeed");
        assert!(
            matches!(spec.source, Source::Installation(ref alias) if alias == "inst-child"),
            "expected Source::Installation(inst-child)"
        );
        assert_eq!(spec.entrypoint, "apply");
        assert_eq!(spec.parent, root_a.id);
        assert_eq!(spec.hub.unwrap().local, hub::Local::Serves);
        assert_eq!(spec.priority, api::machine::Priority::Interactive, "a call has its caller's priority");

        // 2. `.wasm` parent calling declared remote release resolves uniformly to `Source::Release` with pins!
        let remote_target = ChildTarget {
            package: "acme/remote-pkg".into(),
            ..Default::default()
        };
        let remote_spec = runs
            .child_spec("alice", &root_a.id, &remote_target, "render", json!({}), vec![], "d2", &[])
            .expect("declared remote release must resolve cleanly");
        assert_eq!(remote_spec.priority, api::machine::Priority::Interactive);
        match remote_spec.source {
            Source::Release { package, release, digest, .. } => {
                assert_eq!(package, "acme/remote-pkg");
                assert_eq!(release, "0.3.0");
                assert_eq!(digest, format!("sha256:{}", "b".repeat(64)));
            }
            _ => panic!("expected Source::Release for declared remote release"),
        }
        assert_eq!(
            remote_spec.expected_schema_hash.as_deref(),
            Some("aabbccddeeff0011"),
            "pinned calls[].schema_hash must propagate into Spec.expected_schema_hash (P1-2)"
        );

        // A built-in is the machine's own: neither the number pinned nor what an earlier Cozy installed matters (cl-1546).
        let gen_klein = "4".repeat(32);
        let native = crate::native_executor::NativeExecutor::Strassen(std::env::current_exe().unwrap());
        let earlier = api::builtins::find("_/flux.3-klein").unwrap().interface_value();
        crate::published::publish_native_generation(&gens_dir, &gen_klein, "_/flux.3-klein", "0.13.2", &earlier, "", &native).unwrap();
        service.engine.bind_installation(Installation {
            actor: "alice".into(), alias: "inst-klein".into(), generation: gen_klein, package: "_/flux.3-klein".into(),
            release: "0.13.2".into(), interface: serde_json::to_vec(&earlier).unwrap(), ..Default::default()
        }).unwrap();
        let klein = ChildTarget { package: "_/flux.3-klein".into(), ..Default::default() };
        let spec = runs.child_spec("alice", &root_a.id, &klein, "image", json!({}), vec![], "d-klein", &[]).expect("Cozy's own has it");
        assert!(matches!(spec.source, Source::Release { ref package, .. } if package == "_/flux.3-klein"));

        // The same for a call from a package that runs in the engine itself, whatever it puts into the name.
        let words = [("acme/some-words", None, "run"), ("_/flux.3-klein", None, "edit"), ("_/qwen3.5", None, "ask"), ("acme/parent-wf", Some("0.0.9"), "locked_down"),
            ("acme/child-filter", Some("0.2.0-some-words"), "apply"), ("acme/remote-pkg", Some("0.3.1"), "render")];
        for (package, release, function) in words {
            let refused = runs.child_package_call(&root_a, "a-request", "an-intent", package, release, function, json!({}), vec![]).err().unwrap();
            assert_eq!(refused.code, "child_undeclared", "{package}/{function}");
        }
        // From what's installed to the call: a package that's listed without a release is found, whichever release of it is here.
        let held = runs.service.catalog.resolve(&gen_parent).unwrap();
        let target = crate::calls::target_of(&held.record, "orchestrate", &runs.service.engine.installations("alice").unwrap(), "acme/child-filter", "apply").unwrap();
        assert_eq!(target.release.as_deref(), Some("0.2.0"));
        let spec = runs.child_spec("alice", &root_a.id, &target, "apply", json!({}), vec![], "d-found", &[]).unwrap();
        assert!(matches!(spec.source, Source::Installation(ref alias) if alias == "inst-child"));

        // What's installed serves a call that pins a digest only if it's that release.
        let child = runs.service.engine.installation("alice", "inst-child").unwrap().unwrap();
        let released = crate::published::release_digest(&gens_dir.join(&child.generation)).unwrap();
        assert!(runs.is_pinned(&child, None) && runs.is_pinned(&child, Some(&released)) && !runs.is_pinned(&child, Some(&format!("sha256:{}", "b".repeat(64)))));

        // What its run came with fills in what the list leaves out: the installed one serves only if it's that release.
        let key = service.engine.run_key(&root_a.id);
        let came = |package: &str, release: &str, digest: &str| {
            let card = format!("sha256:{}", "c".repeat(64));
            let release = api::machine::Release { package: package.into(), release: release.into(), digest: digest.into(), card };
            runs.contexts.lock().unwrap().get_mut(&key).unwrap().releases = Arc::new([release]);
        };
        let spec_of = |target: &ChildTarget, function: &str| runs.child_spec("alice", &root_a.id, target, function, json!({}), vec![], "d-came", &[]).unwrap();
        let (listed, other) = (format!("sha256:{}", "b".repeat(64)), format!("sha256:{}", "d".repeat(64)));
        came("acme/child-filter", "0.2.0", &released);
        assert!(matches!(spec_of(&target, "apply").source, Source::Installation(ref alias) if alias == "inst-child"));
        came("acme/child-filter", "0.3.0", &other);
        let spec = spec_of(&target, "apply");
        assert!(matches!(&spec.source, Source::Release { release, digest, card, .. } if release == "0.3.0" && *digest == other && card.ends_with("cc")));
        assert_eq!(spec.calls.len(), 1, "a call has its run's");
        // What the list says itself stays.
        came("acme/remote-pkg", "0.3.0", &other);
        assert!(matches!(&spec_of(&remote_target, "render").source, Source::Release { digest, card, .. } if *digest == listed && card.is_empty()));
        came("acme/remote-pkg", "0.3.0", &listed);
        assert!(matches!(&spec_of(&remote_target, "render").source, Source::Release { digest, card, .. } if *digest == listed && card.ends_with("cc")));
        runs.contexts.lock().unwrap().get_mut(&key).unwrap().releases = Default::default();

        // A model is handed on by its checkpoint, never named: not here, nor as a LoRA or a source.
        let choice = |set: fn(&mut stored::ModelChoice)| {
            let mut choice = stored::ModelChoice { parameter: "image.models.model".into(), ..Default::default() };
            set(&mut choice);
            choice
        };
        for named in [
            choice(|choice| choice.model = "acme/some-model".into()),
            choice(|choice| choice.source = "hf://acme/some-model@main".into()),
            choice(|choice| choice.adapters = vec![stored::DownloadAdapterRef { model: "acme/some-lora".into(), ..Default::default() }]),
        ] {
            let refused = runs.child_spec("alice", &root_a.id, &klein, "image", json!({}), vec![], "d-named", &[named]).err().unwrap();
            assert_eq!(refused.code, "child_undeclared");
        }

        // Verify post-fetch `verify_resolved_schema_hash` enforces exact pinned hash match (`P1-2`).
        let fetched_fn = &child_iface["functions"][0];
        let real_hash = api::interface::function_schema_hash("acme/child-filter", fetched_fn).unwrap();
        verify_resolved_schema_hash("acme/child-filter", "apply", fetched_fn, None, Some(&real_hash))
            .expect("matching resolved release schema_hash must pass");
        let mismatch_err = verify_resolved_schema_hash(
            "acme/child-filter",
            "apply",
            fetched_fn,
            None,
            Some("aabbccddeeff0011"),
        )
        .unwrap_err();
        assert_eq!(mismatch_err.code, "schema_mismatch");

        // Explicit `"calls": []` forbids ALL child calls (`P2-1`).
        let locked_parent = accept_exec("alice", "req-locked", "", "acme/parent-wf", &gen_parent, "locked_down", "inst-parent");
        let locked_err = runs
            .child_spec(
                "alice",
                &locked_parent.id,
                &ChildTarget { package: "_/flux.3-klein".into(), ..Default::default() },
                "generate",
                json!({}),
                vec![],
                "d-locked",
                &[],
            )
            .err()
            .expect("explicit calls: [] must refuse all child calls");
        assert_eq!(locked_err.code, "child_undeclared");

        // 3. Undeclared target when manifest specifies `calls` allowlist is rejected loudly!
        let undeclared_err = runs
            .child_spec(
                "alice",
                &root_a.id,
                &ChildTarget { package: "bob/private-tool".into(), ..Default::default() },
                "run",
                json!({}),
                vec![],
                "d3",
                &[],
            )
            .err()
            .expect("undeclared target must be refused");
        assert_eq!(undeclared_err.code, "child_undeclared");

        // 4. Child `B` (without a `calls` allowlist) trying to invoke actor `"bob"`'s private `.wasm`
        //    package fails actor authorization (`child_undeclared`), AND invoking B's cycle back to A
        //    (`A -> B -> A`) fails loudly with `child_cycle_detected`!
        let child_b = accept_exec("alice", "req-b", &root_a.id, "acme/child-filter", &gen_child, "apply", "inst-child");
        let cross_actor = runs
            .child_spec(
                "alice",
                &child_b.id,
                &ChildTarget { package: "bob/private-tool".into(), ..Default::default() },
                "run",
                json!({}),
                vec![],
                "d4",
                &[],
            )
            .err()
            .expect("cross-actor wasm call must be refused");
        assert_eq!(cross_actor.code, "child_undeclared");

        let cycle_err = runs
            .child_spec(
                "alice",
                &child_b.id,
                &ChildTarget { package: "acme/parent-wf".into(), installation: Some("inst-parent".into()), ..Default::default() },
                "orchestrate",
                json!({}),
                vec![],
                "d5",
                &[],
            )
            .err()
            .expect("A -> B -> A cycle must be rejected loudly");
        assert_eq!(cycle_err.code, "child_cycle_detected");
        assert!(
            cycle_err.message.contains("acme/parent-wf/orchestrate")
                && cycle_err.message.contains("acme/child-filter/apply"),
            "cycle error should name full chain: {}",
            cycle_err.message
        );

        // Direct self-cycle `B/apply -> B/apply` is also rejected loudly.
        let self_cycle = runs
            .child_spec(
                "alice",
                &child_b.id,
                &ChildTarget { package: "acme/child-filter".into(), installation: Some("inst-child".into()), ..Default::default() },
                "apply",
                json!({}),
                vec![],
                "d6",
                &[],
            )
            .err()
            .expect("B/apply -> B/apply self-cycle must be rejected loudly");
        assert_eq!(self_cycle.code, "child_cycle_detected");

        // 5. Depth > MAX_CHILD_DEPTH (4) is rejected loudly with `child_depth_exceeded`!
        let c1 = accept_exec("alice", "d-1", &child_b.id, "acme/pkg-c", &gen_child, "step1", "inst-child");
        let c2 = accept_exec("alice", "d-2", &c1.id, "acme/pkg-d", &gen_child, "step2", "inst-child");
        let c3 = accept_exec("alice", "d-3", &c2.id, "acme/pkg-e", &gen_child, "step3", "inst-child");
        let depth_err = runs
            .child_spec(
                "alice",
                &c3.id,
                &ChildTarget { package: "_/flux.3-klein".into(), ..Default::default() },
                "generate",
                json!({}),
                vec![],
                "d7",
                &[],
            )
            .err()
            .expect("depth > MAX_CHILD_DEPTH must be rejected loudly");
        assert_eq!(depth_err.code, "child_depth_exceeded");

        // 6. A built-in child is this Cozy's own release (both `child_spec` and `child_package_call_source`), so the Hub isn't asked.
        let klein_spec = runs
            .child_spec(
                "alice",
                &child_b.id,
                &ChildTarget { package: "_/flux.3-klein".into(), ..Default::default() },
                "image",
                json!({ "prompt": "a fox" }),
                vec![],
                "d-klein-unpinned",
                &[],
            )
            .expect("unpinned built-in child_spec must resolve cleanly");
        match klein_spec.source {
            Source::Release { package, release, .. } => {
                assert_eq!(package, "_/flux.3-klein");
                assert_eq!(release, api::release());
            }
            _ => panic!("expected Source::Release for unpinned _/flux.3-klein child"),
        }

        match child_package_call_source(None, "_/flux.3-klein", None, None, "") {
            Source::Release { package, release, .. } => {
                assert_eq!(package, "_/flux.3-klein");
                assert_eq!(release, api::release());
            }
            _ => panic!("expected Source::Release for unpinned built-in child_package_call"),
        }
        match child_package_call_source(None, "flux.3-klein", Some("  "), None, "") {
            Source::Release { package, release, .. } => {
                assert_eq!(package, "_/flux.3-klein");
                assert_eq!(release, api::release());
            }
            _ => panic!("expected blank release on built-in alias to default to embedded release"),
        }
        match child_package_call_source(None, "_/flux.3-klein", Some("9.9.9"), None, "") {
            Source::Release { package, release, .. } => {
                assert_eq!(package, "_/flux.3-klein");
                assert_eq!(release, api::release());
            }
            _ => panic!("a built-in is this Cozy's own, whatever release is asked"),
        }
        match child_package_call_source(None, "acme/custom-pkg", None, None, "") {
            Source::Release { package, release, .. } => {
                assert_eq!(package, "acme/custom-pkg");
                assert!(release.is_empty());
            }
            _ => panic!("non-builtin unpinned package must leave release empty for Hub lookup"),
        }
        match child_package_call_source(
            Some(Installation {
                alias: "inst-local".into(),
                ..Default::default()
            }),
            "_/flux.3-klein",
            None,
            None,
            "",
        ) {
            Source::Installation(alias) => assert_eq!(alias, "inst-local"),
            _ => panic!("local installation must win over Source::Release"),
        }

        // 7. Native weightless built-in `_/prompt-enhancer/enhance` calls this Cozy's own `_/qwen3.5/ask` (`cl-1496`,
        //    `cl-1479`) and refuses undeclared built-ins.
        let pe = api::builtins::find("_/prompt-enhancer").expect("prompt-enhancer builtin");
        let pe_iface = pe.interface_value();
        let gen_pe = "4".repeat(32);
        write_wasm_gen(&gen_pe, "_/prompt-enhancer", api::release(), &pe_iface);
        service
            .engine
            .bind_installation(Installation {
                actor: "alice".into(),
                alias: "inst-pe".into(),
                generation: gen_pe.clone(),
                package: "_/prompt-enhancer".into(),
                release: api::release().into(),
                interface: serde_json::to_vec(&pe_iface).unwrap(),
                ..Default::default()
            })
            .unwrap();
        let pe_exec = {
            let inv = crate::journal::Invocation {
                package: "_/prompt-enhancer".into(),
                generation: gen_pe.clone(),
                module: pe.application.into(),
                entrypoint: "enhance".into(),
                input: json!({}),
                parent: String::new(),
                ..Default::default()
            };
            let accepted = service
                .engine
                .with_journal(|j| {
                    j.accept_runs(
                        "alice",
                        vec![crate::journal::Accepting {
                            id: "req-pe",
                            digest: "req-pe",
                            invocation: inv.clone(),
                            objects: &[],
                            spec: &[],
                        }],
                    )
                })
                .unwrap();
            let exec = accepted.into_iter().next().unwrap().unwrap().0;
            let key = service.engine.run_key(&exec.id);
            runs.contexts.lock().unwrap().insert(
                key,
                RunContext {
                    installation: "inst-pe".into(),
                    ..Default::default()
                },
            );
            exec
        };
        let q35_spec = runs
            .child_spec(
                "alice",
                &pe_exec.id,
                &ChildTarget {
                    package: "_/qwen3.5".into(),
                    application: "qwen3_5:app".into(),
                    ..Default::default()
                },
                "ask",
                json!({ "prompt": "a red panda" }),
                vec![],
                "d-pe-q35",
                &[],
            )
            .expect("unpinned _/prompt-enhancer/enhance -> _/qwen3.5/ask must resolve cleanly");
        match q35_spec.source {
            Source::Release { package, release, .. } => {
                assert_eq!(package, "_/qwen3.5");
                assert_eq!(release, api::release());
            }
            _ => panic!("expected Source::Release for _/qwen3.5 child"),
        }
        let undeclared_err = runs
            .child_spec(
                "alice",
                &pe_exec.id,
                &ChildTarget { package: "_/flux.3-klein".into(), ..Default::default() },
                "image",
                json!({}),
                vec![],
                "d-pe-bad",
                &[],
            )
            .err()
            .expect("undeclared built-in child from _/prompt-enhancer/enhance must be refused");
        assert_eq!(undeclared_err.code, "child_undeclared");
    }

}
