//! Project-owned controller records, on the admitted project's existing SQLite connection.
use std::{path::PathBuf, sync::{Arc, Weak}, time::Duration};
use api::error::Error;
use rusqlite::{Connection, OptionalExtension as _, Transaction, params};
use crate::{api::Api, store::{self, Answer, StoreError}};
use super::{Project, Projects, vault};

/// Why a project takes no new work whose last lock ended work that it doesn't say yet (cl-1733).
pub(crate) const UNSAID: &str = "project_lock_unsaved";

/// A bounded operation on one verified mounted owner, under a read of its gate. Never retain across a worker wait.
pub(crate) struct ProjectStore {
    project: Arc<Project>,
    controller: Weak<crate::Calcifer>,
    _view: vault::Read,
    access: Access,
}
enum Access { Viewing, Work }

#[derive(Clone)]
pub(crate) struct RunOwner {
    project: Arc<Project>,
    controller: Weak<crate::Calcifer>,
}
/// A project as Calcifer's registry holds it, never what keeps it open: an unended run's route, a request or a view does.
#[derive(Clone)]
pub(crate) struct OpenProject {
    project: Weak<Project>,
    controller: Weak<crate::Calcifer>,
    /// This open's attach (`Calcifer::attach_project`): its unended runs routed, driven and exported.
    pub(crate) attached: bool,
    /// Attached once in this Calcifer's life: it may open again by itself once it closed.
    pub(crate) known: bool,
}
impl OpenProject {
    pub(crate) fn owner(&self) -> Option<RunOwner> { Some(RunOwner { project: self.project.upgrade()?, controller: self.controller.clone() }) }
    pub(crate) fn is(&self, owner: &RunOwner) -> bool { std::ptr::eq(self.project.as_ptr(), Arc::as_ptr(&owner.project)) }
    /// Whether it's open, and not as `owner` has it. Never holds it: its last holder closes it.
    pub(crate) fn another(&self, owner: &RunOwner) -> bool { self.project.strong_count() > 0 && !self.is(owner) }
}

impl RunOwner {
    pub(super) fn of(project: &Arc<Project>, calcifer: &Arc<crate::Calcifer>) -> Self { Self { project: project.clone(), controller: Arc::downgrade(calcifer) } }
    pub(crate) fn open(&self, attached: bool, known: bool) -> OpenProject { OpenProject { project: Arc::downgrade(&self.project), controller: self.controller.clone(), attached, known } }
    pub(crate) fn same_view(&self, other:&Self)->bool { Arc::ptr_eq(&self.project,&other.project) }
    pub(crate) fn project_id(&self) -> &str { &self.project.id }
    /// `Project::step`, refused once the project is stopped: what it owes is sent by whoever opens it next.
    pub(crate) fn step(&self) -> store::Result<super::Unended> { self.project.step().ok_or_else(|| StoreError::Locked("project_not_open".into())) }
    pub(crate) fn key(&self) -> String { self.project.key() }
    pub(crate) fn root(&self) -> &std::path::Path { &self.project.root }
    /// The keys of the rentals its renders order.
    pub(crate) fn orders(&self) -> Vec<String> {
        let asks = self.project.folder.walk_now().map(|walk| walk.walk.asks).unwrap_or_default();
        asks.iter().filter(|ask| ask.order.is_some()).map(|ask| super::order_key(&self.project.id, &ask.id)).collect()
    }
    pub(crate) fn in_place(&self) -> bool { self.project.in_place() }
    pub(crate) fn located(&self) -> super::Located { self.project.located() }
    /// Returns once the view it was opened in has closed, also if the project is open again by then.
    pub(crate) async fn closes(&self) {
        let mut revoked = vault::subscribe_revoked();
        while self.project.require_view().is_ok() {
            if revoked.changed().await.is_err() { return; }
        }
    }
    /// A read of the project for one write into it (cl-1060), waited for behind a lock that has its turn: the lock waits for the
    /// write, and none starts into a view the lock took.
    pub(crate) async fn writing(&self) -> Result<vault::Read, Error> {
        vault::admit_work(&self.project).await
    }
    /// The project's journal, under a read of its gate waited for in order: behind a transition that has the project, refused
    /// `project_locked` once a closing one has it, never `project_busy` for a moment's turn.
    pub(crate) fn store(&self) -> store::Result<ProjectStore> {
        let view = vault::admit_work_blocking(&self.project).map_err(project_error)?;
        Ok(ProjectStore { project: self.project.clone(), controller: self.controller.clone(), _view: view, access:Access::Work })
    }
    /// [`Self::store`] now or not at all (`project_busy` while a transition waits for the project or has it): for what reads every
    /// project, which skips one under a lock rather than wait on it (cl-1025).
    pub(crate) fn try_store(&self) -> store::Result<ProjectStore> {
        let view = vault::try_admit_work(&self.project).map_err(project_error)?;
        Ok(ProjectStore { project: self.project.clone(), controller: self.controller.clone(), _view: view, access:Access::Work })
    }
}

pub(crate) struct SealingStore<'a> {
    project: Arc<Project>,
    controller: Weak<crate::Calcifer>,
    authority: Authority<'a>,
}
/// What a [`SealingStore`] reads and writes under: a storage transition, or an inspection beside the project's readers, which only reads.
enum Authority<'a> {
    Transition(&'a vault::ProjectTransition),
    Inspection(&'a vault::ProjectInspection),
}
impl Authority<'_> {
    fn validate(&self, project: &Project) -> Result<(), Error> {
        match self { Self::Transition(transition) => transition.validate(project), Self::Inspection(inspection) => inspection.validate(project) }
    }
}
impl SealingStore<'_> {
    pub(crate) fn owner_id(&self)->Option<&str> {Some(&self.project.id)}
    pub(crate) fn read<T>(&self, read: impl FnOnce(&Connection) -> store::Result<T>) -> store::Result<T> {
        self.authority.validate(&self.project).map_err(project_error)?;
        self.project.folder.journal_read(read)
    }
    pub(crate) fn write<T>(&self, write: impl FnOnce(&Transaction<'_>) -> store::Result<T>) -> store::Result<T> {
        self.writable()?;
        self.project.folder.journal_write(write)
    }
    /// `write` of what the project's held rows keep too (`Folder::journal_write_held`).
    pub(crate) fn write_held<T>(&self, write: impl FnOnce(&Transaction<'_>) -> store::Result<T>) -> store::Result<T> {
        self.writable()?;
        self.project.folder.journal_write_held(write)
    }
    /// What a person reads while the disk refuses what the project saves.
    pub(super) fn refusal(&self) -> Option<Error> { self.project.folder.refusal() }
    fn writable(&self) -> store::Result<()> {
        if matches!(self.authority, Authority::Inspection(_)) { return Err(StoreError::Locked("project_inspection".into())); }
        self.authority.validate(&self.project).map_err(project_error)
    }
    pub(crate) fn admit_submission(&self, _new: &store::NewRun) -> store::Result<()> {
        Err(StoreError::Locked("project_transition".into()))
    }
    pub(crate) fn require_machine(&self, name: &str) -> store::Result<()> {
        let controller = self.controller.upgrade().ok_or_else(|| StoreError::Protected("controller_stopped".into()))?;
        controller.maintenance_store().machine(name)?.ok_or_else(|| StoreError::UnknownMachine(name.into())).map(drop)
    }
    pub(crate) fn keep_machine(&self, machine: &store::MachineRow) -> store::Result<()> {
        let controller = self.controller.upgrade().ok_or_else(|| StoreError::Protected("controller_stopped".into()))?;
        controller.maintenance_store().put_machine(machine)
    }
    /// Machines are global: a project's journal reads whether one is a rental from Calcifer's own list.
    pub(crate) fn rental(&self, _tx: &Transaction<'_>, name: &str) -> store::Result<bool> {
        let controller = self.controller.upgrade().ok_or_else(|| StoreError::Protected("controller_stopped".into()))?;
        Ok(controller.maintenance_store().machine(name)?.is_some_and(|machine| machine.kind == api::calcifer::MachineKind::Rental))
    }
    /// Whether the machine ever served, from Calcifer's own list, as `rental`.
    pub(crate) fn served(&self, _tx: &Transaction<'_>, name: &str) -> store::Result<bool> {
        let controller = self.controller.upgrade().ok_or_else(|| StoreError::Protected("controller_stopped".into()))?;
        Ok(controller.maintenance_store().machine(name)?.is_some_and(|machine| machine.served))
    }
    pub(crate) fn append_diagnostic(&self, code: &'static str, detail: &str) -> store::Result<()> {
        self.write(|tx| { tx.execute("INSERT INTO project_diagnostics(at_ms,code,detail) VALUES(?1,?2,?3)", params![store::now_ms(),code,detail])?; Ok(()) })
    }
}

impl Projects {
    pub(super) fn transition_store<'a>(&self, api: &Arc<Api>, named: &str, transition: &'a vault::ProjectTransition) -> Result<SealingStore<'a>, Error> {
        // The held transition validates the view itself. Ordinary viewing (`open_now`)
        // refuses while this same owner converts the storage, so it cannot be used here.
        let open = self.open.lock().expect("projects lock").get(named).and_then(Weak::upgrade)
            .filter(|project| transition.validate(project).is_ok());
        let project = match open { Some(project) => project, None => self.get(api, named).map_err(|error| error.0)? };
        transition.validate(&project)?;
        Ok(SealingStore { project, controller: Arc::downgrade(&api.calcifer), authority: Authority::Transition(transition) })
    }

    /// [`Projects::transition_store`] for reading alone, beside the project's other readers (`vault::ProjectInspection`).
    pub(super) fn inspection_store<'a>(&self, api: &Arc<Api>, named: &str, inspection: &'a vault::ProjectInspection) -> Result<SealingStore<'a>, Error> {
        let open = self.open.lock().expect("projects lock").get(named).and_then(Weak::upgrade)
            .filter(|project| inspection.validate(project).is_ok());
        let project = match open { Some(project) => project, None => self.get(api, named).map_err(|error| error.0)? };
        Self::inspection_of(api, project, inspection)
    }

    /// The same for a `project` that's open. It asks for no other project, whose folder may not answer: the vault clock's one thread reads by it.
    pub(super) fn inspection_of<'a>(api: &Arc<Api>, project: Arc<Project>, inspection: &'a vault::ProjectInspection) -> Result<SealingStore<'a>, Error> {
        inspection.validate(&project)?;
        Ok(SealingStore { project, controller: Arc::downgrade(&api.calcifer), authority: Authority::Inspection(inspection) })
    }

    pub(crate) async fn store(&self, api: &Arc<Api>, named: &str) -> Result<ProjectStore, Error> {
        match self.store_now(api, named).await {
            // As `Projects::found`: it's asked for where it is now.
            Err(error) if error.code == crate::private_io::MOVED_AWAY => self.store_now(api, named).await,
            store => store,
        }
    }

    async fn store_now(&self, api: &Arc<Api>, named: &str) -> Result<ProjectStore, Error> {
        let view = vault::admit_project(api, named).await?;
        let project = self.get(api, named).map_err(|error| error.0)?;
        project.require_view()?;
        let store = ProjectStore { project, controller: Arc::downgrade(&api.calcifer), _view: view, access:Access::Viewing };
        let why = |error: Error| if store.project.in_place() { error } else { super::not_opened(StoreError::ProjectMoved) };
        super::unseen::refresh(&store.project).map_err(why)?;
        // A lock revokes the view without the gate: one that lands while this reads says so (409), not that the journal is gone.
        let unreadable = |error| match error {
            StoreError::Locked(code) => Error::new(api::error::Kind::Conflict, code, "the project was locked, or its view changed, while it was read"),
            _ => why(Error::new(api::error::Kind::Unavailable, "project_journal", "the project journal is unavailable")),
        };
        // If its last lock couldn't write down that it ended the project's work (cl-1733), that comes first. Whatever keeps it from that keeps
        // nobody from the project's files: it opens to be read, and nothing goes on.
        let owes = api.calcifer.lock_owes(store.project_id()).map_err(unreadable)?.is_some();
        let fresh = api.calcifer.attach_project(&store).map_err(unreadable)?;
        match owes {
            true => {
                let mut unsaid = store.project.unsaid.lock().expect("unsaid lock");
                // Asked with its words held: whoever says it clears them after, so one that comes late doesn't put them up again.
                if api.calcifer.ends_by_lock(store.project_id()) { unsaid.get_or_insert_default(); }
                drop(unsaid);
                make_up(api, &store);
            }
            false if fresh => go_on(api, &store)?,
            false => {}
        }
        Ok(store)
    }

    /// Currently accessible owners only; no locked project is opened for this snapshot.
    pub(crate) fn accessible(&self) -> Vec<String> {
        let mut ids: Vec<_> = self.open.lock().expect("projects lock").values().filter_map(|project| {
            let project = project.upgrade()?;
            project.require_view().ok()?;
            Some(project.id.clone())
        }).collect();
        ids.sort();
        ids
    }

    /// Drops one batch of settled run measurements older than `before_ms` from already-open
    /// projects' `project.db` journals (`cl-1255`, `cl-1401`). Never opens, attaches, or resumes
    /// unopened projects and skips projects under a vault transition. Returns `true` if any
    /// project made progress.
    pub(crate) async fn drop_old_measurements_batch(&self, api: &Arc<Api>, before_ms: i64) -> bool {
        use crate::store::RunJournal as _;
        let open: Vec<Arc<Project>> = {
            let guard = self.open.lock().expect("projects lock");
            guard
                .values()
                .filter_map(|project| {
                    let project = project.upgrade()?;
                    project.require_view().ok()?;
                    Some(project)
                })
                .collect()
        };
        for project in open {
            let Ok(view) = vault::try_admit_work(&project) else {
                continue;
            };
            let store = ProjectStore {
                project,
                controller: Arc::downgrade(&api.calcifer),
                _view: view,
                access: Access::Work,
            };
            let dropped = tokio::task::spawn_blocking(move || store.drop_measurements(before_ms)).await;
            match dropped {
                Ok(Ok(true)) => return true,
                Ok(Ok(false)) => {}
                Ok(Err(e)) => {
                    tracing::warn!("dropping old project measurements: {e}");
                }
                Err(e) => {
                    tracing::warn!("dropping old project measurements: {e}");
                }
            }
        }
        false
    }

    /// On boot, scans unlocked projects (plain projects and already-adopted unlocked vaults) to claim
    /// pending rental order digest keys BEFORE `resume_asks` forgets unclaimed project orders (cl-1367).
    /// Locked encrypted vaults are never opened or touched here. Last used first, and only until each order has its project: this goes
    /// before the first answer, and one that nothing claims reads every project's `project.db` (cl-1549).
    pub(crate) async fn claim_boot_orders(&self, api: &Arc<Api>) {
        use crate::store::{AskKind, RunJournal as _};
        let mut pending_keys: std::collections::HashSet<String> = match api.calcifer.maintenance_store().pending_asks() {
            Ok(asks) => asks
                .into_iter()
                .filter(|ask| ask.kind == AskKind::Rent && crate::rentals::is_project_order(ask))
                .map(|ask| ask.key)
                .collect(),
            Err(_) => return,
        };
        if pending_keys.is_empty() {
            return;
        }
        let known = match api.calcifer.maintenance_store().known_projects() {
            Ok(refs) => refs,
            Err(_) => return,
        };
        for entry in known {
            if pending_keys.is_empty() {
                return;
            }
            let Some(entry) = tokio::task::block_in_place(|| super::owing(api, &entry)) else { continue };
            let Ok(store) = self.store(api, &entry.id).await else {
                continue;
            };
            if let Ok(unplaced) = store.unplaced() {
                for run in unplaced {
                    if run.wants == "any" {
                        continue;
                    }
                    let key = crate::machines::Machines::project_run_order_key(&run.id);
                    if pending_keys.remove(&key) {
                        api.machines.claim_run_order(&key, &run.id);
                    }
                }
            }
            if let Ok(walk) = store.project.folder.walk_now() {
                for ask in &walk.walk.asks {
                    let key = super::order_key(&store.project.id, &ask.id);
                    if pending_keys.remove(&key) {
                        let project = Arc::downgrade(&store.project);
                        let id = ask.id.clone();
                        let over: crate::rentals::Over = Arc::new(move || {
                            project.upgrade().is_some_and(|p| {
                                p.folder
                                    .walk_now()
                                    .is_ok_and(|w| !w.walk.asks.iter().any(|mine| mine.id == id))
                            })
                        });
                        api.machines
                            .renders
                            .lock()
                            .expect("renders lock")
                            .insert(key, over);
                    }
                }
            }
        }
    }
}

/// What `store`'s project owes goes on, as nothing of it did before.
fn go_on(api: &Arc<Api>, store: &ProjectStore) -> Result<(), Error> {
    tokio::spawn(crate::hub::jobs::resume_project(api.clone(), store.project_id().into()));
    if vault::encrypted(&store.project.root) && crate::elsewhere::any(store).unwrap_or(false) { api.machines.have_forgotten(store.owner()); }
    super::take_up(api, store)
}

/// How long until what a project couldn't take down is tried again: twice as long each time, up to the second.
const TRIED_AGAIN: (Duration, Duration) = (Duration::from_secs(1), Duration::from_secs(15));

/// Has `store`'s project say what its last lock ended, then what it owes goes on. If it can't, whatever the reason, a task of the project's own
/// tries until it can. One at a time: a disk that doesn't answer may hold it for long, so whoever finds another at it leaves it at that.
fn make_up(api: &Arc<Api>, store: &ProjectStore) {
    let Ok(mut trying) = store.project.making_up.try_lock() else { return };
    if *trying || store::blocking(|| made_up(api, store)) { return; }
    *trying = true;
    let (controller, owner) = (Arc::downgrade(api), OpenProject { project: Arc::downgrade(&store.project), controller: store.controller.clone(), attached: false, known: false });
    store.project.spawn(async move {
        let mut pause = TRIED_AGAIN.0;
        loop {
            tokio::time::sleep(pause).await;
            pause = (pause * 2).min(TRIED_AGAIN.1);
            let (Some(api), Some(owner)) = (controller.upgrade(), owner.owner()) else { return };
            // None while a lock has the project, which ends this.
            let made = store::blocking(|| owner.store().is_ok_and(|store| made_up(&api, &store)));
            if made {
                *owner.project.making_up.lock().expect("making up lock") = false;
                return;
            }
        }
    });
}

/// One try: whether it says so.
fn made_up(api: &Arc<Api>, store: &ProjectStore) -> bool {
    let id = store.project_id();
    let said = match api.calcifer.lock_owes(id) {
        Ok(None) => return true,
        Ok(Some(lock)) => super::end_locked(api, &store.project, &lock),
        Err(error) => Err(Error::new(api::error::Kind::Unavailable, "calcifer_store", error.to_string())),
    };
    if let Err(error) = said {
        let why = format!(" {} {}", error.message, error.remedy.as_deref().unwrap_or_default()).trim_end().to_owned();
        if store.project.unsaid.lock().expect("unsaid lock").replace(why.clone()) != Some(why) {
            tracing::warn!("a project can't take down yet that its last lock ended its work: {}", error.code);
            crate::events::project_settled(&store.project.folder.dir);
        }
        return false;
    }
    api.calcifer.lock_said(id);
    *store.project.unsaid.lock().expect("unsaid lock") = None;
    if let Err(error) = api.calcifer.attach_project(store).map_err(|error| error.to_string()).and_then(|_| go_on(api, store).map_err(|error| error.code.clone())) {
        tracing::warn!("a project: its work since its last lock doesn't go on yet: {error}");
    }
    crate::events::project_settled(&store.project.folder.dir);
    true
}

impl ProjectStore {
    fn validate(&self)->store::Result<()> {
        match self.access {
            Access::Viewing=>self.project.require_view().map_err(project_error),
            // Its own read holds the project: no transition has it while this store lives, so its view is checked, not asked for again.
            Access::Work=>vault::validate_work(&self.project).map_err(project_error),
        }
    }
    pub(crate) fn admit_new_work(&self)->store::Result<()> {
        self.project.require_view().map_err(project_error)?;
        // What its last lock ended comes first (`make_up`), or it would end with that.
        match self.controller.upgrade().is_some_and(|calcifer| calcifer.ends_by_lock(&self.project.id)) {
            true => Err(StoreError::Locked(UNSAID.into())),
            false => Ok(()),
        }
    }
    pub(crate) fn owner_id(&self)->Option<&str> {Some(&self.project.id)}
    pub(crate) fn project_id(&self) -> &str { &self.project.id }
    pub(super) fn project(&self) -> &Arc<Project> { &self.project }
    /// `Folder::machines_ended`.
    pub(crate) fn machines_ended(&self) -> Option<String> { self.project.folder.machines_ended() }
    pub(crate) fn machines_ended_said(&self) { self.project.folder.machines_ended_said() }
    pub(crate) fn owner(&self) -> RunOwner { RunOwner { project: self.project.clone(), controller: self.controller.clone() } }
    pub(crate) fn input_root(&self) -> store::Result<PathBuf> {
        self.validate()?;
        let path=self.project.folder.dir.join(crate::runs::files::STAGED);
        std::fs::create_dir_all(&path).map_err(|_| StoreError::Protected("project_input_storage".into()))?;
        platform::durable::set_mode(&path,0o700).map_err(|_| StoreError::Protected("project_input_storage".into()))?;
        Ok(path)
    }
    pub(crate) fn execution_scope(&self) -> (&str, &std::path::Path) { (&self.project.id, &self.project.root) }
    pub(crate) fn located(&self) -> super::Located { self.project.located() }


    pub(crate) fn admit_submission(&self, new: &store::NewRun) -> store::Result<()> {
        self.admit_new_work()?;
        if new.project.as_deref() != Some(self.project.id.as_str()) || new.out_dir != super::landing(&self.project.root) {
            return Err(StoreError::Protected("project_submission_scope".into()));
        }
        Ok(())
    }
    pub(crate) fn require_machine(&self, name: &str) -> store::Result<()> {
        let controller = self.controller.upgrade().ok_or_else(|| StoreError::Protected("controller_stopped".into()))?;
        controller.maintenance_store().machine(name)?.ok_or_else(|| StoreError::UnknownMachine(name.into())).map(drop)
    }
    pub(crate) fn keep_machine(&self, machine: &store::MachineRow) -> store::Result<()> {
        let controller = self.controller.upgrade().ok_or_else(|| StoreError::Protected("controller_stopped".into()))?;
        controller.maintenance_store().put_machine(machine)
    }
    /// Machines are global: a project's journal reads whether one is a rental from Calcifer's own list.
    pub(crate) fn rental(&self, _tx: &Transaction<'_>, name: &str) -> store::Result<bool> {
        let controller = self.controller.upgrade().ok_or_else(|| StoreError::Protected("controller_stopped".into()))?;
        Ok(controller.maintenance_store().machine(name)?.is_some_and(|machine| machine.kind == api::calcifer::MachineKind::Rental))
    }
    /// Whether the machine ever served, from Calcifer's own list, as `rental`.
    pub(crate) fn served(&self, _tx: &Transaction<'_>, name: &str) -> store::Result<bool> {
        let controller = self.controller.upgrade().ok_or_else(|| StoreError::Protected("controller_stopped".into()))?;
        Ok(controller.maintenance_store().machine(name)?.is_some_and(|machine| machine.served))
    }


    pub(crate) fn read<T>(&self, read: impl FnOnce(&Connection) -> store::Result<T>) -> store::Result<T> {
        self.validate()?;
        self.project.folder.journal_read(read)
    }

    pub(crate) fn write<T>(&self, write: impl FnOnce(&Transaction<'_>) -> store::Result<T>) -> store::Result<T> {
        self.validate()?;
        self.project.folder.journal_write(write)
    }

    /// Non-fsync WAL commit (`Folder::journal_write_ephemeral`).
    pub(crate) fn write_ephemeral<T>(&self, write: impl FnOnce(&Transaction<'_>) -> store::Result<T>) -> store::Result<T> {
        self.validate()?;
        self.project.folder.journal_write_ephemeral(write)
    }

    /// [`Self::write_ephemeral`] now or not at all (`Folder::journal_write_now`).
    pub(crate) fn write_now<T>(&self, write: impl FnOnce(&Transaction<'_>) -> store::Result<T>) -> store::Result<T> {
        self.validate()?;
        self.project.folder.journal_write_now(write)
    }

    /// `write` of what the project's held rows keep too (`Folder::journal_write_held`).
    pub(crate) fn write_held<T>(&self, write: impl FnOnce(&Transaction<'_>) -> store::Result<T>) -> store::Result<T> {
        self.validate()?;
        self.project.folder.journal_write_held(write)
    }

    /// Whether this thread is inside one of the project's own edits, which holds its writer until it commits.
    pub(crate) fn acting(&self) -> bool { self.project.folder.acting_here() }

    /// Whether nothing can be saved in it now, as another program has its file (`Folder::held_elsewhere`).
    pub(crate) fn held_elsewhere(&self) -> bool { self.project.folder.held_elsewhere() == Some(true) }

    /// Run `id`'s cancel written in the project's edit going on this thread (`Folder::join_act`): it commits with the edit or not at
    /// all, and `then` has its events once it committed; dropped unrun, with the edit, when it doesn't. False: no edit is going here.
    pub(crate) fn cancel_in_act(&self, id: &str, then: impl FnOnce(Vec<api::calcifer::Event>) + 'static) -> bool {
        let (id, events) = (id.to_owned(), std::rc::Rc::new(std::cell::RefCell::new(vec![])));
        let kept = events.clone();
        let write = move |tx: &Transaction<'_>| {
            *kept.borrow_mut() = store::cancel_in(tx, &id).map_err(|e| crate::api::Refusal::from(crate::Error::from(e)).0)?;
            Ok(())
        };
        self.project.folder.join_act(Box::new(write), move |_| then(events.take()))
    }

    pub(crate) fn answer(&self, key: &str) -> store::Result<Option<Answer>> {
        self.read(|conn| {
            Ok(conn.query_row("SELECT digest, status, content_type, body FROM request_keys WHERE key = ?1 AND status IS NOT NULL", [key], |row| {
                Ok(Answer { digest: row.get(0)?, status: row.get::<_, i64>(1)? as u16, content_type: row.get(2)?, body: row.get(3)? })
            }).optional()?)
        })
    }

    pub(crate) fn keep_answer(&self, key: &str, answer: &Answer) -> store::Result<()> {
        self.project.require_view().map_err(project_error)?;
        self.project.folder.keep_answer(key, &answer.digest, answer.status, &answer.content_type, &answer.body).map_err(project_error)
    }


    pub(crate) fn append_diagnostic(&self, code: &'static str, detail: &str) -> store::Result<()> {
        self.write(|tx| {
            tx.execute("INSERT INTO project_diagnostics (at_ms, code, detail) VALUES (?1, ?2, ?3)", params![store::now_ms(), code, detail])?;
            Ok(())
        })
    }
}

fn project_error(error: Error) -> StoreError {
    match error.code.as_str() {
        "project_locked" | "project_view_changed" | "project_busy" => StoreError::Locked(error.code.to_owned()),
        _ => StoreError::Protected(error.code.to_owned()),
    }
}

/// Where the plan sent each run, and its offer there (cl-967): beside `runs`, so a journal of any version takes it.
pub(crate) const PLACEMENTS: &str = "CREATE TABLE IF NOT EXISTS run_placements (run TEXT PRIMARY KEY, placed TEXT NOT NULL) STRICT, WITHOUT ROWID;";
/// Why a run's attempt before its current one stopped (cl-1173), its record's `retry`: kept beside `runs`, so a project.db or store an
/// older Calcifer wrote opens as it was, and one never retried has no row.
pub(crate) const RETRIES: &str = "CREATE TABLE IF NOT EXISTS run_retries (run TEXT PRIMARY KEY, why TEXT NOT NULL) STRICT, WITHOUT ROWID;";
/// The machine a run last came back from into the queue (cl-1799): beside `runs`, as `RETRIES`.
pub(crate) const CAME_FROM: &str = "CREATE TABLE IF NOT EXISTS run_came_from (run TEXT PRIMARY KEY, machine TEXT NOT NULL) STRICT, WITHOUT ROWID;";
/// What a run has said while it goes, thinking too, all but the last of it (`Live::unkept`), for the next Calcifer should this one die
/// (cl-1500): gone once it ends.
pub(crate) const WORDS: &str = "CREATE TABLE IF NOT EXISTS run_words (
    run TEXT NOT NULL, output TEXT NOT NULL, idx INTEGER NOT NULL, thinking INTEGER NOT NULL, at INTEGER NOT NULL, attempt INTEGER NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY (run, output, idx, thinking, at)
) STRICT, WITHOUT ROWID;";
/// Auto-routing provenance (`AutoRouteProvenance`) when a run was routed via `model: "auto"` or `cozy/auto`.
pub(crate) const ROUTES: &str = "CREATE TABLE IF NOT EXISTS run_routes (run TEXT PRIMARY KEY, routed TEXT NOT NULL) STRICT, WITHOUT ROWID;";

/// The runs from before the project was encrypted that joined computers still have (`elsewhere`).
pub(crate) const ELSEWHERE: &str = "CREATE TABLE IF NOT EXISTS runs_to_forget (machine TEXT NOT NULL, sent TEXT NOT NULL, run TEXT NOT NULL, PRIMARY KEY (machine, sent)) STRICT, WITHOUT ROWID;";

/// What's left of a response's conversation once it's summed up (cl-1543), by the response's id, and the run it goes with.
pub(crate) const RESPONSES: &str = "CREATE TABLE IF NOT EXISTS responses (id TEXT PRIMARY KEY, run TEXT NOT NULL, held TEXT NOT NULL) STRICT, WITHOUT ROWID;";

pub(super) const UNSEEN_SCHEMA:&str="CREATE TABLE IF NOT EXISTS project_unseen (
    project TEXT NOT NULL, box TEXT NOT NULL, number INTEGER NOT NULL,
    PRIMARY KEY(project,box,number)
) STRICT, WITHOUT ROWID;";

/// A box's drafts, one row each (`draft_takes`): `gone_ms`, since when its box is gone.
pub(super) const DRAFTS: &str = "CREATE TABLE IF NOT EXISTS project_drafts (
    box TEXT NOT NULL, id TEXT NOT NULL, number INTEGER NOT NULL, at_ms INTEGER NOT NULL, active INTEGER NOT NULL, record TEXT NOT NULL, gone_ms INTEGER,
    PRIMARY KEY (box, id)
) STRICT, WITHOUT ROWID;";

pub(super) const SCHEMA: &str = "    CREATE TABLE runs (
        id TEXT PRIMARY KEY,
        number INTEGER NOT NULL UNIQUE,
        idempotency_key TEXT NOT NULL UNIQUE,
        digest TEXT NOT NULL,
        hub TEXT NOT NULL,
        kind TEXT NOT NULL,
        target TEXT NOT NULL,
        machine TEXT,
        pinned INTEGER NOT NULL,
        spec BLOB NOT NULL,
        out_dir TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('queued', 'sent', 'accepted', 'settled')),
        cancel_requested INTEGER NOT NULL DEFAULT 0,
        cursor INTEGER NOT NULL DEFAULT 0,
        machine_number INTEGER,
        machine_state TEXT,
        status TEXT CHECK (status IN ('completed', 'failed', 'canceled')),
        reason_code TEXT,
        reason TEXT,
        outcome BLOB,
        seq INTEGER NOT NULL DEFAULT 1,
        state_seq INTEGER NOT NULL DEFAULT 1,
        created_at INTEGER NOT NULL,
        accepted_at INTEGER,
        settled_at INTEGER,
        warnings TEXT NOT NULL DEFAULT '[]',
        inputs TEXT NOT NULL DEFAULT '[]',
        wants TEXT,
        agreed TEXT,
        started_at INTEGER,
        stays TEXT NOT NULL DEFAULT '[]',
        batch TEXT NOT NULL DEFAULT '',
        job BLOB,
        owner TEXT NOT NULL DEFAULT '',
        attempt INTEGER NOT NULL DEFAULT 1
    ) STRICT;
    CREATE INDEX runs_owed ON runs (machine) WHERE state <> 'settled';
    CREATE TABLE outputs (
        run TEXT NOT NULL REFERENCES runs (id),
        name TEXT NOT NULL,
        idx INTEGER NOT NULL,
        rev INTEGER NOT NULL,
        length INTEGER NOT NULL,
        digest TEXT NOT NULL,
        media_type TEXT NOT NULL,
        label TEXT NOT NULL DEFAULT '',
        duration_us INTEGER NOT NULL DEFAULT 0,
        width INTEGER NOT NULL DEFAULT 0,
        height INTEGER NOT NULL DEFAULT 0,
        measured_ms INTEGER NOT NULL DEFAULT 0,
        done INTEGER NOT NULL DEFAULT 0,
        path TEXT,
        exported_rev INTEGER,
        created_seq INTEGER NOT NULL,
        seq INTEGER NOT NULL,
        failed_rev INTEGER,
        export_error TEXT,
        checkpoint TEXT,
        PRIMARY KEY (run, name, idx)
    ) STRICT, WITHOUT ROWID;
    CREATE INDEX outputs_unexported ON outputs (run) WHERE exported_rev IS NOT rev;
    CREATE TABLE run_logs (
        run TEXT NOT NULL REFERENCES runs (id),
        seq INTEGER NOT NULL,
        at_ms INTEGER NOT NULL,
        level TEXT NOT NULL,
        text TEXT NOT NULL,
        PRIMARY KEY (run, seq)
    ) STRICT, WITHOUT ROWID;
    CREATE TABLE asks (
        key TEXT PRIMARY KEY,
        hub TEXT NOT NULL,
        digest TEXT NOT NULL,
        body BLOB NOT NULL,
        machine TEXT,
        state TEXT NOT NULL CHECK (state IN ('pending', 'done', 'failed')),
        reason TEXT,
        created_at INTEGER NOT NULL,
        kind TEXT NOT NULL DEFAULT 'rent' CHECK (kind IN ('rent', 'end')),
        run TEXT REFERENCES runs (id)
    ) STRICT;
    CREATE TABLE project_view (singleton INTEGER PRIMARY KEY CHECK (singleton = 1), document TEXT NOT NULL) STRICT;
    CREATE TABLE project_diagnostics (id INTEGER PRIMARY KEY, at_ms INTEGER NOT NULL, code TEXT NOT NULL, detail TEXT NOT NULL) STRICT;
    CREATE TABLE journal_migrations (source TEXT PRIMARY KEY, digest TEXT NOT NULL, record TEXT NOT NULL) STRICT;
    CREATE TABLE after_steps (key_sha256 TEXT PRIMARY KEY, step TEXT NOT NULL) STRICT;
    CREATE TABLE project_headers (hub TEXT NOT NULL, sha256 TEXT NOT NULL, families TEXT NOT NULL, lora INTEGER NOT NULL, family TEXT, PRIMARY KEY (hub, sha256)) STRICT, WITHOUT ROWID;
    CREATE TABLE project_vault_operations (id TEXT PRIMARY KEY, binding TEXT NOT NULL, state TEXT NOT NULL) STRICT;
    CREATE TABLE IF NOT EXISTS measurements_dropped (through INTEGER NOT NULL) STRICT;
";
