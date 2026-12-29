//! What a call's weights are prefetched under (one-request-kind §2.7). Engine chooses each
//! slot's checkpoint, lands its structure and wants its chunks ahead of the call; the Runtime
//! reads them through TensorFS, at the run's Hub under its signer's newest capability when its request
//! carried one.
//! Its checkpoints stay open, so the store keeps their bytes, until
//! the call ends (or its run is canceled): then what it wanted drops. While what it wants is not
//! all here, its run's progress says so (`meter`).
use crate::{
    execution::Engine,
    held_models::Pulled,
    hub,
    journal::{Account, Waits, Weights},
    origin::{self, priority, Machine, Remote},
    stop::Stop,
    storage::{self, Store},
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io,
    sync::{
        atomic::Ordering,
        Arc, Mutex,
    },
};

use tensorfs::{
    err::{Code, Refusal},
    format::ObjectRef,
    store::{retention::Hold, Checkpoint},
};

/// Where `header`, a checkpoint this machine pulled from a Hub (`held_models::Pulled`), comes
/// from: `source`'s Hub, under one grant of its commit's `components` (none: all). None for one never pulled (local).
pub(crate) fn remote(machine: &Machine, source: &hub::Source, header: &ObjectRef, components: &[String]) -> io::Result<Option<Remote>> {
    let Some(pulled) = hub_pull(machine.store(), header)? else {
        return Ok(None);
    };
    let grant_components = storage::grant_components(machine.store(), header, components);
    let want = tensorfs::fetch::Wanted::Commit { tree: pulled.tree, components: grant_components, structure: false };
    origin::remote(machine, source, Some(want)).map(Some).map_err(io::Error::other)
}

/// The Hub checkpoint `header` is, as this machine pulled it; a view's (its LoRAs composed on a base, `adapter::compose`) is
/// its base's, whose chunks it reads. None for one never pulled (local).
pub(crate) fn hub_pull(store: &Store, header: &ObjectRef) -> io::Result<Option<Pulled>> {
    match storage::view(&header.sha256) {
        Some(view) => Pulled::of(store, &storage::held(store, &view.recipe.base)?),
        None => Pulled::of(store, header),
    }
}

/// The checkpoint `id` (`sha256:<hex>`), its structure here.
pub(crate) fn checkpoint(store: &Store, id: &str) -> io::Result<Checkpoint> {
    storage::checkpoint(store, id)
}

/// What a call reads of each model it waits on (`Needs::needed`), as a quote of its function counts its download
/// anywhere (cl-967): its header, repository, those components and their bytes. One named whole, or not pulled from a Hub, is left
/// out.
pub(crate) fn reads(store: &Store, selected: &[(String, Vec<String>)]) -> Vec<crate::journal::FunctionRead> {
    (selected.iter().filter(|(_, components)| !components.is_empty()))
        .filter_map(|(header, components)| {
            let (object, parsed) = storage::structure(store, header).ok()?;
            let model = Pulled::of(store, &object).ok().flatten()?.model;
            let bytes = chunks_in(store, header, &object, components, &parsed).iter().map(|o| o.length).sum();
            Some(crate::journal::FunctionRead { checkpoint: header.clone(), model, components: components.clone(), bytes })
        })
        .collect()
}

/// The chunks `components` of checkpoint `header` read (all, when none), by header, active
/// `tables/index.json` digest (when present and locally held), and components: read once from its
/// structure, then known for good, as a header and its `cozy.tables/1` index name their objects
/// for good. So they are known once the header went with its model too, while other models still
/// hold some of them (two fine-tunes share a base's VAE; 44185604891: pre-a's VAE stayed under
/// pre-b).
static CHUNKS: Mutex<BTreeMap<(String, Option<String>, Vec<String>), Arc<[ObjectRef]>>> = Mutex::new(BTreeMap::new());

/// The chunks `components` of `header` read, from its structure here (`object` and `parsed`,
/// `storage::structure`), applying any locally-held `tables/index.json` side-file table
/// exclusions, and known from now on (`CHUNKS`).
fn chunks_in(
    store: &Store,
    header: &str,
    object: &ObjectRef,
    components: &[String],
    parsed: &tensorfs::format::Header,
) -> Arc<[ObjectRef]> {
    let repo_files = storage::repo_files_of_id(store, header, object);
    let table_index_sha = repo_files
        .as_ref()
        .and_then(|files| storage::table_index_of(store, files))
        .map(|(obj, _)| obj.sha256);
    let key = (header.to_owned(), table_index_sha, components.to_vec());
    if let Some(known) = CHUNKS.lock().unwrap().get(&key) {
        return known.clone();
    }
    let chunks: Arc<[ObjectRef]> = storage::chunks_with_tables(
        store,
        &object.sha256,
        parsed,
        repo_files.as_ref(),
        components,
    )
    .objects
    .into();
    CHUNKS.lock().unwrap().entry(key).or_insert(chunks).clone()
}

/// The chunks `components` of checkpoint `header` read (all, when none): as its structure here says, else as it said when it was
/// last here, else as `drive`'s copy of its header says (cl-1282: known again past a restart). None: none of these knows it yet.
/// Read off disk alone: a reader opens no checkpoint (cl-1202).
fn chunks_of(store: &Store, header: &str, components: &[String], drive: Option<&Arc<Machine>>) -> Option<Arc<[ObjectRef]>> {
    if let Ok((object, parsed)) = storage::structure(store, header) {
        return Some(chunks_in(store, header, &object, components, &parsed));
    }
    {
        let cache = CHUNKS.lock().unwrap();
        if let Some(known) = cache
            .iter()
            .find_map(|((h, table_sha, c), v)| {
                (h == header && table_sha.is_some() && c.as_slice() == components).then_some(v)
            })
            .or_else(|| cache.get(&(header.to_owned(), None, components.to_vec())))
        {
            return Some(known.clone());
        }
    }
    let held = drive?.header(header)?;
    Some(chunks_in(store, header, &held.0, components, &held.1))
}

/// Of what `read` names, the bytes not here now: of its chunks, those the store doesn't hold, though its header went with its model
/// (`chunks_of`). All of them, for a header never read here.
pub(crate) fn missing(store: &Store, read: &crate::journal::FunctionRead) -> u64 {
    if whole(store, &read.checkpoint, &read.components) {
        return 0;
    }
    match chunks_of(store, &read.checkpoint, &read.components, None) {
        Some(chunks) => chunks.iter().filter(|o| !store.placed(o)).map(|o| o.length).sum(),
        None => read.bytes,
    }
}

/// `read` as Status says it (cl-967): of what it names, the bytes not here now (`missing`), of them those the machine's NFS drive
/// holds (cl-1282), and each component's (cl-1104: a quote of one slot counts only those it reads), none for a header never read here.
pub(crate) fn said(store: &Store, read: &crate::journal::FunctionRead, drive: Option<&Arc<Machine>>) -> crate::api::v1::Read {
    // What's linked from a shared folder is as that folder was last seen (`Machine::lent`).
    let shared = drive.filter(|drive| drive.shared().is_some());
    let whole = shared.is_none() && whole(store, &read.checkpoint, &read.components);
    let absent = |chunks: &[ObjectRef]| -> Vec<ObjectRef> {
        match shared {
            Some(drive) => drive.lent(chunks.iter().filter(|o| !store.owns(o)).cloned().collect()).coming,
            None => chunks.iter().filter(|o| !whole && !store.holds(o)).cloned().collect(),
        }
    };
    let near = |absent: &[ObjectRef]| drive.filter(|_| !absent.is_empty()).map_or(0, |drive| drive.near(absent));
    let bytes = |objects: &[ObjectRef]| objects.iter().map(|o| o.length).sum::<u64>();
    let (missing, on_drive) = match chunks_of(store, &read.checkpoint, &read.components, drive) {
        Some(chunks) => {
            let absent = absent(&chunks);
            (bytes(&absent), near(&absent))
        }
        None => (if whole { 0 } else { read.bytes }, 0),
    };
    let components = (read.components.iter())
        .map(|name| {
            let chunks = chunks_of(store, &read.checkpoint, std::slice::from_ref(name), drive)?;
            let absent = absent(&chunks);
            Some(crate::api::v1::ReadComponent { name: name.clone(), bytes: bytes(&chunks), missing: bytes(&absent), drive: near(&absent) })
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default();
    crate::api::v1::Read { model: read.model.clone(), checkpoint: read.checkpoint.clone(), bytes: read.bytes, missing, drive: on_drive, components }
}

/// Whether every chunk of `components` of `header` is here (`downloaded`). Once true it is
/// remembered (Status asks every second) until the store next evicts, in any process. Judged from the store's files: Status and
/// the dispatcher ask it, and a reader opens no checkpoint (cl-1202), nor looks where a link leads (`Store::placed`).
pub(crate) fn whole(store: &Store, header: &str, components: &[String]) -> bool {
    static WHOLE: Mutex<BTreeMap<String, Option<std::time::SystemTime>>> = Mutex::new(BTreeMap::new());
    let table_sha = storage::structure(store, header)
        .ok()
        .and_then(|(obj, _)| storage::repo_files_of_id(store, header, &obj))
        .and_then(|files| storage::table_index_of(store, &files))
        .map(|(obj, _)| obj.sha256)
        .unwrap_or_default();
    let key = format!("{}\0{header}\0{table_sha}\0{components:?}", store.root().display());
    let evicted = store.evicted_at();
    if WHOLE.lock().unwrap().get(&key).is_some_and(|known| *known == evicted) {
        return true;
    }
    let whole = storage::present(store, header) && chunks_of(store, header, components, None).is_some_and(|chunks| chunks.iter().all(|o| store.placed(o)));
    match whole {
        true => WHOLE.lock().unwrap().insert(key, evicted),
        false => WHOLE.lock().unwrap().remove(&key),
    };
    whole
}

/// What a queued run waits on while the models it needs download, with what it has and needs (`Fetch::needs`); Engine's log says
/// which components, as they change (`waiting_on`), and the machine's activity their bytes (cl-1205).
pub(crate) const WAITING_FOR_MODELS: &str = "waiting for the models to download";

/// The components a run waits on, each with whether its chunks are all on disk: what Engine's log line of the wait is keyed on
/// (`meter`).
type Awaited = Vec<(String, bool)>;

/// Bytes for people (`reclaim::size`).
fn gib(bytes: u64) -> String {
    crate::reclaim::size(bytes)
}

/// A Unix ms instant as its UTC clock time, `HH:MM:SSZ`.
fn clock(unix_ms: u64) -> String {
    let seconds = unix_ms / 1000 % 86_400;
    format!("{:02}:{:02}:{:02}Z", seconds / 3600, seconds / 60 % 60, seconds % 60)
}

pub(crate) fn failed(refusal: Refusal) -> io::Error {
    let failure = match refusal.code {
        Code::CAPACITY_EXHAUSTED => format!("machine_disk_full: This machine's disk is full ({}).", refusal.detail),
        Code::DISK_FAILED => format!("machine_disk_failed: This machine's disk failed ({}).", refusal.detail),
        Code::CREDENTIAL_REQUIRED => format!("hub_credential_refused: The Hub refused access to a private model ({}).", refusal.detail),
        _ => format!("model_fetch_failed: Couldn't download the model ({refusal})."),
    };
    io::Error::other(failure)
}

/// A failure as `failed` or `Fetch::missed` words it: its code (a full disk, one that failed, no connection, else a failed fetch) and
/// what it says.
pub(crate) fn code_of(failure: &str) -> (&'static str, &str) {
    let words = |code: &str| failure.strip_prefix(code).and_then(|rest| rest.strip_prefix(": "));
    match ["machine_disk_full", "machine_disk_failed", crate::published::NEEDS_CONNECTION].into_iter().find_map(|code| Some((code, words(code)?))) {
        Some(said) => said,
        None => ("model_fetch_failed", ["model_fetch_failed", "hub_credential_refused"].into_iter().find_map(words).unwrap_or(failure)),
    }
}

/// Only upfront required inputs gate GPU admission; on-demand ones come when a stage reads them.
/// A run waiting says on what (`Fetch::waiting_on`).
#[derive(Clone, Debug)]
pub(crate) enum Ready {
    Yes,
    Waiting(String),
    /// Why, and if it's that models have no room on the disk, the bytes that are still to come.
    Failed(String, u64),
}

#[derive(Default)]
struct Required {
    pending: usize,
    failure: Option<String>,
    /// What was still to come as the disk had no room for it (`Fetch::missed`).
    short: u64,
    /// Each required component's want, in `ahead`'s order.
    wants: Vec<RequiredWant>,
    /// What the machine had of its needs and what it fetches, as `ahead` reckoned it.
    account: Account,
    /// Active SRDF size band (`0..=priority::SIZE_BAND_MAX`) applied to this run's wants;
    /// monotonically decreases toward 0 as remaining bytes shrink or wall-clock wait ages.
    band: u64,
}

/// One required component's want: what it is, where its chunks come from, the chunks that were
/// absent when it was wanted, its component rank within the run, and whether the downloader has
/// answered it.
struct RequiredWant {
    label: String,
    remote: Remote,
    objects: Vec<ObjectRef>,
    rank: u32,
    settled: bool,
}

/// What a call loads: the one input of its downloads, its progress and its record (cl-1102; Paul, 11-16: "my machine has (X) but
/// needs (Y). And then we download just Y, and nothing more. We can download extras (Z) in the background … they shouldn't be waited
/// on"). `needed` is what it is sure to read: what of it isn't here is Y, all its call waits on. `extras` are what it may read, each
/// by name (Z): fetched behind every run's needs, never waited on. Its source is the rules in its function's published interface,
/// evaluated against the request (cl-1103; Paul, 11-16: "plan, without having to install packages and run arbitrary code"): which
/// slots, components and called functions this request uses. Needed from extra is decided in one place, the `needs` crate's walk
/// (`needs::wants`), which Calcifer walks too: a list item comes with Calcifer's (`Ahead::wants`), any other call is walked here
/// from its request; `Plan::needs` and `Runs::needs` only resolve its slots to checkpoints.
#[derive(Clone, Default)]
pub(crate) struct Needs {
    pub needed: Selected,
    pub extras: Vec<(String, Selected)>,
}

impl Needs {
    /// What the one walk of a call's wants resolved to (`needs::resolved`, cl-1103).
    pub(crate) fn of(resolved: needs::Resolved) -> Self {
        Self { needed: resolved.needed, extras: resolved.extras }
    }
}

/// Checkpoints by header, each with the components read (all, when none).
pub(crate) type Selected = Vec<(String, Vec<String>)>;

/// `Needs` in the machine's download line (`Fetch::lined`), the one reckoning of what a call has and fetches: each needed and each
/// extra component's order and chunks, the extras' checkpoints, what the machine has of the needed and fetches (`account`), each
/// extra held back, in words, and a needed checkpoint that isn't all here and comes from no Hub (`unsourced`).
#[derive(Default)]
pub(crate) struct Lined {
    wants: Vec<(u64, Lining)>,
    guessed: Vec<(u64, Lining)>,
    guesses: Vec<Checkpoint>,
    pub account: Account,
    pub held_back: Vec<String>,
    unsourced: Option<String>,
    /// Of what's absent, by digest, what the shared folder has: linked, it takes no room (`Machine::to_come`).
    lent: HashSet<String>,
}

/// Every fetch with extras on the way now (`Fetch::guess`), for a need that has to make room to drop them all.
static GUESSING: Mutex<Vec<std::sync::Weak<Fetch>>> = Mutex::new(Vec::new());

/// Every guess on this machine ends: its downloads stop and its checkpoints may go. A run's need
/// that has to make room comes before any guess (cl-905).
pub(crate) fn drop_guesses() {
    let guessing = std::mem::take(&mut *GUESSING.lock().unwrap());
    for fetch in guessing.iter().filter_map(std::sync::Weak::upgrade) {
        fetch.drop_guessed();
    }
}

/// An extra's downloads, which end without failing what waits on them, and its checkpoints. No run waits on one, so the machine
/// lists none as a run's download (cl-1102): a run's progress counts its needs alone.
#[derive(Default)]
struct Guessed {
    stops: Vec<tokio::task::AbortHandle>,
    tasks: Vec<tokio::task::JoinHandle<tensorfs::err::Result<tensorfs::fetch::Landed>>>,
    held: Vec<Checkpoint>,
}

/// One component in line: its bytes, origin, repository, its release and component (none: the whole checkpoint), name for people,
/// chunks, and those absent.
struct Lining {
    bytes: u64,
    rank: u32,
    remote: Remote,
    model: String,
    release: String,
    component: Vec<String>,
    label: String,
    objects: Vec<ObjectRef>,
    absent: Vec<ObjectRef>,
}

impl Lining {
    /// It arriving, for the machine's list.
    fn arriving(self) -> Arriving {
        let fetch = self.absent.iter().map(|o| o.length).sum::<u64>();
        Arriving {
            model: self.model, release: self.release, components: self.component, remote: self.remote, fetch, here: self.bytes - fetch,
            wanted: self.absent.clone(), absent: self.absent,
        }
    }

    /// The machine's download of its repository waits on it (cl-1205): its objects absent when wanted, its release and component.
    fn join(&self, machine: &Arc<Machine>, wait: &crate::activity::Waiting) {
        wait.objects(machine, &self.remote, &self.absent);
        wait.fetches(&self.release, &self.component);
    }
}

impl Lined {
    /// The machine's download of each repository its needs bring (cl-1205), waited on by run `caller`: one wait each, its objects
    /// those absent now, as `download` wants them. A repository all here has none.
    pub(crate) fn waits(&self, machine: &Arc<Machine>, caller: &str) -> BTreeMap<String, crate::activity::Waiting> {
        let mut waits = BTreeMap::new();
        for (_, part) in self.wants.iter().filter(|(_, part)| !part.absent.is_empty()) {
            let wait = waits.entry(part.model.clone()).or_insert_with(|| crate::activity::wait(crate::activity::Kind::Download, &part.model, caller));
            part.join(machine, wait);
        }
        waits
    }
}

/// What run `id` waits on, as `waits` (by repository) say it (`Engine::observe_waits`), with `left` bytes of its own still to come;
/// none once it waits on nothing.
pub(crate) fn waits_of(waits: &BTreeMap<String, crate::activity::Waiting>, left: u64) -> Option<crate::journal::Waits> {
    (!waits.is_empty()).then(|| crate::journal::Waits {
        on: waits.values().map(|wait| wait.shown().to_owned()).collect(),
        models: waits.keys().cloned().collect(),
        left,
        installs: vec![],
        paused: Default::default(),
    })
}

/// One call's fetches: its checkpoints, where each comes from, and what it wants held.
pub(crate) struct Fetch {
    machine: Arc<Machine>,
    /// Where its checkpoints come from.
    hub: Option<hub::Source>,
    /// Its schedules' order: the root run's acceptance, a started run's (`priority::STARTED`) ahead
    /// of them, or after every run (no run).
    order: u64,
    stop: Stop,
    kept: Mutex<Vec<tokio::task::JoinHandle<tensorfs::err::Result<tensorfs::fetch::Landed>>>>,
    /// Its checkpoints, open until it ends: the store keeps their bytes.
    held: Mutex<Vec<Checkpoint>>,
    /// Store holds pinning active/in-flight run checkpoints and components until `Fetch::end`.
    holds: Mutex<Vec<Arc<Hold>>>,
    /// What fetched for this call before it started: ended with it.
    replaced: Mutex<Option<Arc<Fetch>>>,
    /// Each wanted checkpoint not all here when it was wanted.
    arriving: Mutex<Vec<Arriving>>,
    /// What it wants that its run doesn't wait on (`hint`), not all here when it was wanted.
    hinted: Mutex<Vec<Arriving>>,
    /// Object hashes whose hinted background fetch failed/settled without landing (`hint`), so
    /// `watch()` drops their `activity::Waiting` guards instead of spinning forever.
    hint_failed: Mutex<HashSet<String>>,
    guessed: Mutex<Guessed>,
    /// A thread lists what it hinted while any is absent.
    watching: std::sync::atomic::AtomicBool,
    required: Mutex<Required>,
}

/// A checkpoint not all here when it was wanted: its repository, release and components and where it comes from, the bytes it had
/// to fetch and those it held already, its objects absent when wanted, and those still absent.
struct Arriving {
    model: String,
    release: String,
    components: Vec<String>,
    remote: Remote,
    fetch: u64,
    here: u64,
    wanted: Vec<ObjectRef>,
    absent: Vec<ObjectRef>,
}

impl Arriving {
    /// The machine's download of its repository waits on it (cl-1205): its objects absent when it was wanted.
    fn join(&self, machine: &Arc<Machine>, wait: &crate::activity::Waiting) {
        wait.objects(machine, &self.remote, &self.wanted);
        wait.fetches(&self.release, &self.components);
    }
}

/// A repository's checkpoints arriving: the bytes fetched of those to fetch, those that were here, and whether any is still absent.
#[derive(Clone, Debug, Default)]
pub(crate) struct ModelTransfer {
    pub model: String,
    pub done: u64,
    pub total: u64,
    pub here: u64,
    absent: bool,
}

impl Fetch {
    /// Checkpoints fetched from `hub` for a run ordered `order`.
    pub(crate) fn new(machine: Arc<Machine>, hub: Option<hub::Source>, order: u64) -> Arc<Self> {
        Arc::new(Self {
            machine,
            hub,
            order,
            stop: Stop::default(),
            kept: Mutex::default(),
            held: Mutex::default(),
            holds: Mutex::default(),
            replaced: Mutex::default(),
            arriving: Mutex::default(),
            hinted: Mutex::default(),
            hint_failed: Mutex::default(),
            guessed: Mutex::default(),
            watching: Default::default(),
            required: Mutex::default(),
        })
    }

    fn store(&self) -> &Arc<Store> {
        self.machine.store()
    }

    /// Whether this fetch belongs to an already-started GPU family (`priority::STARTED`), which
    /// must never be downgraded into a queued-root SRDF band.
    pub(crate) fn is_started(&self) -> bool {
        self.order == priority::STARTED
    }

    /// Where the absent objects of `header` come from.
    fn source(&self, header: &ObjectRef, components: &[String]) -> io::Result<Option<Remote>> {
        let Some(hub) = &self.hub else {
            return Ok(None);
        };
        remote(&self.machine, hub, header, components)
    }

    /// `checkpoints` held until it ends, as its own: a run's models from their resolution on, before it wants any (tfs-302).
    pub(crate) fn hold(&self, checkpoints: Vec<Checkpoint>) {
        let new_holds: Vec<Arc<Hold>> = checkpoints
            .iter()
            .filter_map(|ck| storage::hold_checkpoint(self.store(), &ck.id().sha256).ok())
            .collect();
        self.held.lock().unwrap().extend(checkpoints);
        self.holds.lock().unwrap().extend(new_holds);
    }

    /// Attach existing store [`Hold`]s (e.g. from `Prepared` or `ModelNeed`) so they stay
    /// pinned continuously until this fetch ends.
    pub(crate) fn hold_pins(&self, holds: Vec<Arc<Hold>>) {
        if !holds.is_empty() {
            self.holds.lock().unwrap().extend(holds);
        }
    }

    /// `previous` (a run's preparation's fetches) ends with the call.
    pub(crate) fn replaces(&self, previous: Option<Arc<Fetch>>) {
        *self.replaced.lock().unwrap() = previous;
    }

    /// What `previous` listed as its run's download (`hint`: the same needs, wanted before its code installed) is this call's to
    /// say from here on (`meter`), from where it stood: one download, counted once (cl-1102). Both said it, each with its own
    /// total, and the machine's list showed one then the other.
    pub(crate) fn carries(&self, previous: &Fetch) {
        let listed = std::mem::take(&mut *previous.hinted.lock().unwrap());
        if !listed.is_empty() {
            *self.arriving.lock().unwrap() = listed;
        }
    }

    /// What it listed as its run's download is said no more: a call of its run says what it waits on from here (`meter`).
    pub(crate) fn unlist(&self) {
        self.hinted.lock().unwrap().clear();
    }

    /// The bytes of `lined`'s needed objects absent here that the disk has set aside already, each once: for downloads under way, as the
    /// store took each one's whole length as it began (`Store::partial`), and for ones that were cut (`Store::set_aside`).
    pub(crate) fn set_aside(&self, lined: &Lined) -> (u64, u64) {
        let (mut seen, mut under_way, mut cut) = (HashSet::new(), 0, 0);
        for (_, part) in &lined.wants {
            for (object, state) in part.absent.iter().zip(self.machine.fetching(&part.remote, &part.absent)) {
                if !seen.insert(&object.sha256) || lined.lent.contains(&object.sha256) {
                    continue;
                }
                match state.is_some_and(|state| !matches!(state.phase, tensorfs::fetch::Phase::Queued | tensorfs::fetch::Phase::Starting)) {
                    true => under_way += object.length,
                    false => {
                        let (open, was_cut) = self.machine.store().set_aside(object);
                        (under_way, cut) = (under_way + open, cut + was_cut);
                    }
                }
            }
        }
        (under_way, cut)
    }

    /// Want what a call `needs` (cl-1102), before its executor reads it. What of `needed` isn't here (Y) comes next, in Runtime's
    /// Start-pass order, the smallest component first, held until the call ends: its run waits on that and nothing else. `room` is
    /// asked for Y's bytes before any is wanted: it frees them on the disk or refuses, and a refusal fails the call before it
    /// downloads or starts. Its `extras` (Z) come behind every run's needs, at `extras`' orders, while they fit in its free disk
    /// bytes beside Y; with none given they are on their way already. For a `cold` call (no executor holds its construction) the
    /// chunks already on disk are read into the page cache in the same order meanwhile, for any other only its tables (`read_ahead`).
    /// Answers what the machine had and fetches (`Account`), and each extra held back, in words.
    pub(crate) fn ahead(
        self: &Arc<Self>, needs: &Needs, cold: bool, engine: &Arc<Engine>, room: &dyn Fn(u64, u64) -> Result<(), String>,
        extras: Option<(&dyn Fn(u32) -> u64, u64)>,
    ) -> io::Result<(Account, Vec<String>)> {
        self.read_ahead(&needs.needed, cold);
        let refuse = |why: String| {
            self.required.lock().unwrap().failure = Some(why.clone());
            engine.notify_activity();
            io::Error::other(why)
        };
        let order = self.order;
        let sure = |absent, rank| priority::next_sized(order, absent, rank);
        let lined = match extras {
            Some((guess, free)) => self.lined_sized(needs, &sure, guess, free),
            None => self.lined_sized(&Needs { needed: needs.needed.clone(), extras: vec![] }, &sure, &|_| priority::BEHIND, 0),
        };
        let mut lined = lined.map_err(|error| refuse(error.to_string()))?;
        if let Some(unsourced) = lined.unsourced.take() {
            return Err(refuse(unsourced));
        }
        // Its checkpoints are held from `lined` on: making room never evicts its own. What of it a download under way has taken its
        // room for (its early fetch's, cl-966) isn't asked for again (cl-1256: counted twice, a call that fit failed mid-download).
        let account = lined.account;
        let (under_way, cut) = self.set_aside(&lined);
        room(account.needs.saturating_sub(under_way), cut).map_err(|why| refuse(why))?;
        let wanted: Vec<(u64, Lining)> = std::mem::take(&mut lined.wants).into_iter().filter(|(_, part)| !part.absent.is_empty()).collect();
        {
            let mut state = self.required.lock().unwrap();
            state.pending = wanted.len();
            state.account = account;
            state.band = priority::size_band(account.needs);
            state.wants = wanted.iter().map(|(_, part)| RequiredWant {
                label: part.label.clone(), remote: part.remote.clone(), objects: part.absent.clone(), rank: part.rank, settled: false,
            }).collect();
        }
        let mut kept = self.kept.lock().unwrap();
        for (rank, (order, part)) in wanted.into_iter().enumerate() {
            let weak = Arc::downgrade(self);
            let wake = Arc::downgrade(engine);
            let started = self.machine.want_observed(&part.remote, part.absent.clone(), order, move |result| {
                if let Some(fetch) = weak.upgrade() {
                    let mut state = fetch.required.lock().unwrap();
                    state.pending = state.pending.saturating_sub(1);
                    if let Some(want) = state.wants.get_mut(rank) {
                        want.settled = true;
                    }
                    if let Err(error) = result {
                        fetch.missed(&mut state, rank, error);
                    }
                }
                if let Some(engine) = wake.upgrade() { engine.notify_activity(); }
            });
            match started {
                Ok(task) => kept.push(task),
                Err(error) => return Err(refuse(failed(error).to_string())),
            }
            // What its run waits on (`meter`), under the repository it came from.
            self.arriving.lock().unwrap().push(part.arriving());
        }
        drop(kept);
        if extras.is_some() {
            self.guess(std::mem::take(&mut lined.guessed), std::mem::take(&mut lined.guesses))?;
        }
        Ok((account, lined.held_back))
    }

    /// The page cache takes `selected`'s chunks on disk (`stage`) while the call's executor forks, imports and opens its GPU: its
    /// Start pass and first phase then read memory, not the disk (a cold Qwen-Image text encoder is 8.4 GB). Only into memory nothing
    /// holds (`Budget::cache`): its own load reads right behind it, and a read-ahead that displaced cache would have the kernel reclaim
    /// under those reads. It ends with the call. The tables a load leaves in the file come last, and a call that isn't `cold` goes on
    /// with them: a short first answer ends long before they are read.
    fn read_ahead(self: &Arc<Self>, selected: &[(String, Vec<String>)], cold: bool) {
        let mut chunks = crate::stage::ordered(self.store(), selected);
        chunks.retain(|chunk| cold || chunk.table);
        if chunks.is_empty() {
            return;
        }
        let call = Arc::downgrade(self);
        let live = move || call.upgrade().is_some_and(|call| !call.stop.is_cancelled());
        crate::stage::start(self.store(), chunks, |_| varena::ledger::host::budget().cache(), live, false, |_| {});
    }

    /// A part of its needs didn't come. A full disk says what fills it, and the disk that would hold the call. Where it's models that have no
    /// room (`Store::partial_of_model`), as another run took what this one was judged by, it says what is still to come and the room there is,
    /// as before any of it was wanted. On a person's own computer without a network it says which it lacks.
    fn missed(&self, state: &mut Required, rank: usize, error: &Refusal) {
        if state.failure.is_some() {
            return;
        }
        let full = error.code == Code::CAPACITY_EXHAUSTED;
        if let Some(want) = state.wants.get(rank).filter(|_| self.machine.own() && matches!(error.code, Code::HUB_UNREACHABLE | Code::TRANSFER_FAILED)) {
            tracing::warn!("a model's download ends: its origin can't be reached");
            state.failure = Some(format!("{}: {} isn't whole on this computer, and Cozy can't reach the Hub to download the rest. Connect to the internet, then run it again.",
                crate::published::NEEDS_CONNECTION, want.label));
            return;
        }
        state.failure = Some(match full && self.store().models_leave() > 0 {
            true => {
                let mut seen = HashSet::new();
                let absent = state.wants.iter().flat_map(|want| &want.objects).filter(|object| !self.store().placed(object) && seen.insert(&object.sha256));
                state.short = absent.map(|object| object.length).sum();
                format!("machine_disk_full: {}", crate::reclaim::no_room(self.store(), state.short))
            }
            false => {
                let advice = if full { crate::reclaim::advice(self.store(), state.account.needs) } else { String::new() };
                failed(error.clone()).to_string() + &advice
            }
        });
    }

    pub(crate) fn ready(&self) -> Ready {
        let failure = {
            let state = self.required.lock().unwrap();
            if state.pending == 0 && state.failure.is_none() {
                return Ready::Yes;
            }
            state.failure.clone().map(|error| (error, state.short))
        };
        match failure {
            Some((error, short)) => Ready::Failed(error, short),
            None => Ready::Waiting(self.needs()),
        }
    }

    /// What its run needs and what was here, in words (cl-1102): what its run says while it waits, which doesn't move as bytes
    /// arrive (cl-1205: those are its downloads', in the machine's activity).
    pub(crate) fn needs(&self) -> String {
        let account = self.required.lock().unwrap().account;
        match account.has {
            0 => format!("{} to download", gib(account.needs)),
            has => format!("{} to download, {} already on this machine", gib(account.needs), gib(has)),
        }
    }

    /// The components its run waits on while their wants are unanswered (`Awaited`); none once nothing is waited on.
    fn awaited(&self) -> Awaited {
        let wants: Vec<(String, Vec<ObjectRef>)> = self.required.lock().unwrap().wants.iter()
            .filter(|w| !w.settled).map(|w| (w.label.clone(), w.objects.clone())).collect();
        wants.into_iter().map(|(label, objects)| (label, objects.iter().all(|o| self.store().placed(o)))).collect()
    }

    /// What its run waits on while a required component's want is unanswered, for people: per
    /// component, its chunks still absent and where each one's download is (`Phase`), with its bytes
    /// so far and when it last moved; or that every chunk is on disk but its want has not been
    /// answered (it is not bound yet). None once nothing is waited on.
    pub(crate) fn waiting_on(&self) -> Option<String> {
        let wants: Vec<(String, Remote, Vec<ObjectRef>)> = self.required.lock().unwrap().wants.iter()
            .filter(|w| !w.settled).map(|w| (w.label.clone(), w.remote.clone(), w.objects.clone())).collect();
        if wants.is_empty() {
            return None;
        }
        let each: Vec<String> = wants.into_iter().map(|(label, remote, objects)| {
            let absent: Vec<ObjectRef> = objects.iter().filter(|o| !self.store().placed(o)).cloned().collect();
            if absent.is_empty() {
                return format!("{label} is downloaded and being set up ({} pieces on disk)", objects.len());
            }
            let states = self.machine.fetching(&remote, &absent);
            let mut by_phase: Vec<(String, usize)> = vec![];
            let (mut reached, mut length, mut moved, mut unanswered, mut hedged) = (0u64, 0u64, 0u64, 0, 0);
            for (object, state) in absent.iter().zip(&states) {
                let phase = state.map_or_else(|| "not yet with the downloader".to_owned(), |s| s.phase.to_string());
                match by_phase.iter_mut().find(|(p, _)| *p == phase) {
                    Some((_, n)) => *n += 1,
                    None => by_phase.push((phase, 1)),
                }
                reached += state.map_or(0, |s| s.reached);
                length += object.length;
                moved = moved.max(state.map_or(0, |s| s.moved_unix_ms));
                unanswered = unanswered.max(state.map_or(0, |s| s.unanswered));
                hedged += state.map_or(0, |s| s.hedged);
            }
            let phases: Vec<String> = by_phase.iter().map(|(p, n)| format!("{n} {p}")).collect();
            let last = if moved == 0 { String::new() } else { format!("; last moved at {}", clock(moved)) };
            let attempt = match unanswered {
                0 => String::new(),
                unanswered => format!("; {unanswered} of {} tries in a row got nothing", tensorfs::fetch::ATTEMPTS),
            };
            let hedges = match hedged {
                0 => String::new(),
                1 => "; 1 slow request tried again on another connection".to_owned(),
                hedged => format!("; {hedged} slow requests tried again on another connection"),
            };
            format!("{label}, {} of {} ({} of {} pieces left: {}{last}{attempt}{hedges})",
                gib(reached), gib(length), absent.len(), objects.len(), phases.join(", "))
        }).collect();
        // What it needs and what was here, first (cl-1102).
        Some(format!("{}; {}", self.needs(), each.join("; ")))
    }
    /// Want `components` of each of `selected` (header, components) behind everything, held
    /// until the call ends: a warm set member's `downloaded`.
    pub(crate) fn keep(&self, selected: &[(String, Vec<String>)]) -> io::Result<()> {
        let mut kept = self.kept.lock().unwrap();
        if !kept.is_empty() {
            if self.machine.shared().is_some() {
                for (header, components) in selected {
                    let checkpoint = checkpoint(self.store(), header)?;
                    let resolved = storage::chunks_for_checkpoint(self.store(), &checkpoint, components);
                    self.machine.answers(&resolved.objects).map_err(failed)?;
                }
            }
            return Ok(());
        }
        let mut ready = Vec::with_capacity(selected.len());
        for (header, components) in selected {
            let checkpoint = checkpoint(self.store(), header)?;
            let resolved = storage::chunks_for_checkpoint(self.store(), &checkpoint, components);
            // A link is looked at where its file is: not in a folder that doesn't answer.
            self.machine.answers(&resolved.objects).map_err(failed)?;
            let grant_components: &[String] = if resolved.uses_side_file_tables {
                &[]
            } else {
                components
            };
            let remote = self.source(checkpoint.id(), grant_components)?;
            ready.push((checkpoint, resolved.objects, remote));
        }
        let mut held = self.held.lock().unwrap();
        for (checkpoint, objects, remote) in ready {
            if let Some(remote) = remote {
                kept.push(self.machine.want(&remote, objects, priority::BEHIND).map_err(failed)?);
            }
            held.push(checkpoint);
        }
        Ok(())
    }

    /// `needs` in the machine's download line, each checkpoint held until the fetch ends: its needed components at `sure(rank)`,
    /// smallest first as a Start pass reads them; then each extra's at `guess(rank)`, in turn, unless its bytes absent don't fit in
    /// `free` beside all before it (an extra never makes room; a wrong one costs bytes only). A component twice comes once, and a
    /// checkpoint with no components named comes whole. Every fetch of a call reckons what it has and fetches here, once.
    pub(crate) fn lined(&self, needs: &Needs, sure: &dyn Fn(u32) -> u64, guess: &dyn Fn(u32) -> u64, free: u64) -> io::Result<Lined> {
        self.lined_sized(needs, &|_, rank| sure(rank), guess, free)
    }

    /// As [`Fetch::lined`], passing the run's exact total missing bytes (`absent`) alongside `rank`
    /// to `sure(absent, rank)` for Shortest-Remaining-Download-First (SRDF) priority ordering
    /// (Owner decision 2026-12-13).
    pub(crate) fn lined_sized(&self, needs: &Needs, sure: &dyn Fn(u64, u32) -> u64, guess: &dyn Fn(u32) -> u64, free: u64) -> io::Result<Lined> {
        let (mut lined, mut seen, mut counted, mut taken, mut rank) = (Lined::default(), HashSet::new(), HashSet::new(), 0u64, 0u32);
        // An extra's checkpoints stay held only while it does (`guess`): they may go when a need makes room.
        let sets = std::iter::once((None, &needs.needed)).chain(needs.extras.iter().map(|(name, set)| (Some(name.as_str()), set)));
        'sets: for (guessed, set) in sets {
            let (mut parts, mut held) = (vec![], vec![]);
            for (header, components) in set {
                let checkpoint = checkpoint(self.store(), header)?;
                let whole_resolved = storage::chunks_for_checkpoint(self.store(), &checkpoint, components);
                // A link is looked at where its file is: not in a folder that doesn't answer.
                match (self.machine.answers(&whole_resolved.objects), guessed) {
                    (Ok(()), _) => {}
                    (Err(why), None) => return Err(failed(why)),
                    (Err(why), Some(name)) => {
                        lined.held_back.push(format!("{name} isn't fetched ahead of time: {}", why.detail));
                        continue 'sets;
                    }
                }
                let grant_components: &[String] = if whole_resolved.uses_side_file_tables {
                    &[]
                } else {
                    components
                };
                match self.source(checkpoint.id(), grant_components)? {
                    Some(remote) => {
                        let (model, release) = hub_pull(self.store(), checkpoint.id())?.map_or_else(|| (header.clone(), String::new()), |p| (p.model, p.release));
                        let each: Vec<Vec<String>> = match components.is_empty() {
                            true => vec![vec![]],
                            false => components.iter().map(|component| vec![component.clone()]).collect(),
                        };
                        for component in each.into_iter().filter(|component| seen.insert((header.clone(), component.clone()))) {
                            let objects = storage::chunks_for_checkpoint(self.store(), &checkpoint, &component).objects;
                            let absent = objects.iter().filter(|o| !self.store().holds(o)).cloned().collect();
                            let bytes = objects.iter().map(|o| o.length).sum();
                            let label = match component.first() {
                                Some(component) => format!("{model} {component}"),
                                None => model.clone(),
                            };
                            parts.push(Lining {
                                bytes, rank: 0, remote: remote.clone(), model: model.clone(), release: release.clone(), component, label, objects, absent,
                            });
                        }
                    }
                    // One no Hub brings is all here, or its call can't run.
                    None if guessed.is_none() && whole_resolved.objects.iter().any(|o| !self.store().holds(o)) => {
                        lined.unsourced.get_or_insert_with(|| "required local checkpoint input is missing and has no fetch source".to_owned());
                    }
                    None => {}
                }
                held.push(checkpoint);
            }
            parts.sort_by_key(|part| part.bytes);
            let (mut new, mut all) = (HashSet::new(), HashSet::new());
            let absent: Vec<ObjectRef> = (parts.iter().flat_map(|part| &part.absent))
                .filter(|o| !counted.contains(&o.sha256) && new.insert(o.sha256.clone()))
                .cloned()
                .collect();
            let digests: Vec<String> = absent.iter().map(|o| o.sha256.clone()).collect();
            let absent = match (self.machine.to_come(absent), guessed) {
                (Ok(absent), _) => absent,
                (Err(why), None) => return Err(failed(why)),
                (Err(why), Some(name)) => {
                    lined.held_back.push(format!("{name} isn't fetched ahead of time: {}", why.detail));
                    continue;
                }
            };
            lined.lent.extend(digests.into_iter().filter(|digest| !absent.iter().any(|o| o.sha256 == *digest)));
            let absent: u64 = absent.iter().map(|o| o.length).sum();
            // On a person's own computer nothing downloads that may not be read (cl-1762).
            if guessed.is_some() && absent > 0 && self.store().models_leave() > 0 {
                continue;
            }
            if let Some(name) = guessed.filter(|_| taken + absent > free) {
                lined.held_back.push(format!("{name} ({}) isn't downloaded ahead of time: only {} of disk is free beside what's needed first", gib(absent), gib(free.saturating_sub(taken))));
                continue;
            }
            taken += absent;
            counted.extend(new);
            match guessed {
                None => {
                    // What of its needs is here already, each object once.
                    let whole: u64 = (parts.iter().flat_map(|part| &part.objects)).filter(|o| all.insert(o.sha256.clone())).map(|o| o.length).sum();
                    lined.account = Account { has: whole.saturating_sub(absent), needs: absent, ..Account::default() };
                    let new_holds: Vec<Arc<Hold>> = held
                        .iter()
                        .filter_map(|ck| storage::hold_checkpoint(self.store(), &ck.id().sha256).ok())
                        .collect();
                    self.held.lock().unwrap().extend(held);
                    self.holds.lock().unwrap().extend(new_holds);
                    for mut part in parts {
                        part.rank = rank;
                        lined.wants.push((sure(absent, rank), part));
                        rank += 1;
                    }
                }
                Some(_) => {
                    lined.account.extras += absent;
                    lined.guesses.extend(held);
                    for mut part in parts {
                        part.rank = rank;
                        lined.guessed.push((guess(rank), part));
                        rank += 1;
                    }
                }
            }
        }
        Ok(lined)
    }

    /// Re-evaluates this run's SRDF band from both remaining bytes (true SRDF, when known) and
    /// wall-clock wait time (anti-starvation aging). When the effective band drops (e.g. remaining
    /// bytes cross into a smaller band, or another `priority::AGE_STEP` elapses), promotes all
    /// remaining unsettled objects in the downloader without opening new tasks or performing
    /// filesystem I/O while holding `self.required`. Returns `true` if a promotion occurred.
    pub(crate) fn promote_if_needed(&self, remaining_bytes: Option<u64>, waited: std::time::Duration) -> bool {
        if self.ended() || self.order == priority::STARTED || self.order == u64::MAX {
            return false;
        }
        // Snapshot candidate objects under `self.required` and drop the mutex before calling
        // `Store::holds` (filesystem stat) or `Machine::promote`.
        let candidates: Vec<(Remote, Vec<ObjectRef>, u64)> = {
            let mut state = self.required.lock().unwrap();
            if state.pending == 0 {
                return false;
            }
            let remaining = remaining_bytes.unwrap_or(state.account.needs);
            let target = priority::effective_band(state.account.needs, remaining, waited);
            if target >= state.band {
                return false;
            }
            let prev = state.band;
            state.band = target;
            tracing::info!(
                run_seq = self.order,
                from_band = prev,
                to_band = target,
                remaining_mib = remaining >> 20,
                waited_s = waited.as_secs(),
                "SRDF download priority promoted"
            );
            state.wants.iter()
                .filter(|w| !w.settled)
                .map(|w| (w.remote.clone(), w.objects.clone(), priority::next_band(self.order, target, w.rank)))
                .collect()
        };
        let mut promoted = false;
        for (remote, objects, order) in candidates {
            let absent: Vec<ObjectRef> = objects.into_iter().filter(|o| !self.store().placed(o)).collect();
            if !absent.is_empty() {
                self.machine.promote(&remote, &absent, order);
                promoted = true;
            }
        }
        promoted
    }

    /// Every needed component `lined` holds here, each at its order, reporting its bytes (a warm run of
    /// a function): those that came from the Hub and from the datacenter volume, and those held. Its
    /// extras are wanted beside them and waited for until they land or are dropped (`guess`): a warm run
    /// is itself a fetch ahead, no one's request. `wanted` hears once every one of them is in the download line.
    pub(crate) fn download(self: &Arc<Self>, mut lined: Lined, stop: &Stop, progress: &(dyn Fn(u64, u64) + Sync), wanted: &dyn Fn()) -> io::Result<(tensorfs::fetch::Landed, Extras)> {
        self.guess(std::mem::take(&mut lined.guessed), std::mem::take(&mut lined.guesses))?;
        let counted = Arc::new(tensorfs::fetch::Progress::default());
        let wants = lined.wants.into_iter().map(|(order, part)| (part.remote, part.objects, order)).collect();
        let landed = origin::watched(&counted, progress, || self.machine.all(wants, counted.clone(), wanted, stop).map_err(failed))?;
        Ok((landed, Extras(self.clone())))
    }

    /// Wants what `lined` holds absent here, each at its order, none of which gates its run yet: an
    /// orchestrator's internal functions' weights, while its root starts. The needed ones are held until
    /// the fetch ends, its extras until they are dropped (`guess`). While a needed one is absent the machine
    /// lists its download for run `caller` (`activity`); with none (a running call's hint of its next,
    /// which it doesn't wait on now), for no run.
    pub(crate) fn hint(self: &Arc<Self>, mut lined: Lined, caller: Option<&str>) -> io::Result<()> {
        self.guess(std::mem::take(&mut lined.guessed), std::mem::take(&mut lined.guesses))?;
        let mut kept = self.kept.lock().unwrap();
        if self.ended() {
            return Ok(());
        }
        for (order, part) in lined.wants.into_iter().filter(|(_, part)| !part.absent.is_empty()) {
            let hashes: Vec<String> = part.absent.iter().map(|o| o.sha256.clone()).collect();
            {
                let mut failed_set = self.hint_failed.lock().unwrap();
                for hash in &hashes {
                    failed_set.remove(hash);
                }
            }
            let weak = Arc::downgrade(self);
            kept.push(
                self.machine
                    .want_observed(&part.remote, part.absent.clone(), order, move |result| {
                        if result.is_err() {
                            if let Some(fetch) = weak.upgrade() {
                                fetch.hint_failed.lock().unwrap().extend(hashes);
                            }
                        }
                    })
                    .map_err(failed)?,
            );
            if caller.is_some() {
                self.hinted.lock().unwrap().push(part.arriving());
            }
        }
        drop(kept);
        match caller {
            Some(caller) => self.watch(caller),
            None => Ok(()),
        }
    }

    /// Wants `parts` (extras, at their orders) and holds their `checkpoints` until the fetch ends or
    /// they are dropped: by its run's first call, which says which function it is, or for any
    /// need that has to make room (`drop_guesses`). An extra never makes room itself, and no run is
    /// listed as waiting on one.
    fn guess(self: &Arc<Self>, parts: Vec<(u64, Lining)>, checkpoints: Vec<Checkpoint>) -> io::Result<()> {
        let mut guessed = self.guessed.lock().unwrap();
        if self.ended() || parts.iter().all(|(_, part)| part.absent.is_empty()) {
            return Ok(());
        }
        guessed.held.extend(checkpoints);
        for (order, part) in parts.into_iter().filter(|(_, part)| !part.absent.is_empty()) {
            let task = self.machine.want(&part.remote, part.absent.clone(), order).map_err(failed)?;
            guessed.stops.push(task.abort_handle());
            guessed.tasks.push(task);
        }
        drop(guessed);
        let mut guessing = GUESSING.lock().unwrap();
        guessing.retain(|fetch| fetch.strong_count() > 0);
        guessing.push(Arc::downgrade(self));
        Ok(())
    }

    /// Its extras end: their downloads stop and their checkpoints may go.
    pub(crate) fn drop_guessed(&self) {
        let mut guessed = self.guessed.lock().unwrap();
        guessed.stops.drain(..).for_each(|stop| stop.abort());
        guessed.tasks.clear();
        guessed.held.clear();
    }

    /// What it hinted of its needs, listed as the machine's download for run `caller` (`activity`)
    /// while any is absent, by a thread of its own.
    fn watch(self: &Arc<Self>, caller: &str) -> io::Result<()> {
        if self.watching.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let (fetch, caller) = (Arc::downgrade(self), caller.to_owned());
        std::thread::Builder::new().name("weights-ahead".into()).spawn(move || {
            let mut waits: HashMap<String, crate::activity::Waiting> = HashMap::new();
            loop {
                let Some(live) = fetch.upgrade().filter(|f| !f.ended()) else { return };
                let mut each = live.each_hinted();
                each.retain(|each| each.absent);
                if each.is_empty() {
                    waits.clear();
                    live.watching.store(false, Ordering::Release);
                    return;
                }
                waits.retain(|model, _| each.iter().any(|e| e.model == *model));
                for e in &each {
                    let wait = waits.entry(e.model.clone()).or_insert_with(|| {
                        let wait = crate::activity::wait(crate::activity::Kind::Download, &e.model, &caller);
                        live.join(&live.hinted, &e.model, &wait);
                        wait
                    });
                    wait.here(e.here);
                    wait.look();
                }
                drop(live);
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        })?;
        Ok(())
    }

    /// The machine's download of `model` waits on what of it `list` holds (cl-1205): each checkpoint's objects absent when wanted.
    fn join(&self, list: &Mutex<Vec<Arriving>>, model: &str, wait: &crate::activity::Waiting) {
        for arriving in list.lock().unwrap().iter().filter(|arriving| arriving.model == model) {
            arriving.join(&self.machine, wait);
        }
    }

    /// The weights its run waits on that are not all here yet, while any are not; and each
    /// repository of them.
    pub(crate) fn arriving(&self) -> (Option<Weights>, Vec<ModelTransfer>) {
        let waited = self.each(&self.arriving);
        (counted(&waited), waited.into_iter().filter(|each| each.absent).collect())
    }

    /// Hinted objects still absent, excluding any whose background want already failed and stopped fetching.
    fn each_hinted(&self) -> Vec<ModelTransfer> {
        let failed_hashes = self.hint_failed.lock().unwrap().clone();
        self.each_with(&self.hinted, Some(&failed_hashes))
    }

    /// Each of `list`'s repositories, its bytes fetched (an object still arriving counted to the byte it reached) of those it
    /// found absent. An object here stays: its checkpoint is held.
    fn each(&self, list: &Mutex<Vec<Arriving>>) -> Vec<ModelTransfer> {
        self.each_with(list, None)
    }

    fn each_with(&self, list: &Mutex<Vec<Arriving>>, failed_hashes: Option<&HashSet<String>>) -> Vec<ModelTransfer> {
        let mut arriving = list.lock().unwrap();
        let mut each: Vec<ModelTransfer> = vec![];
        for Arriving { model, remote, fetch, here, absent, .. } in arriving.iter_mut() {
            // Each download as it stands, read before the store: one landing meanwhile counts whole.
            let mut states = self.machine.fetching(remote, absent).into_iter();
            let mut missing = 0;
            absent.retain(|object| {
                let state = states.next().flatten();
                let reached = state.map_or(0, |state| state.reached);
                let held = self.store().placed(object);
                if held {
                    return false;
                }
                if state.is_none() && failed_hashes.is_some_and(|set| set.contains(&object.sha256)) {
                    return false;
                }
                missing += object.length - reached.min(object.length);
                true
            });
            let at = match each.iter().position(|seen| seen.model == *model) {
                Some(at) => at,
                None => {
                    each.push(ModelTransfer { model: model.clone(), ..ModelTransfer::default() });
                    each.len() - 1
                }
            };
            let row = &mut each[at];
            (row.done, row.total, row.here) = (row.done + *fetch - missing, row.total + *fetch, row.here + *here);
            row.absent |= !absent.is_empty();
        }
        each
    }

    /// Whether it ended (`end`).
    pub(crate) fn ended(&self) -> bool {
        self.stop.is_cancelled()
    }

    /// Everything it wanted drops and its checkpoints close.
    pub(crate) fn end(&self) {
        self.stop.cancel();
        self.drop_guessed();
        for want in self.kept.lock().unwrap().drain(..) {
            want.abort();
        }
        self.held.lock().unwrap().clear();
        self.holds.lock().unwrap().clear();
        if let Some(replaced) = self.replaced.lock().unwrap().take() {
            replaced.end();
        }
    }
}

/// The repositories of `each` not all here, and the bytes fetched of all they had to fetch.
fn counted(each: &[ModelTransfer]) -> Option<Weights> {
    let models: Vec<&str> = each.iter().filter(|each| each.absent).map(|each| each.model.as_str()).collect();
    let (done, total) = each.iter().fold((0, 0), |(done, total), each| (done + each.done, total + each.total));
    (!models.is_empty()).then(|| Weights { models: models.join(" and "), done, total })
}

/// While what `fetch` wants is not all here, run `id`'s progress says which weights it waits on
/// and how many of their bytes are here, from a quarter-second look at the store; once they are,
/// or the fetch ends, its own stage shows again. While a required want is unanswered, Engine's log
/// says on what (`Fetch::waiting_on`) each time the components it waits on change (`Fetch::awaited`),
/// never as their bytes do (cl-1217: a line every 250 ms per run). A run whose weights are here hears nothing.
pub(crate) fn meter(engine: Arc<Engine>, id: String, fetch: &Arc<Fetch>) {
    if fetch.arriving.lock().unwrap().is_empty() && fetch.required.lock().unwrap().pending == 0 {
        return;
    }
    let (store, fetch, began) = (fetch.store().clone(), Arc::downgrade(fetch), std::time::Instant::now());
    let began_ms = crate::machine::lifecycle::now_ms() as u64;
    let vault_scope = crate::sealed_vault::current_scope();
    let private = crate::private_io::current();
    let started = std::thread::Builder::new().name("weights-meter".into()).spawn(move || {
        crate::sealed_vault::within_optional_scope(vault_scope, || crate::private_io::within(private, || {
        let (mut last, mut said) = (None, Awaited::new());
        // A call's weights show on its root's progress too, the box a person watches (cl-921: H3's segment downloaded 2.5 min
        // with no bytes on its shot): over its own stage, until they're here.
        let root = engine.get(&id).ok().map(|record| record.invocation.root).filter(|root| !root.is_empty() && *root != id);
        // What its run waits on, as this machine lists it (`activity`), by repository, under its root: the run its caller knows. A
        // call's own id named no run there, and its download wasn't shown (cl-1205).
        let caller = engine.run_name(root.as_deref().unwrap_or(&id));
        let tell = |waits: Option<Waits>| {
            if let Some(root) = &root {
                if let Err(error) = engine.observe_waits(root, waits.clone()) {
                    crate::private_io::failed(&engine, root, "what its call waits on", &error);
                }
            }
            engine.observe_waits(&id, waits)
        };
        let mut waits: BTreeMap<String, crate::activity::Waiting> = BTreeMap::new();
        loop {
            let live = fetch.upgrade().filter(|f| !f.ended());
            let (weights, waited) = live.as_ref().map(|f| f.arriving()).unwrap_or_default();
            waits.retain(|model, _| waited.iter().any(|each| each.model == *model));
            for each in &waited {
                let wait = waits.entry(each.model.clone()).or_insert_with(|| {
                    let wait = crate::activity::wait(crate::activity::Kind::Download, &each.model, caller.sent_as());
                    if let Some(live) = &live {
                        live.join(&live.arriving, &each.model, &wait);
                    }
                    wait
                });
                wait.here(each.here);
                wait.look();
            }
            // It says which downloads it waits on, never their bytes: those are the machine's, once (Paul, 11-17).
            let left = weights.as_ref().map_or(0, |weights| weights.total.saturating_sub(weights.done));
            if let Err(error) = tell(waits_of(&waits, left)) {
                crate::private_io::failed(&engine, &id, "what it waits on", &error);
                return;
            }
            let on = live.as_ref().map(|f| f.awaited()).unwrap_or_default();
            // Fire SRDF aging / remaining-bytes promotion whenever either `arriving` (`weights`) OR
            // `required` (`on`) is still unsettled, so `carries(before)` replacing `arriving` can
            // never silence anti-starvation for remaining required wants.
            if weights.is_some() || !on.is_empty() {
                if let Some(live) = &live {
                    let remaining = weights.as_ref().map(|w| w.total.saturating_sub(w.done));
                    live.promote_if_needed(remaining, began.elapsed());
                }
            }
            // Its readers hear the downloads it waits on (`waiting_on`) and its record what it had and needed (`weights`), never
            // has/needs words set here (cl-1230: they showed only once its downloads had landed, still saying what was to download).
            if on != said {
                if let Some(words) = live.as_ref().and_then(|f| f.waiting_on()) {
                    tracing::info!("run {id}: {WAITING_FOR_MODELS}{}", crate::private_io::openly(&engine, &id, format_args!(": {words}")));
                }
                said = on;
            }
            // What the run waited for lands in the transport log, as a pull's does.
            if weights.is_none() && said.is_empty() {
                if let (Some(Weights { models, total, .. }), true) = (last, live.is_some()) {
                    let waited = format!("mib={} seconds={:.1} run={id}", total >> 20, began.elapsed().as_secs_f64());
                    let models = match crate::private_io::openly(&engine, &id, format_args!("{models}")) {
                        none if none.is_empty() => "-".to_owned(),
                        models => models,
                    };
                    storage::transport(&store, "arrived", &models, &waited);
                    // Its time waiting on them is no part of its compute (`journal::Ran`).
                    if let Err(error) = engine.fetched(&id, began_ms, crate::machine::lifecycle::now_ms() as u64) {
                        crate::private_io::failed(&engine, &id, "when its weights arrived", &error);
                    }
                }
                return;
            }
            if engine.get(&id).is_ok_and(|record| record.state.terminal()) {
                let _ = tell(None);
                return;
            }
            drop(live);
            if weights.is_some() {
                last = weights;
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        }));
    });
    if let Err(error) = started {
        tracing::warn!("its weights' progress: {error}");
    }
}

impl Drop for Fetch {
    fn drop(&mut self) {
        self.end();
    }
}

/// A download's extras (Z), still coming once its needs (Y) landed: never waited on (cl-1102; cl-1123: a predicted request is
/// `ready`, and may load, the moment its needs are here).
pub(crate) struct Extras(Arc<Fetch>);

impl Extras {
    /// They come on, behind every need, on a thread of their own, until they land, are dropped (`drop_guesses`), or `stop` ends them.
    pub(crate) fn follow(self, stop: Stop) {
        let tasks = std::mem::take(&mut self.0.guessed.lock().unwrap().tasks);
        if tasks.is_empty() {
            return;
        }
        let fetch = self.0;
        let started = std::thread::Builder::new().name("extras".into()).spawn(move || {
            let machine = fetch.machine.clone();
            // A dropped guess ends its task: that ends no wait here.
            let _ = machine.block(&stop, async move {
                for task in tasks {
                    let _ = task.await;
                }
                Ok(())
            });
            drop(fetch);
        });
        if let Err(error) = started {
            tracing::warn!("its extras aren't followed: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tensorfs::fetch::{Boxed, Location, Origin};

    struct DummyOrigin;
    impl Origin for DummyOrigin {
        fn locate<'a>(&'a self, _objects: &'a [ObjectRef]) -> Boxed<'a, tensorfs::err::Result<Vec<Location>>> {
            Box::pin(async { Ok(vec![]) })
        }
    }

    #[test]
    fn promote_if_needed_steps_monotonically_and_skips_started_or_settled() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::shared(tmp.path().join("store")).unwrap());
        let machine = Machine::new(store, None).unwrap();
        let remote = Remote { origin: Arc::new(DummyOrigin), trust: None };
        let missing_obj = ObjectRef::of(b"pending-chunk-not-in-store");
        let moss_bytes = 9 * (1u64 << 30) + 205 * (1u64 << 20); // ~9.2 GiB -> Band 4

        // Queued root run #101 starts in Band 4.
        let fetch = Fetch::new(machine.clone(), None, 101);
        {
            let mut state = fetch.required.lock().unwrap();
            state.pending = 1;
            state.account = Account { needs: moss_bytes, ..Account::default() };
            state.band = priority::size_band(moss_bytes);
            state.wants.push(RequiredWant {
                label: "moss text_encoder".into(),
                remote: remote.clone(),
                objects: vec![missing_obj.clone()],
                rank: 0,
                settled: false,
            });
        }

        // Before first AGE_STEP (15s) with unchanged remaining bytes: no promotion.
        assert!(!fetch.promote_if_needed(Some(moss_bytes), Duration::from_secs(10)));
        assert_eq!(fetch.required.lock().unwrap().band, 4);

        // At 15s (even when remaining bytes are unknown / None after `carries`): promotes 4 -> 3;
        // repeated tick at 16s is a no-op.
        assert!(fetch.promote_if_needed(None, Duration::from_secs(15)));
        assert_eq!(fetch.required.lock().unwrap().band, 3);
        assert!(!fetch.promote_if_needed(None, Duration::from_secs(16)));

        // If remaining bytes drop into Band 1 (200 MiB) at 20s: jumps directly 3 -> 1.
        assert!(fetch.promote_if_needed(Some(200 << 20), Duration::from_secs(20)));
        assert_eq!(fetch.required.lock().unwrap().band, 1);

        // At 60s: promotes 1 -> 0 (anti-starvation floor).
        assert!(fetch.promote_if_needed(Some(200 << 20), Duration::from_secs(60)));
        assert_eq!(fetch.required.lock().unwrap().band, 0);
        assert!(!fetch.promote_if_needed(Some(200 << 20), Duration::from_secs(120)));

        // STARTED (order == 0) never promotes and reports `is_started()`.
        let started_fetch = Fetch::new(machine, None, priority::STARTED);
        assert!(started_fetch.is_started());
        assert!(!fetch.is_started());
        {
            let mut state = started_fetch.required.lock().unwrap();
            state.pending = 1;
            state.account = Account { needs: moss_bytes, ..Account::default() };
            state.band = 4;
            state.wants.push(RequiredWant {
                label: "child".into(),
                remote,
                objects: vec![missing_obj],
                rank: 0,
                settled: false,
            });
        }
        assert!(!started_fetch.promote_if_needed(Some(0), Duration::from_secs(120)));
    }

    /// Two runs each judged alone, and the disk then refuses one's download: it says what it still needs, for its run to wait for (cl-1762).
    #[test]
    fn a_download_the_disk_refuses_says_what_is_still_to_come() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::shared(tmp.path().join("store")).unwrap());
        store.share_disk(1 << 60, Duration::MAX, |_| true);
        let machine = Machine::new(store.clone(), None).unwrap();
        let fetch = Fetch::new(machine, None, 101);
        let object = |n: u8, length| ObjectRef { length, ..ObjectRef::of(&[n]) };
        let (here, first, second) = (store.put_bytes(b"here").unwrap(), object(1, 2_000_000_000), object(2, 1_000_000_000));
        let want = |objects: &[&ObjectRef]| RequiredWant {
            label: "transformer".into(), remote: Remote { origin: Arc::new(DummyOrigin), trust: None }, objects: objects.iter().map(|o| (*o).clone()).collect(), rank: 0, settled: false,
        };
        let mut state = fetch.required.lock().unwrap();
        (state.pending, state.wants) = (2, vec![want(&[&here, &first]), want(&[&first, &second])]);
        fetch.missed(&mut state, 0, &Refusal { code: Code::CAPACITY_EXHAUSTED, detail: "admit".into() });
        drop(state);
        let Ready::Failed(why, 3_000_000_000) = fetch.ready() else { panic!("{:?}", fetch.ready()) };
        assert!(why.starts_with("machine_disk_full: This needs 3 GB of models, and this computer has no more room."), "{why}");
    }

    /// `Fetch::missed` checks `placed` (local store records only), never dereferencing a link into `base_store`.
    #[cfg(unix)]
    #[test]
    fn missed_counts_linked_blobs_by_local_place_without_touching_base_store() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::shared(tmp.path().join("store")).unwrap());
        store.share_disk(1 << 60, Duration::MAX, |_| true);
        let linked = ObjectRef { length: 2_000_000_000, ..ObjectRef::of(b"linked-in-gone-base") };
        let missing = ObjectRef { length: 1_000_000_000, ..ObjectRef::of(b"still-missing") };
        // Dangling symlink simulating an unreachable/gone shared folder: `holds()` would follow it
        // and say absent, whereas `placed()` inspects only local store metadata.
        let link_path = store.path(&linked).unwrap();
        std::fs::create_dir_all(link_path.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(tmp.path().join("nonexistent-base/blob"), &link_path).unwrap();
        assert!(store.placed(&linked) && !store.holds(&linked));

        let machine = Machine::new(store, None).unwrap();
        let fetch = Fetch::new(machine, None, 101);
        let mut state = fetch.required.lock().unwrap();
        state.pending = 1;
        state.wants = vec![RequiredWant {
            label: "transformer".into(),
            remote: Remote { origin: Arc::new(DummyOrigin), trust: None },
            objects: vec![linked, missing],
            rank: 0,
            settled: false,
        }];
        fetch.missed(&mut state, 0, &Refusal { code: Code::CAPACITY_EXHAUSTED, detail: "admit".into() });
        drop(state);
        let Ready::Failed(why, 1_000_000_000) = fetch.ready() else { panic!("{:?}", fetch.ready()) };
        assert!(why.starts_with("machine_disk_full: This needs 1 GB of models"), "{why}");
    }

    #[test]
    fn failed_hint_exits_watch_and_drops_activity_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(Store::shared(tmp.path().join("store")).unwrap());
        let machine = Machine::new(store, None).unwrap();
        let remote = Remote { origin: Arc::new(DummyOrigin), trust: None };
        let missing_obj = ObjectRef::of(b"hinted-chunk-that-fails-to-locate");
        let caller = "run-failed-hint-test";

        let fetch = Fetch::new(machine, None, 202);
        let lined = Lined {
            wants: vec![(
                tensorfs::fetch::SOFTWARE,
                Lining {
                    bytes: missing_obj.length,
                    rank: 0,
                    remote,
                    model: "test/failed-hint-model".into(),
                    release: "main".into(),
                    component: vec![],
                    label: "test/failed-hint-model".into(),
                    objects: vec![missing_obj.clone()],
                    absent: vec![missing_obj.clone()],
                },
            )],
            ..Lined::default()
        };

        fetch.hint(lined, Some(caller)).unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while fetch.watching.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }

        assert!(
            !fetch.watching.load(Ordering::Acquire),
            "Fetch::watch() must exit once all hinted objects have failed instead of spinning forever"
        );
        assert!(
            fetch.hint_failed.lock().unwrap().contains(&missing_obj.sha256),
            "failed hinted object hash must be recorded via want_observed"
        );
        assert!(
            !crate::activity::downloading().contains_key(caller),
            "activity::Waiting guard must be dropped once watch() exits"
        );
    }
}
