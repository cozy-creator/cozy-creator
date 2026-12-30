//! The machine's caches manage themselves, with no purge verb. Each expires a TTL after its
//! last use. A disk is low when no more than its reserve is free (`Disk`). The TensorFS store
//! evicts on its own: orphans, then idle model lanes, least recently used first.
//! On a low disk a sweep drops, least recently used first until it is not low: uv cache
//! entries no environment links, settled logs, memoized stages, update downloads, unused
//! generations (then the uv entries only they linked), compiled kernels, only when they alone
//! lift it, and last, once the store evicted what it may, a run's held outputs (`Objects::make_room`). Garbage goes every sweep once
//! idle: a run's result copies once nothing reads them and a generation whose build failed.
//! Only bytes an unlink frees on the measured filesystem count:
//! single-link files this process does not hold open, on that filesystem. Optional cache
//! writes are skipped on a low disk. Never evicted: result copies a client hasn't read (durable
//! outputs), an output a run is using or was read within `IDLE`, the same TTL for the rest,
//! journal rows, a generation a run holds or an installation names, a uv entry an environment
//! links, a kernel namespace a live executor or kernel boot holds. A run's held output isn't
//! among these: a machine doesn't track what a client has collected, so on a disk still low
//! after everything else, one nothing used for `IDLE` goes, read or not. Each sweep logs what it
//! freed and its bytes; what fills the disk by kind is measured with each sweep and whenever
//! the disk moves (`usage`).
use crate::{catalog::Catalog, execution::Engine};
use ::api::room;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::{Condvar, Mutex, PoisonError},
    time::{Duration, SystemTime},
};
use platform::durable::{self, FileId};

/// Legacy retention parameter passed to `objects::root` (local caches themselves are never evicted
/// solely for age while disk is not short: cl-1376, design/liveness.md §5).
pub(crate) const TTL: Duration = Duration::from_secs(7 * 24 * 60 * 60);
/// Installed or used within one sweep period counts as in use, even on a low disk: an
/// install is never evicted between its creation and its first run or binding.
pub(crate) const IDLE: Duration = Duration::from_secs(10 * 60);

/// 1/50 of the filesystem, at least 1 GiB and at most 10 GiB.
const RESERVE_BYTES: (u64, u64) = (1 << 30, 10 << 30);
const RESERVE_DIVISOR: u64 = 50;
const RESERVE_INODES: u64 = 32;

/// A model no run read for this long goes by itself there when another needs the room.
const OLD: Duration = Duration::from_secs(14 * 24 * 60 * 60);

/// The models of a person's own computer's store share its disk with all that's theirs. A rental's disk is there for them. Whoever opens
/// that store says so to it, Calcifer too while no engine runs. `budget`: the most they may take there in all (`machine.models_budget`).
pub fn share(store: &crate::storage::Store, budget: Option<u64>) {
    store.share_disk(room::KEPT_FREE, OLD, stays);
    store.set_budget(budget);
}

/// The models that renders waiting in this computer's Calcifer read, as it says whenever it's asked: nothing of them is kept here.
pub(crate) static WAITED_FOR: Mutex<Option<std::sync::Arc<dyn Fn() -> Vec<String> + Send + Sync>>> = Mutex::new(None);

/// Whether `model` goes only at a person's word, however old it is: one that's only on this computer, Qwen4 and H3's, and what a render
/// waits to read. What a run here reads is held by it.
fn stays(model: &str) -> bool {
    let waited_for = || {
        let asked = WAITED_FOR.lock().unwrap_or_else(PoisonError::into_inner).clone();
        asked.is_some_and(|asked| asked().iter().any(|name| name.eq_ignore_ascii_case(model)))
    };
    crate::storage::is_local(model) || api::builtins::stays(model) || waited_for()
}

/// One filesystem: its size and what is free on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Disk {
    pub capacity: u64,
    pub available: u64,
    /// Zero when the filesystem has no inode limit.
    pub inodes: u64,
    pub available_inodes: u64,
}

impl Disk {
    pub(crate) fn measure(root: &Path) -> io::Result<Disk> {
        let space = platform::durable::space(root).map_err(|error| {
            io::Error::other(format!("cannot measure the filesystem under {}: {error}", root.display()))
        })?;
        Ok(Disk {
            capacity: space.total,
            available: space.free,
            inodes: space.inodes,
            available_inodes: space.free_inodes,
        })
    }

    /// Never written into by an optional cache.
    pub(crate) fn reserve(&self) -> u64 {
        (self.capacity / RESERVE_DIVISOR).clamp(RESERVE_BYTES.0, RESERVE_BYTES.1)
    }

    /// A low disk has no more than its reserve free: the bytes to free before it has more.
    pub(crate) fn short(&self) -> Option<u64> {
        let low = self.available <= self.reserve()
            || (self.inodes > 0 && self.available_inodes <= RESERVE_INODES);
        low.then(|| (self.reserve() + 1).saturating_sub(self.available).max(1))
    }
    /// What a write may still take: what is free past the reserve.
    pub(crate) fn free(&self) -> u64 {
        self.available.saturating_sub(self.reserve())
    }
}

/// The filesystem under `path`, now.
pub(crate) fn measure(path: &Path) -> io::Result<Disk> {
    Disk::measure(path)
}

/// The disk under `store` as a model still to download sees it: without what models leave free there beyond the reserve.
pub(crate) fn for_models(store: &crate::storage::Store) -> io::Result<Disk> {
    let disk = measure(store.root())?;
    Ok(Disk { available: disk.available.saturating_sub(beyond_reserve(store, &disk)), ..disk })
}

/// What models leave free on `store`'s disk (`Store::models_leave`) beyond the reserve of every write.
pub(crate) fn beyond_reserve(store: &crate::storage::Store, disk: &Disk) -> u64 {
    store.models_leave().saturating_sub(disk.reserve())
}

/// What one sweep removed: entries and bytes by kind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Swept {
    kinds: BTreeMap<Kind, (usize, u64)>,
}

impl Swept {
    pub(crate) fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.kinds.values().map(|(_, bytes)| bytes).sum()
    }

    pub(crate) fn add(&mut self, kind: Kind, count: usize, bytes: u64) {
        if count > 0 {
            let entry = self.kinds.entry(kind).or_default();
            (entry.0, entry.1) = (entry.0 + count, entry.1 + bytes);
        }
    }
}

impl std::fmt::Display for Swept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kinds: Vec<String> = self.kinds.iter().map(|(kind, (n, bytes))| format!("{n} {} {}", kind.name(), size(*bytes))).collect();
        f.write_str(&kinds.join(", "))
    }
}

/// Bytes as people write them, decimal as disks are sold (cl-1084): `340MB`, `2.1GB`, `200GB`.
pub(crate) fn size(bytes: u64) -> String {
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1000.0 && unit < 4 {
        value /= 1000.0;
        unit += 1;
    }
    let unit = ["B", "KB", "MB", "GB", "TB"][unit];
    match value {
        _ if unit == "B" => format!("{bytes}B"),
        value if value < 10.0 => format!("{value:.1}{unit}"),
        value => format!("{value:.0}{unit}"),
    }
}

/// The persistent compiled-kernel store (`Seal::prepare`'s `<root>/u<uid>/`). Every executor
/// and kernel boot holds its namespace's lock (`kernel_hold`) shared until it exits; a sweep
/// touches a namespace only while it holds that lock exclusively.
pub(crate) struct KernelCaches {
    pub root: PathBuf,
}

/// The lock of one kernel namespace, beside it where its identity cannot reach.
pub(crate) fn kernel_hold(kernels: &Path, namespace: &str) -> io::Result<File> {
    File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(kernels.join(format!(".{namespace}.hold")))
}

/// Everything one sweep looks at.
pub(crate) struct Caches<'a> {
    pub engine: &'a Engine,
    pub catalog: &'a Catalog,
    /// Generations installations or configured packages still name.
    pub bound: &'a HashSet<String>,
    pub kernels: Option<&'a KernelCaches>,
    pub memo: Option<&'a crate::memo::Memo>,
    /// The filesystem the machine's state is on (`measure`; a test's own).
    pub disk: &'a dyn Fn() -> io::Result<Disk>,
}

/// What a sweep drops, in a low disk's order: plan entries from `Result` to `Kernel`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Kind {
    Staging,
    Object,
    Result,
    Log,
    Memo,
    Update,
    Generation,
    Kernel,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Staging => "staging spools",
            Kind::Object => "held outputs' objects",
            Kind::Result => "result copies",
            Kind::Log => "logs",
            Kind::Memo => "memoized stages",
            Kind::Update => "update downloads",
            Kind::Generation => "package environments",
            Kind::Kernel => "kernel caches",
        }
    }
}

/// One entry a sweep may drop. A generation's exclusive `.hold` lock, once taken, is kept
/// from planning through deletion.
struct Entry {
    kind: Kind,
    path: PathBuf,
    used: SystemTime,
    hold: Option<File>,
    /// The lock its users take (a kernel namespace's `.hold`): taken exclusively around this
    /// entry's removal alone, never across a sweep. Busy, it stays.
    guard: Option<PathBuf>,
}

impl Entry {
    fn remove(&mut self) -> io::Result<bool> {
        let _guard = match &self.guard {
            Some(guard) => match File::options().write(true).open(guard) {
                Ok(lock) if lock.try_lock().is_ok() => Some(lock),
                _ => return Ok(false),
            },
            None => None,
        };
        if self.kind != Kind::Generation {
            return Ok(remove(&self.path));
        }
        if self.hold.is_none() {
            let Ok(hold) = File::open(self.path.join(".hold")) else {
                return Ok(false);
            };
            if hold.try_lock().is_err() {
                return Ok(false);
            }
            self.hold = Some(hold);
        }
        // Once renamed no resolve can find it; the lock is held until it is gone.
        let name = self.path.file_name().unwrap().to_string_lossy();
        let doomed = self.path.with_file_name(format!(".collect-{name}"));
        // Windows renames no directory with a file open under it, its own hold included: the
        // lock proved no holder, and a resolve that takes the hold in between is refused the
        // same way, so a refused rename is a held generation.
        #[cfg(windows)]
        {
            self.hold = None;
            match fs::rename(&self.path, &doomed) {
                Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok(false),
                renamed => renamed?,
            }
        }
        #[cfg(not(windows))]
        fs::rename(&self.path, &doomed)?;
        fs::remove_dir_all(&doomed)?;
        Ok(true)
    }
}

/// Delete generation `identity` under `generations` now (a removed installation's), unless a
/// process holds it: renamed first, so no resolve finds it. The bytes it freed, or None when
/// it is held (an executor of it still runs); reclaim removes it once nothing names it.
pub(crate) fn remove_generation(path: PathBuf) -> io::Result<Option<u64>> {
    let Ok(filesystem) = FileId::at(&path).map(|id| id.dev) else {
        return Ok(Some(0));
    };
    let bytes = releasable(&path, filesystem, &open_files()).unwrap_or(0);
    let mut entry = Entry { kind: Kind::Generation, path, used: SystemTime::now(), hold: None, guard: None };
    let removed = entry.remove()?;
    if removed {
        tracing::info!("removed a package environment: {}", size(bytes));
    }
    Ok(removed.then_some(bytes))
}

/// Newest write, or read of a file, anywhere inside: an entry's last use. A read stamps a
/// file's access at most daily (relatime); a filesystem that never does falls back to
/// writes. A directory's own access time is this scan's, so it never counts.
fn last_use(path: &Path) -> SystemTime {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return SystemTime::UNIX_EPOCH;
    };
    let written = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
    if metadata.is_dir() {
        let children = fs::read_dir(path).into_iter().flatten().flatten();
        children
            .map(|entry| last_use(&entry.path()))
            .fold(written, SystemTime::max)
    } else {
        written.max(metadata.accessed().unwrap_or(SystemTime::UNIX_EPOCH))
    }
}

fn modified(path: &Path) -> SystemTime {
    fs::symlink_metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn unused_for(used: SystemTime, age: Duration) -> bool {
    SystemTime::now()
        .duration_since(used)
        .is_ok_and(|unused| unused > age)
}

fn remove(path: &Path) -> bool {
    let removed = if path.is_dir() {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    };
    match removed {
        Ok(()) => true,
        Err(error) if error.kind() == io::ErrorKind::NotFound => false,
        Err(error) => {
            tracing::warn!("reclaim {}: {error}", path.display());
            false
        }
    }
}

/// Bytes unlinking `path` would free now (`releasable`), for a removal's log line.
pub(crate) fn freeable(path: &Path) -> u64 {
    FileId::at(path).ok().and_then(|id| releasable(path, id.dev, &open_files())).unwrap_or(0)
}

/// Files this process holds open: unlinking one frees nothing yet. Linux lists them; elsewhere
/// none are known, and an open file unlinked there frees its bytes once it closes.
fn open_files() -> HashSet<FileId> {
    let Ok(descriptors) = fs::read_dir("/proc/self/fd") else {
        return HashSet::new();
    };
    descriptors
        .flatten()
        .filter_map(|fd| FileId::at(&fd.path()).ok())
        .collect()
}

/// Bytes unlinking `path` frees on `filesystem`, or None when something under it is open
/// here. Multiply linked files free nothing (uv environments share payload with a cache);
/// symlinks are not followed and another mount is never counted.
fn releasable(path: &Path, filesystem: u64, open: &HashSet<FileId>) -> Option<u64> {
    let metadata = fs::symlink_metadata(path).ok()?;
    if metadata.file_type().is_symlink() {
        return Some(0);
    }
    let id = FileId::at(path).ok()?;
    if id.dev != filesystem {
        return Some(0);
    }
    if open.contains(&id) {
        return None;
    }
    let own = durable::allocated(&metadata);
    if metadata.is_dir() {
        fs::read_dir(path)
            .ok()?
            .flatten()
            .try_fold(own, |total, entry| {
                Some(total + releasable(&entry.path(), filesystem, open)?)
            })
    } else if durable::links(path).ok()? == 1 {
        Some(own)
    } else {
        Some(0)
    }
}

/// Kernel entries of every namespace no live process holds, each with its namespace's lock.
/// A namespace is locked only while it is read, and again around each entry's removal.
fn kernel_entries(caches: &KernelCaches) -> Vec<(PathBuf, PathBuf)> {
    let mut entries = vec![];
    let Ok(namespaces) = fs::read_dir(&caches.root) else {
        return entries;
    };
    for namespace in namespaces.flatten() {
        if !namespace.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue; // never through a link, and not a lock file
        }
        let name = namespace.file_name().to_string_lossy().into_owned();
        let lock = kernel_hold(&caches.root, &name);
        let Some(_reading) = lock.ok().filter(|lock| lock.try_lock().is_ok()) else {
            continue;
        };
        let guard = caches.root.join(format!(".{name}.hold"));
        for child in fs::read_dir(namespace.path())
            .into_iter()
            .flatten()
            .flatten()
        {
            entries.push((child.path(), guard.clone()));
        }
    }
    entries
}

/// What the current scope's runs left in their folders.
fn sweep_runs(engine: &Engine, reconciling: bool, open: &HashSet<FileId>, swept: &mut Swept) {
    let Ok(root) = engine.run_root() else { return };
    let Ok(filesystem) = FileId::at(&root).map(|id| id.dev) else { return };
    let entries = |dir| fs::read_dir(root.join(dir)).into_iter().flatten().flatten();
    // Spools of settled or unknown runs are leftovers of a crash; blocked while Reconciling (tfs-316).
    for entry in entries("staging").filter(|_| !reconciling) {
        let id = entry.file_name().to_string_lossy().into_owned();
        let settled = match engine.get(&id) {
            Ok(record) => record.state.terminal(),
            Err(error) => error.kind() == io::ErrorKind::NotFound,
        };
        let bytes = releasable(&entry.path(), filesystem, open).unwrap_or(0);
        if settled && remove(&entry.path()) {
            swept.add(Kind::Staging, 1, bytes);
        }
    }
    // Result copies, once what they were kept for has them; until then they are durable outputs.
    for entry in entries("results") {
        let id = entry.file_name().to_string_lossy().into_owned();
        if engine.result_copies_spent(&id).unwrap_or(false) {
            let bytes = releasable(&entry.path(), filesystem, open).unwrap_or(0);
            if remove(&entry.path()) {
                swept.add(Kind::Result, 1, bytes);
            }
        }
    }
}

/// The uv cache's unpacked wheels (`archive-v0/<id>`) no environment links, each removed once its
/// last link went since the previous pass (an environment or PyTorch base dropped takes what only
/// it used), else past the TTL since it was last linked or let go (its newest ctime), or on a low
/// disk least recently used first until it is not. Environments hard-link a machine cache's files and
/// symlink an image's seeded one (so overlayfs never copies its payload): an entry with a file
/// linked twice (a hard-linked environment's, the image's own interpreter's) or one an
/// environment under `environments` symlinks stays. uv takes the cache's `.lock` shared for
/// TTL always; on a low disk, least recently used first until it is not (`Kind`'s order).
pub(crate) fn sweep(caches: &Caches) -> io::Result<Swept> {
    // One at a time: the reclaim thread's and a store admit's (`Service::reclaim_for`).
    static SWEEPING: Mutex<()> = Mutex::new(());
    let _one = SWEEPING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut swept = Swept::default();
    let engine = caches.engine;
    let root = &engine.root;
    let filesystem = FileId::at(root).or_else(|_| FileId::at(engine.run_data_root()))?.dev;
    let open = open_files();
    // Lock-free atomic read of StoreWriter's reconciling gate (`tfs-316`): `reclaim::sweep` can
    // be invoked reentrantly from `Store::on_short` -> `Service::reclaim_for` and MUST never
    // acquire the outer `Mutex<StoreWriter>`.
    let reconciling = caches.engine.store.is_reconciling();
    for scope in engine.dispatch_scopes() {
        crate::sealed_vault::within_scope_opt(scope.as_deref(), || sweep_runs(engine, reconciling, &open, &mut swept));
    }
    let mut entries = vec![];
    let mut add = |kind, path: PathBuf, used, guard| entries.push(Entry { kind, path, used, hold: None, guard });
    // Logs no unfinished run names (machine logs, rotated copies): diagnostics.
    if let Ok(logs) = fs::read_dir(root.join("logs")) {
        for entry in logs.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let id = name.split('.').next().unwrap_or_default();
            let settled = match engine.get(id) {
                Ok(record) => record.state.terminal(),
                Err(error) => error.kind() == io::ErrorKind::NotFound,
            };
            if settled {
                add(Kind::Log, entry.path(), modified(&entry.path()), None);
            }
        }
    }
    if let Some(memo) = caches.memo {
        let (count, bytes) = memo.sweep(); // its own TTL and cap
        swept.add(Kind::Memo, count, bytes);
        for home in memo.homes() {
            let used = last_use(&home);
            add(Kind::Memo, home, used, None);
        }
    }
    // Garbage once idle, each sweep: a generation whose build failed or was cut short (no
    // record, its build lock free).
    let mut garbage = |kind, path: &Path, used| {
        let bytes = releasable(path, filesystem, &open).unwrap_or(0);
        if unused_for(used, IDLE) && remove(path) {
            swept.add(kind, 1, bytes);
        }
    };
    let generations = caches.catalog.root();
    let engine_dir = generations.parent().unwrap_or(generations);
    // Generations unbound by any installation, unfinished run or configured package: a
    // resolve touches `.hold`, and a holder's shared lock on it refuses collection.
    for entry in fs::read_dir(generations)?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(".collect-") {
            remove(&entry.path()); // an interrupted collection
        } else if name.len() == 32
            && name.bytes().all(|b| b.is_ascii_hexdigit())
            && !caches.bound.contains(&name)
        {
            if entry.path().join("generation.json").is_file() {
                let used = modified(&entry.path().join(".hold"));
                add(Kind::Generation, entry.path(), used, None);
                continue;
            }
            let lock = File::open(generations.join(".locks").join(format!("{name}.lock")));
            let _building = match lock {
                Ok(lock) if lock.try_lock().is_err() => continue,
                lock => lock,
            };
            garbage(Kind::Generation, &entry.path(), modified(&entry.path()));
        }
    }
    // An update's staged and downloaded files: a dev build sent again, a release fetched again.
    for dir in ["staged", "downloads"] {
        for entry in fs::read_dir(engine_dir.join("update").join(dir)).into_iter().flatten().flatten() {
            let used = last_use(&entry.path());
            add(Kind::Update, entry.path(), used, None);
        }
    }
    // No lock is held across the sweep: each kernel entry takes its users' lock around its own
    // removal, and one in use stays for the next sweep.
    for (path, guard) in caches.kernels.map(kernel_entries).unwrap_or_default() {
        let used = last_use(&path);
        add(Kind::Kernel, path, used, Some(guard));
    }
    let discard = |entry: &mut Entry, swept: &mut Swept| -> io::Result<()> {
        let bytes = releasable(&entry.path, filesystem, &open).unwrap_or(0);
        if entry.remove()? {
            swept.add(entry.kind, 1, bytes);
        }
        Ok(())
    };
    // Nothing is deleted solely for its age while the disk is not short (design/liveness.md §5, cl-1376):
    // compiled kernels, unbound generations, memo, and logs stay until disk pressure (`short()`) evicts LRU.
    let kept = entries;
    if (caches.disk)()?.short().is_some() {
        // Droppable now, each kind least recently used first; a generation once idle and unheld.
        let mut plan = vec![];
        for mut entry in kept {
            if entry.kind == Kind::Update && !unused_for(entry.used, IDLE) {
                continue;
            }
            if entry.kind == Kind::Generation {
                let hold = File::open(entry.path.join(".hold")).ok().filter(|hold| hold.try_lock().is_ok());
                if !unused_for(entry.used, IDLE) || hold.is_none() {
                    continue;
                }
                entry.hold = hold;
            }
            if let Some(bytes) = releasable(&entry.path, filesystem, &open).filter(|b| *b > 0) {
                plan.push((entry, bytes));
            }
        }
        plan.sort_by_key(|(entry, _)| (entry.kind, entry.used));
        let (kernels, before): (Vec<_>, Vec<_>) = plan.into_iter().partition(|(entry, _)| entry.kind == Kind::Kernel);
        for (mut entry, _) in before {
            if (caches.disk)()?.short().is_none() {
                break;
            }
            discard(&mut entry, &mut swept)?;
        }
        // Kernels go only if they alone cover what is still missing.
        let cover: u64 = kernels.iter().map(|(_, bytes)| bytes).sum();
        for (mut entry, _) in kernels {
            match (caches.disk)()?.short() {
                Some(short) if cover >= short => discard(&mut entry, &mut swept)?,
                _ => break,
            }
        }
    }
    Ok(swept)
}

/// What fills the machine's disk, by kind, as last measured (`measure_usage`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    pub models: u64,
    pub environments: u64,
    pub runtime: u64,
    pub runs: u64,
    /// What the store could free for a download (`room_freed`).
    pub reclaimable: u64,
    /// What its models leave free (`Store::models_leave`), and their budget; 0: none.
    pub leaves: u64,
    pub budget: u64,
}

/// What may let a model go for a download: the idle executors `ended`, and the constructions `released` of the executors `loaded`
/// that take `release` (tfs-303), their processes kept warm.
pub(crate) struct Letting<'a> {
    pub ended: &'a BTreeSet<u32>,
    pub loaded: &'a BTreeMap<u32, crate::gpu_service::LoadedModels>,
    pub released: &'a BTreeSet<(u32, String)>,
}

/// Every construction of `loaded` that no call runs on: what `Letting` lets go when the room is asked for.
pub(crate) fn every_idle(loaded: &BTreeMap<u32, crate::gpu_service::LoadedModels>) -> BTreeSet<(u32, String)> {
    loaded.iter().flat_map(|(pid, models)| models.idle.keys().map(|c| (*pid, c.clone()))).collect()
}

/// Whether a download may take `lane`: every process holding it is an idle executor `ended` for the room, or one that runs nothing
/// (`Pool::idle_models`), holding it only for constructions each `released` (tfs-303); never one a queued or running job
/// holds. The one rule (cl-1235) for Status's `reclaimable`, which the quote weighs a call's weights against, and `room_for`: a call
/// the quote sends is one the machine makes room for.
pub(crate) fn frees(lane: &tensorfs::store::retention::RoomLane, letting: &Letting) -> bool {
    lane.holders.iter().all(|pid| letting.ended.contains(pid) || letting.loaded.get(pid).is_some_and(|models| {
        let mut held = models.idle.iter().filter(|(_, headers)| headers.iter().any(|h| lane.keeps(h))).peekable();
        !models.live.iter().any(|h| lane.keeps(h)) && held.peek().is_some() && held.all(|(c, _)| letting.released.contains(&(*pid, c.clone())))
    }))
}

/// What `store`, with `room`, could free for a download (`frees`) with what nothing keeps; on a person's own computer only what goes
/// unasked (`Store::make_room_for_model`, cl-1762).
pub(crate) fn room_freed(store: &crate::storage::Store, room: &tensorfs::store::retention::Room, letting: &Letting) -> u64 {
    room.freed(|lane| frees(lane, letting) && store.goes_unasked(&lane.names, lane.used))
}

/// What a download may take of what `store` holds (`room_freed`).
fn reclaimable(store: &crate::storage::Store, letting: &Letting) -> u64 {
    *MEASURED_CUT.lock().unwrap() = store.cut().unwrap_or(0);
    let room = store.room().ok();
    let may = |lane: &tensorfs::store::retention::RoomLane| frees(lane, letting) && store.goes_unasked(&lane.names, lane.used);
    *GOING.lock().unwrap() = room.as_ref().map(|room| room.going(may)).unwrap_or_default();
    room.map_or(0, |room| room_freed(store, &room, letting))
}

/// What of the checkpoint whose header is `sha256:<hex>` `manifest` may go for a download, as last measured.
pub(crate) fn going(manifest: &str) -> u64 {
    let header = manifest.trim_start_matches("sha256:");
    GOING.lock().unwrap().iter().find(|(keeps, _)| keeps.contains(header)).map_or(0, |(_, bytes)| *bytes)
}

/// What each model that may go for a download keeps, and the bytes it would free (`Room::going`).
static GOING: Mutex<Vec<(BTreeSet<String>, u64)>> = Mutex::new(vec![]);

static USAGE: Mutex<Option<Usage>> = Mutex::new(None);
/// The store's free bytes at the last measure.
static MEASURED_FREE: Mutex<Option<u64>> = Mutex::new(None);
/// What cut downloads had of the disk as `reclaimable` was last measured.
static MEASURED_CUT: Mutex<u64> = Mutex::new(0);
/// `held_models::changes` at the last measure.
static MEASURED_MODELS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The disk's free bytes moved this far from the last measure: what fills it is measured again.
const USAGE_MOVED: u64 = 64 << 20;
/// What is asked of the reclaim thread: a whole measure (or the first sweep), and how many asks for `reclaimable` alone came since
/// it last measured.
static ASKED: (Mutex<(bool, u32, u64)>, Condvar) = (Mutex::new((false, 0, 0)), Condvar::new());
/// How long the reclaim thread waits after an ask for `reclaimable` alone, so a busy executor's calls back to back are one measure.
pub(crate) const SETTLE: Duration = Duration::from_secs(1);

/// For tests: `usage` as it was measured last.
#[cfg(test)]
pub(crate) fn measured(usage: Usage) {
    *USAGE.lock().unwrap() = Some(usage);
}

/// The last measure of what fills the disk; none before the first.
pub(crate) fn usage() -> Option<Usage> {
    *USAGE.lock().unwrap()
}

/// The store's free bytes as a reader (`machine show`) sees them now: moved `USAGE_MOVED` from the last measure, what
/// fills the disk is measured again (`machine show` on a machine whose models landed since said what it held before them).
pub(crate) fn seen_free(free: u64) {
    if MEASURED_FREE.lock().unwrap().is_some_and(|measured| measured.abs_diff(free) >= USAGE_MOVED) {
        ask();
    }
}

/// The same for what cut downloads have, which a download may take: one that is cut moves no free bytes (cl-1762).
pub(crate) fn seen_cut(cut: u64) {
    if MEASURED_CUT.lock().unwrap().abs_diff(cut) >= USAGE_MOVED {
        ask_reclaimable();
    }
}

/// The environments' and the Runtime's bytes (`measure_usage`) as last measured, with the `ENVIRONMENTS_CHANGED` count they were
/// measured at: walked again only once an environment changed, or at a sweep (cl-1202: each ~43k-file environment, the uv cache
/// and the toolchain, walked again every 64 MB the disk moved, kept a core busy for a whole download).
static ENVIRONMENTS: Mutex<Option<(u64, u64, u64)>> = Mutex::new(None);
static ENVIRONMENTS_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// An environment was built, compiled, installed or swept, or a uv cache entry came or went: the next measure walks them again.
pub(crate) fn environments_changed() {
    ENVIRONMENTS_CHANGED.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    ask();
}

/// Wakes the reclaim thread for a whole measure (`wait_asked`).
pub(crate) fn ask() {
    ASKED.0.lock().unwrap_or_else(PoisonError::into_inner).0 = true;
    ASKED.1.notify_all();
}

/// Only what a download may take moved: an executor, or a construction of one, went idle or took a call (cl-1235, tfs-303). The
/// reclaim thread measures `reclaimable` again (`measure_reclaimable`), never the caller, which returns at once; asks while one is
/// measured, or within `SETTLE` of the first, are one measure.
pub(crate) fn ask_reclaimable() {
    let mut asked = ASKED.0.lock().unwrap_or_else(PoisonError::into_inner);
    asked.1 = asked.1.saturating_add(1);
    drop(asked);
    ASKED.1.notify_all();
}

/// What the reclaim thread was asked: a whole measure, and how many asks for `reclaimable` alone.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Asked {
    pub whole: bool,
    pub reclaimable: u32,
}

/// Wakes every thread waiting in [`wait_asked_or_stopped`] without altering pending ask counts
/// (used on shutdown and when artifact lease deadlines change so `reclaim_loop` recomputes its
/// sleep duration immediately).
pub(crate) fn wake_all() {
    let mut asked = ASKED.0.lock().unwrap_or_else(PoisonError::into_inner);
    asked.2 = asked.2.wrapping_add(1);
    drop(asked);
    ASKED.1.notify_all();
}

/// Waits until asked, woken via [`wake_all`], `stop` becomes `true`, or `most` passes (nothing
/// asked); forever with no `most`.
pub(crate) fn wait_asked_or_stopped(most: Option<Duration>, stop: &std::sync::atomic::AtomicBool) -> Asked {
    let asked = ASKED.0.lock().unwrap_or_else(PoisonError::into_inner);
    let gen_before = asked.2;
    let quiet = |asked: &mut (bool, u32, u64)| {
        !asked.0
            && asked.1 == 0
            && asked.2 == gen_before
            && !stop.load(std::sync::atomic::Ordering::Acquire)
    };
    let mut asked = match most {
        Some(most) => ASKED.1.wait_timeout_while(asked, most, quiet).unwrap_or_else(PoisonError::into_inner).0,
        None => ASKED.1.wait_while(asked, quiet).unwrap_or_else(PoisonError::into_inner),
    };
    if stop.load(std::sync::atomic::Ordering::Acquire) {
        return Asked::default();
    }
    let whole = std::mem::take(&mut asked.0);
    let reclaimable = std::mem::take(&mut asked.1);
    Asked { whole, reclaimable }
}

/// Whether the store's models are others than at the last measure, which counts from now: Status is told of them.
fn other_models() -> bool {
    let now = crate::held_models::changes();
    MEASURED_MODELS.swap(now, std::sync::atomic::Ordering::AcqRel) != now
}

/// Measures `reclaimable` alone, for `asks` asks (`ask_reclaimable`): what the store could free with `letting`, a read of the store's
/// holders and lanes (`Store::room`), none of the disk walks of `measure_usage`. False before the first whole measure.
pub(crate) fn measure_reclaimable(store: &crate::storage::Store, letting: &Letting, asks: u32) -> bool {
    if USAGE.lock().unwrap().is_none() {
        return false;
    }
    let began = std::time::Instant::now();
    let others = other_models();
    let (reclaimable, leaves) = (reclaimable(store, letting), store.models_leave());
    let mut kept = USAGE.lock().unwrap();
    let Some(usage) = kept.as_mut() else { return false };
    let before = std::mem::replace(&mut usage.reclaimable, reclaimable);
    usage.leaves = leaves;
    drop(kept);
    let took = began.elapsed().as_millis();
    if before != reclaimable {
        tracing::info!("disk: a download may take {} of models here (was {}), measured again for {asks} asks in {took} ms", size(reclaimable), size(before));
    } else {
        tracing::debug!("disk: a download may take {} of models here, unchanged, measured again for {asks} asks in {took} ms", size(reclaimable));
    }
    if before != reclaimable || others {
        crate::activity::status_changed();
    }
    true
}

pub(crate) fn make_room_via_writer(
    store: &crate::storage::Store,
    store_writer: Option<&crate::storage::SharedStoreWriter>,
    incoming: u64,
) -> tensorfs::store::Result<tensorfs::store::Collected> {
    match store_writer {
        Some(w) => {
            // Clone lightweight WriterHandle under a brief lock so full GC / budget walks run
            // outside `Mutex<StoreWriter>` and never stall Load/Invoke worker lease calls.
            let handle = w.lock().unwrap_or_else(PoisonError::into_inner).handle();
            handle.make_room(incoming)
        }
        None => store.make_room(incoming),
    }
}

/// Measures what fills the disk: the TensorFS store at `store` (via `StoreWriter`'s unified
/// `DiskBudget` when attached); the generations under `engine`; its runs' files; and reclaimable.
pub(crate) fn measure_usage(
    store: &crate::storage::Store,
    store_writer: Option<&crate::storage::SharedStoreWriter>,
    engine: &Path,
    letting: &Letting,
) {
    let others = other_models();
    let (leaves, budget) = (store.models_leave(), store.budget().unwrap_or(0));
    let (reclaimable, store) = (reclaimable(store, letting), store.root());
    let generations = engine.join("generations");
    let changed = ENVIRONMENTS_CHANGED.load(std::sync::atomic::Ordering::Acquire);
    let kept = (*ENVIRONMENTS.lock().unwrap()).filter(|(at, ..)| *at == changed).map(|(_, environments, runtime)| (environments, runtime));
    let (environments, runtime) = kept.unwrap_or_else(|| {
        let named = |e: &fs::DirEntry| !e.file_name().to_string_lossy().starts_with('.');
        let environments: u64 = fs::read_dir(&generations).into_iter().flatten().flatten().filter(named).map(|g| own(&g.path())).sum();
        let runtime = 0;
        // Kept at the count it began at: a change while it walked is walked again.
        *ENVIRONMENTS.lock().unwrap() = Some((changed, environments, runtime));
        (environments, runtime)
    });
    let free = measure(store).ok().map(|disk| disk.available);
    // Obtain a clonable WriterHandle under a brief lock and compute `disk_budget()` strictly
    // outside `Mutex<StoreWriter>` so Load/Invoke lease operations never stall behind blob walks.
    let budget_handle = store_writer.map(|w| w.lock().unwrap_or_else(PoisonError::into_inner).handle());
    let models = budget_handle
        .and_then(|h| h.disk_budget().ok())
        .map_or_else(|| du(store, &[]), |b| b.model_bytes.saturating_add(b.partial_bytes).saturating_add(b.derived_bytes));
    let usage = Usage { models, environments, runtime, runs: du(&engine.join("execution"), &[]), reclaimable, leaves, budget };
    let before = USAGE.lock().unwrap().replace(usage);
    *MEASURED_FREE.lock().unwrap() = free;
    if others || before.is_none_or(|before| (before.reclaimable, before.budget) != (reclaimable, budget)) {
        crate::activity::status_changed();
    }
}

/// The bytes only environment `dir` holds (`releasable`: neither its links into a uv cache nor
/// what it shares), measured once it settled (its bytecode compiled, `IDLE` after its last
/// change) and kept beside it in `.bytes`.
fn own(dir: &Path) -> u64 {
    let kept = dir.join(".bytes");
    if let Some(bytes) = fs::read_to_string(&kept).ok().and_then(|text| text.trim().parse().ok()) {
        return bytes;
    }
    let bytes = FileId::at(dir).ok().and_then(|id| releasable(dir, id.dev, &HashSet::new())).unwrap_or(0);
    if unused_for(modified(dir), IDLE) {
        let _ = fs::write(&kept, bytes.to_string());
    }
    bytes
}

/// Bytes allocated under `path` but `skip`, never through a link.
fn du(path: &Path, skip: &[PathBuf]) -> u64 {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return 0;
    };
    if metadata.file_type().is_symlink() || skip.iter().any(|s| s == path) {
        return 0;
    }
    let children = || fs::read_dir(path).into_iter().flatten().flatten();
    durable::allocated(&metadata) + if metadata.is_dir() { children().map(|e| du(&e.path(), skip)).sum() } else { 0 }
}

/// A refusal's account of the disk of a machine's `store`, as sentences that follow it: what fills it, and the disk a rental would
/// need to also hold `missing` bytes more (cl-1084: said plainly, no command to paste). On a person's own computer, what models
/// leave free there, and the two ways out (cl-1762).
pub(crate) fn advice(store: &crate::storage::Store, missing: u64) -> String {
    match (measure(store.root()), store.models_leave()) {
        (Err(_), _) => String::new(),
        (Ok(disk), 0) => fuller(&disk, missing),
        (Ok(disk), leaves) => match over_budget(store, missing, disk.available, leaves) {
            Some((_, detail)) => format!(" {detail}"),
            None => format!(" {}{WAYS}", room::Disk { free: disk.available, leaves, ..Default::default() }.left()),
        },
    }
}

/// Why a run's models, which need `missing` more bytes on the disk of `store`, don't come, and what can be done.
pub(crate) fn no_room(store: &crate::storage::Store, missing: u64) -> String {
    let free = measure(store.root()).map_or(0, |disk| disk.available);
    match store.models_leave() {
        0 => format!("This render's models ({}) don't fit in the {} free on this machine's disk.{}", size(missing), size(free), advice(store, missing)),
        leaves => {
            if let Some((why, detail)) = over_budget(store, missing, free, leaves) {
                return format!("{why} {detail}");
            }
            let (why, detail) = room::Disk { free, leaves, ..Default::default() }.lacks(&::api::room::models(missing), "this computer");
            format!("{why} {detail}{WAYS}")
        }
    }
}

/// The code of a run that ends as its person hasn't agreed to what it would download (`agreed`).
pub(crate) const UNAGREED: &str = "download_unagreed";

/// What of a run's models isn't here and no download has taken its room for yet.
#[derive(Default)]
pub(crate) struct Coming {
    /// Each object's name and the bytes of it still to come.
    pub objects: HashMap<String, u64>,
    /// What of them the disk has already, by downloads that were cut.
    pub cut: u64,
}

impl Coming {
    /// `absent`, but what of it downloads that go on have taken their room for (cl-1256).
    pub(crate) fn of<'a>(store: &crate::storage::Store, absent: impl IntoIterator<Item = &'a tensorfs::format::ObjectRef>) -> Self {
        let mut coming = Self::default();
        for object in absent {
            if coming.objects.contains_key(&object.sha256) {
                continue;
            }
            let (open, cut) = store.set_aside(object);
            coming.cut += cut;
            coming.objects.insert(object.sha256.clone(), object.length.saturating_sub(open + cut));
        }
        coming.objects.retain(|_, bytes| *bytes > 0);
        coming
    }

    /// What it takes of the disk, with what `cut` has of it.
    pub(crate) fn bytes(&self) -> u64 {
        self.objects.values().sum::<u64>() + self.cut
    }
}

/// What came to a person's own computer under each of their words (`Allowed::word`), or for a run that has its word alone; the last used
/// last. Only in memory: after a restart it counts anew.
#[derive(Default)]
pub(crate) struct Brought(Vec<Under>);

struct Under {
    word: String,
    /// The bytes that are here.
    landed: u64,
    /// Each object's name and bytes that may come.
    coming: HashMap<String, u64>,
}

impl Brought {
    /// More words than are in use at once on a person's own computer.
    const WORDS: usize = 64;

    fn under(&mut self, store: &crate::storage::Store, word: String) -> &mut Under {
        let mut under = match self.0.iter().position(|under| under.word == word) {
            Some(at) => self.0.remove(at),
            None => Under { word, landed: 0, coming: HashMap::new() },
        };
        let landed = &mut under.landed;
        under.coming.retain(|name, bytes| {
            let here = store.placed(&tensorfs::format::ObjectRef { sha256: name.clone(), length: *bytes });
            *landed += if here { *bytes } else { 0 };
            !here
        });
        if self.0.len() == Self::WORDS {
            self.0.remove(0);
        }
        self.0.push(under);
        self.0.last_mut().expect("it was just put there")
    }
}

/// Whether a person is asked before anything large is downloaded to their own computer (`share`): as long as they haven't said how much Cozy's
/// models may take there, or if that's less than Cozy needs (cl-1762).
pub(crate) fn asks_first(store: &crate::storage::Store) -> bool {
    store.models_leave() > 0 && store.budget().is_none_or(|within| within < room::ENOUGH)
}

/// Whether what's `coming` may come for run `run`. Where a person is asked first (`asks_first`), nothing large does that they haven't agreed to
/// (`RunSpec::downloads`, of the run that called it first, for all that comes under that word, each object once). Asked where the bytes would
/// begin to come, so it holds whoever sent the run and wherever they come from.
pub(crate) fn agreed(store: &crate::storage::Store, engine: &crate::execution::Engine, run: &str, coming: &Coming) -> Result<(), String> {
    if !asks_first(store) {
        return Ok(());
    }
    let invocation = |id: &str| engine.get(id).map(|record| record.invocation).unwrap_or_default();
    let mut root = (run.to_owned(), invocation(run));
    if !root.1.root.is_empty() {
        root = (root.1.root.clone(), invocation(&root.1.root));
    }
    let allowed = root.1.downloads;
    let needs = {
        let mut brought = engine.brought.lock().unwrap_or_else(PoisonError::into_inner);
        let under = brought.under(store, if allowed.word.is_empty() { root.0.clone() } else { allowed.word });
        let new: HashMap<_, _> = coming.objects.iter().filter(|(name, _)| !under.coming.contains_key(*name)).map(|(name, bytes)| (name.clone(), *bytes)).collect();
        let needs = under.coming.values().chain(new.values()).sum::<u64>();
        let all = under.landed + needs;
        // A hundredth more is what it read to say so.
        if new.is_empty() || all < room::LARGE || all <= allowed.bytes.saturating_add(allowed.bytes / 100) {
            under.coming.extend(new);
            return Ok(());
        }
        // Under a new word it brings what isn't here yet of all this.
        needs
    };
    let account = crate::journal::Account { needs, refused: true, unagreed: true, ..Default::default() };
    for id in [run, &root.0] {
        if let Err(error) = engine.needs(id, account) {
            crate::private_io::failed(engine, id, "what it would download", &error);
        }
    }
    let (free, take) = (measure(store.root()).map_or(0, |disk| disk.available), usage().map_or(0, |usage| usage.models));
    let clears = usage().map_or(0, |usage| usage.reclaimable);
    let asks = room::asks(needs, &[], take, free, clears, store.budget());
    let agree = match &asks.budget {
        _ if asks.short_bytes > 0 => room::ways(&asks),
        Some(budget) => format!("To agree: `{}`, and run it again.", room::sets(budget)),
        None => "A render asks you for that. For no more questions allow them 100 GB: `cozy config set machine.models_budget 100GB`.".to_owned(),
    };
    Err(format!("{UNAGREED}: {} {} {agree}", asks.line, asks.detail))
}

/// `room::over_budget` for `missing` more bytes on `store`'s disk, where its budget keeps them out and the disk wouldn't, with what can be
/// done.
fn over_budget(store: &crate::storage::Store, missing: u64, free: u64, leaves: u64) -> Option<(String, String)> {
    let budget = store.budget().filter(|_| leaves > room::KEPT_FREE && free >= room::KEPT_FREE + missing)?;
    let take = (budget + leaves).saturating_sub(free);
    let (why, detail) = room::over_budget("This", missing, (take + missing).saturating_sub(budget), budget, take, free);
    let raise = room::sets(&room::budget(take + missing, 0, free, take));
    Some((why, format!("{detail} Let them use more with `{raise}`, remove models you don't need, or run it on a rental.")))
}

/// The same for a rental's.
fn fuller(disk: &Disk, missing: u64) -> String {
    let held = usage().map_or(String::new(), |u| {
        format!("{} of models, {} of package environments and {} of Runtime; ", size(u.models), size(u.environments), size(u.runtime))
    });
    let gb = (disk.capacity.saturating_sub(disk.available) + missing + disk.reserve()).div_ceil(10_000_000_000) * 10;
    format!(
        " The disk holds {held}{} of {} is free. Uninstall packages you don't need, or {RENT}{gb}GB disk.",
        size(disk.available), size(disk.capacity)
    )
}

/// Why a run's file of `length` bytes has no room on the disk under `store` (`Store::takes`): its `project`'s, or this machine's.
pub(crate) fn no_room_for_file(store: &Path, length: u64, project: bool) -> String {
    let disk = if project { None } else { measure(store).ok() };
    if let Some(disk) = disk {
        return format!("This machine's disk doesn't have room for this {} file.{}", size(length), fuller(&disk, length));
    }
    let Ok((free, leaves)) = tensorfs::store::room_for_files(store) else { return "Waiting for disk space: this project's disk is full.".to_owned() };
    format!(
        "Waiting for disk space: {} is free on this project's disk, and Cozy leaves {} free. Free {} more for this run's files, or move the \
         project to a bigger disk.",
        room::bytes(free), room::bytes(leaves), room::bytes((leaves + length.max(1)).saturating_sub(free).max(1))
    )
}

/// The same if the disk of the project in use is full.
pub(crate) fn project_disk_full() -> Option<String> {
    let project = crate::private_io::current()?.view_root;
    let (free, leaves) = tensorfs::store::room_for_files(&project).ok()?;
    (free <= leaves).then(|| no_room_for_file(&project, 0, true))
}

/// How long a model wasn't used, as a person says it: days from two on, else hours and minutes.
pub(crate) fn unused(idle: Duration) -> String {
    match idle.as_secs() / 86_400 {
        0 | 1 => api::calcifer::clock(idle.as_millis() as i64),
        days => format!("{days} days"),
    }
}

/// How `advice` names the disk to rent: a refusal that says it already has its advice (`advised`).
const RENT: &str = "rent a machine with a ";
const ELSEWHERE: &str = "run it on a rental";
/// What a person can do on their own computer (cl-1762).
const WAYS: &str = " Remove models you don't need, free other space, or run it on a rental.";

/// `why`, with `advice` after it unless it has it. Where models leave more free than other files do, that is why.
pub(crate) fn advised(why: &str, store: &crate::storage::Store, missing: u64) -> String {
    match why.contains(RENT) || why.contains(ELSEWHERE) {
        true => why.to_owned(),
        false if store.models_leave() > 0 => format!("This computer has no more room for models.{}", advice(store, missing)),
        false => format!("{why}{}", advice(store, missing)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{atomic::AtomicBool, Arc};

    #[test]
    fn wake_all_breaks_wait_asked_or_stopped_out_of_long_sleep() {
        let stop = Arc::new(AtomicBool::new(false));
        let sent_at: Arc<Mutex<Option<std::time::Instant>>> = Arc::new(Mutex::new(None));
        let sent_at_bg = sent_at.clone();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            *sent_at_bg.lock().unwrap() = Some(std::time::Instant::now());
            wake_all();
        });
        let started = std::time::Instant::now();
        let _ = wait_asked_or_stopped(Some(Duration::from_secs(60)), &stop);
        let woken_at = std::time::Instant::now();
        let elapsed = woken_at.saturating_duration_since(started);
        handle.join().unwrap();
        assert!(
            elapsed < Duration::from_secs(1),
            "wake_all must wake wait_asked_or_stopped immediately (took {elapsed:?})"
        );
        let sent = *sent_at.lock().unwrap();
        if let Some(sent) = sent {
            let wake_latency = woken_at.saturating_duration_since(sent);
            assert!(
                wake_latency < Duration::from_millis(250),
                "wake_all latency too high: {wake_latency:?}"
            );
        }
    }

    #[test]
    fn sweep_and_budget_respect_reconciling_without_acquiring_store_writer_mutex() {
        let dir = tempfile::tempdir().unwrap();
        let (writer, store) = crate::storage::open_writer(&dir.path().join("store"), false, None).unwrap();
        let engine_dir = dir.path().join("engine");
        let generations = engine_dir.join("generations");
        let engine = Engine::open(&engine_dir.join("execution"), Arc::clone(&store)).unwrap();
        let catalog = Catalog::new(&generations).unwrap();
        let bound = HashSet::new();

        // Seed an orphan staging spool to prove `reclaim::sweep` obeys `Reconciling -> Active`.
        let orphan_spool = engine.run_data_root().join("staging").join("orphan-run-spool");
        fs::create_dir_all(&orphan_spool).unwrap();
        fs::write(orphan_spool.join("part.bin"), vec![0xABu8; 4096]).unwrap();

        let disk = || Ok(Disk { capacity: 100 << 30, available: 50 << 30, inodes: 0, available_inodes: 0 });

        // 1. While Reconciling AND `Mutex<StoreWriter>` is held by the caller, `reclaim::sweep`
        //    must neither deadlock nor sweep the orphan staging spool.
        {
            let _held = writer.lock().unwrap();
            assert!(store.is_reconciling());
            let swept = sweep(&Caches {
                engine: &engine,
                catalog: &catalog,
                bound: &bound,
                kernels: None,
                memo: None,
                disk: &disk,
            })
            .unwrap();
            assert!(swept.is_empty(), "sweep must skip orphan staging while reconciling: {swept}");
            assert!(orphan_spool.exists(), "orphan staging spool must remain while reconciling");
        }

        // 2. Complete reconciliation -> Active. Re-lock `Mutex<StoreWriter>` continuously;
        //    `reclaim::sweep` must still complete lock-free and now sweep the orphan staging spool,
        //    while `WriterHandle::disk_budget()` and `WriterHandle::make_room()` also run without
        //    touching `Mutex<StoreWriter>`.
        let budget_handle = {
            let mut w = writer.lock().unwrap();
            w.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
            w.handle()
        };
        {
            let _held = writer.lock().unwrap();
            assert!(!store.is_reconciling());
            let swept = sweep(&Caches {
                engine: &engine,
                catalog: &catalog,
                bound: &bound,
                kernels: None,
                memo: None,
                disk: &disk,
            })
            .unwrap();
            assert!(!orphan_spool.exists(), "orphan staging spool must be swept once Active");
            assert!(!swept.is_empty());
            let _budget = budget_handle.disk_budget().unwrap();
            let _collected = budget_handle.make_room(0).unwrap();
        }
    }
}
