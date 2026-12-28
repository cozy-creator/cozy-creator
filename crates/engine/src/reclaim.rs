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
    collections::{BTreeMap, BTreeSet, HashSet},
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

/// What models leave free on a person's own computer (cl-1762, Paul 2026-12-26: "we should avoid downloading or installing
/// anything if the user has less than, say, 50GBs of free disc space on their hard drive"). A rental keeps only the reserve.
pub(crate) const OWN_COMPUTER: u64 = 50_000_000_000;

/// A model no run read for this long goes by itself there when another needs the room.
const OLD: Duration = Duration::from_secs(14 * 24 * 60 * 60);

/// The models of a person's own computer's store share its disk with all that's theirs. A rental's disk is there for them. Whoever opens
/// that store says so to it, Calcifer too while no engine runs.
pub fn share(store: &crate::storage::Store) {
    store.share_disk(OWN_COMPUTER, OLD, stays);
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

/// Whether a download may take `lane`: every process holding it is an idle executor `ended` for the room, or an executor, idle or
/// busy, holding it only for constructions no call of its runs on, each `released` (tfs-303); never one a queued or running job
/// holds. The one rule (cl-1235) for Status's `reclaimable`, which the quote weighs a call's weights against, and `room_for`: a call
/// the quote sends is one the machine makes room for.
pub(crate) fn frees(lane: &tensorfs::store::retention::RoomLane, letting: &Letting) -> bool {
    lane.holders.iter().all(|pid| letting.ended.contains(pid) || letting.loaded.get(pid).is_some_and(|models| {
        let mut held = models.idle.iter().filter(|(_, headers)| headers.iter().any(|h| lane.keeps(h))).peekable();
        !models.live.iter().any(|h| lane.keeps(h)) && held.peek().is_some() && held.all(|(c, _)| letting.released.contains(&(*pid, c.clone())))
    }))
}

/// What the store could free for a download (`frees`).
pub(crate) fn room_freed(room: &tensorfs::store::retention::Room, letting: &Letting) -> u64 {
    room.freed(|lane| frees(lane, letting))
}

/// What a download may take of what `store` holds: the models it could free (`frees`) with what nothing keeps; on a person's own
/// computer only those that go unasked, and that no process holds (`Store::make_room_for_model`, cl-1762).
fn reclaimable(store: &crate::storage::Store, letting: &Letting) -> u64 {
    *MEASURED_CUT.lock().unwrap() = store.cut().unwrap_or(0);
    let Ok(room) = store.room() else { return 0 };
    match store.models_leave() {
        0 => room_freed(&room, letting),
        _ => room.freed(|lane| lane.holders.is_empty() && store.goes_unasked(&lane.names, lane.used)),
    }
}

static USAGE: Mutex<Option<Usage>> = Mutex::new(None);
/// The store's free bytes at the last measure.
static MEASURED_FREE: Mutex<Option<u64>> = Mutex::new(None);
/// What cut downloads had of the disk as `reclaimable` was last measured.
static MEASURED_CUT: Mutex<u64> = Mutex::new(0);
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

/// Measures `reclaimable` alone, for `asks` asks (`ask_reclaimable`): what the store could free with `letting`, a read of the store's
/// holders and lanes (`Store::room`), none of the disk walks of `measure_usage`. False before the first whole measure.
pub(crate) fn measure_reclaimable(store: &crate::storage::Store, letting: &Letting, asks: u32) -> bool {
    if USAGE.lock().unwrap().is_none() {
        return false;
    }
    let began = std::time::Instant::now();
    let reclaimable = reclaimable(store, letting);
    let mut kept = USAGE.lock().unwrap();
    let Some(usage) = kept.as_mut() else { return false };
    let before = std::mem::replace(&mut usage.reclaimable, reclaimable);
    drop(kept);
    let took = began.elapsed().as_millis();
    if before != reclaimable {
        tracing::info!("disk: a download may take {} of models here (was {}), measured again for {asks} asks in {took} ms", size(reclaimable), size(before));
        crate::activity::status_changed();
    } else {
        tracing::debug!("disk: a download may take {} of models here, unchanged, measured again for {asks} asks in {took} ms", size(reclaimable));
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
    let usage = Usage { models, environments, runtime, runs: du(&engine.join("execution"), &[]), reclaimable };
    let before = USAGE.lock().unwrap().replace(usage);
    *MEASURED_FREE.lock().unwrap() = free;
    if before.is_none_or(|before| before.reclaimable != reclaimable) {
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
        (Ok(disk), leaves) => format!(" {}{WAYS}", room::Disk { free: disk.available, leaves, ..Default::default() }.left()),
    }
}

/// Why a run's models, which need `missing` more bytes on the disk of `store`, don't come, and what can be done.
pub(crate) fn no_room(store: &crate::storage::Store, missing: u64) -> String {
    let free = measure(store.root()).map_or(0, |disk| disk.available);
    match store.models_leave() {
        0 => format!("This render's models ({}) don't fit in the {} free on this machine's disk.{}", size(missing), size(free), advice(store, missing)),
        leaves => {
            let (why, detail) = room::Disk { free, leaves, ..Default::default() }.lacks(&::api::room::models(missing), "this computer");
            format!("{why} {detail}{WAYS}")
        }
    }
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
