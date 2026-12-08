//! The machine's caches manage themselves, with no purge verb. Each expires a TTL after its
//! last use. A disk is low when no more than its reserve is free (`Disk`). The TensorFS store
//! evicts on its own: orphans, then idle model lanes, least recently used first.
//! On a low disk a sweep drops, least recently used first until it is not low: uv cache
//! entries no environment links, settled logs, memoized stages, update downloads, unused
//! generations (then the uv entries only they linked), compiled kernels, only when they alone
//! lift it, and last, once the store evicted what it may, a run's held outputs (`Objects::make_room`). Garbage goes every sweep once
//! idle: a run's result copies once nothing reads them, a generation
//! whose build failed, an editable environment no generation names, a Runtime pair neither
//! selected nor kept to roll back to, an unbound environment on a PyTorch base no longer active,
//! then that base once no environment links it. Only bytes an unlink frees on the measured filesystem count:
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
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ffi::OsString,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    sync::{Condvar, Mutex, PoisonError},
    time::{Duration, SystemTime},
};
use platform::durable::{self, FileId};

pub(crate) const TTL: Duration = Duration::from_secs(7 * 24 * 60 * 60);
/// Installed or used within one sweep period counts as in use, even on a low disk: an
/// install is never evicted between its creation and its first run or binding.
pub(crate) const IDLE: Duration = Duration::from_secs(10 * 60);

/// 1/50 of the filesystem, at least 1 GiB and at most 10 GiB.
const RESERVE_BYTES: (u64, u64) = (1 << 30, 10 << 30);
const RESERVE_DIVISOR: u64 = 50;
const RESERVE_INODES: u64 = 32;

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

/// What one sweep removed: entries and bytes by kind, and the package environments by name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Swept {
    kinds: BTreeMap<Kind, (usize, u64)>,
    environments: Vec<String>,
}

impl Swept {
    pub(crate) fn is_empty(&self) -> bool {
        self.kinds.is_empty()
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
        write!(f, "{}", kinds.join(", "))?;
        match self.environments.is_empty() {
            true => Ok(()),
            false => write!(f, " (environments: {})", self.environments.join(", ")),
        }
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
    /// The uv cache the machine manages (`Publisher::uv_cache`), and where the environments
    /// that may link it are: generations, editable environments, the toolchain.
    pub uv_cache: Option<&'a Path>,
    pub environments: &'a [PathBuf],
    /// Where the machine's PyTorch layer comes from: a machine's own bases go once unused.
    pub torch: Option<&'a crate::published::layer::Torch>,
    /// The filesystem the machine's state is on (`measure`; a test's own).
    pub disk: &'a dyn Fn() -> io::Result<Disk>,
}

/// What a sweep drops, in a low disk's order: plan entries from `Result` to `Kernel`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Kind {
    Staging,
    Object,
    UvCache,
    Editable,
    Pair,
    Torch,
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
            Kind::UvCache => "uv cache entries",
            Kind::Result => "result copies",
            Kind::Log => "logs",
            Kind::Memo => "memoized stages",
            Kind::Editable => "editable environments no generation names",
            Kind::Pair => "Runtime pairs no longer selected",
            Kind::Torch => "PyTorch bases no longer used",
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
pub(crate) fn remove_generation(generations: &Path, identity: &str) -> io::Result<Option<u64>> {
    let path = generations.join(identity);
    let Ok(filesystem) = FileId::at(&path).map(|id| id.dev) else {
        return Ok(Some(0));
    };
    let bytes = releasable(&path, filesystem, &open_files()).unwrap_or(0);
    let label = label(&path);
    let mut entry = Entry { kind: Kind::Generation, path, used: SystemTime::now(), hold: None, guard: None };
    let removed = entry.remove()?;
    if removed {
        tracing::info!("removed package environment {label}: {}", size(bytes));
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

/// Kernel entries of every namespace no live process holds, each with its namespace's lock:
/// one compiled kernel (a `triton` or `flash-attn4` entry) or one generation's torch kernels.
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
            match child.file_name().to_str() {
                Some("triton" | "flash-attn4") => entries.extend(
                    fs::read_dir(child.path())
                        .into_iter()
                        .flatten()
                        .flatten()
                        .map(|e| (e.path(), guard.clone())),
                ),
                _ => entries.push((child.path(), guard.clone())),
            }
        }
    }
    entries
}

/// The uv cache's unpacked wheels (`archive-v0/<id>`) no environment links, each removed once its
/// last link went since the previous pass (an environment or PyTorch base dropped takes what only
/// it used), else past the TTL since it was last linked or let go (its newest ctime), or on a low
/// disk least recently used first until it is not. Environments hard-link a machine cache's files and
/// symlink an image's seeded one (so overlayfs never copies its payload): an entry with a file
/// linked twice (a hard-linked environment's, the image's own interpreter's) or one an
/// environment under `environments` symlinks stays. uv takes the cache's `.lock` shared for
/// each command and the publisher for a whole environment build; the pass holds it exclusively
/// throughout, and is skipped while either holds it. An entry removed with its pointers is a
/// cache miss to uv, which unpacks the wheel again. Nothing is removed unless every environment
/// could be read (`sites`): an entry a scan missed would be deleted from under its environment.
fn uv_pass(cache: &Path, environments: &[PathBuf], disk: &dyn Fn() -> io::Result<Disk>, swept: &mut Swept) -> io::Result<()> {
    let lock = File::options().write(true).open(cache.join(".lock"));
    let Some(_held) = lock.ok().filter(|lock| lock.try_lock().is_ok()) else {
        return Ok(());
    };
    let archives = cache.join("archive-v0");
    let mut linked = HashSet::new();
    if let Err(error) = environments.iter().try_for_each(|root| symlinked(root, &archives, &mut linked)) {
        tracing::warn!("reclaim keeps the whole uv cache: its environments could not all be read: {error}");
        return Ok(());
    }
    // ctime is the kernel's coarse clock: a second's margin.
    static PASSED: Mutex<Option<SystemTime>> = Mutex::new(None);
    let since = PASSED.lock().unwrap_or_else(std::sync::PoisonError::into_inner).replace(SystemTime::now());
    let since = since.map(|at| at - Duration::from_secs(1));
    let mut pointers = HashMap::new();
    for bucket in fs::read_dir(cache).into_iter().flatten().flatten() {
        if bucket.file_name() != "archive-v0" {
            uv_pointers(&bucket.path(), &mut pointers);
        }
    }
    let unlinked = fs::read_dir(&archives).into_iter().flatten().flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()) && !linked.contains(&entry.file_name()));
    let mut entries: Vec<(SystemTime, PathBuf, Vec<PathBuf>)> = unlinked
        .filter_map(|entry| Some((unlinked_since(&entry.path())?, entry.path(), pointers.remove(&entry.file_name()).unwrap_or_default())))
        .collect();
    entries.sort();
    let filesystem = FileId::at(cache)?.dev;
    for (used, path, pointers) in entries {
        let dropped = since.is_some_and(|since| used >= since);
        if !dropped && !unused_for(used, TTL) && disk()?.short().is_none() {
            continue;
        }
        let bytes = releasable(&path, filesystem, &HashSet::new()).unwrap_or(0);
        for pointer in &pointers {
            remove_pointer(pointer);
        }
        if remove(&path) {
            swept.add(Kind::UvCache, 1, bytes);
        }
    }
    Ok(())
}

/// The site directories of every environment under `dir`, however deep and never through a link: a
/// venv's (`pyvenv.cfg`), not looked into further, or an install target's (the toolchain's), any
/// directory holding a `.dist-info`. A directory already gone has none. Anything else unreadable is an
/// error, since a caller can then not say that nothing links a thing, and keeps it.
fn sites(dir: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    if dir.join("pyvenv.cfg").is_file() {
        let site = platform::paths::venv_site_packages(dir);
        found.push(site.ok_or_else(|| io::Error::other(format!("{} has no site-packages", dir.display())))?);
        return Ok(());
    }
    let entries = match fs::read_dir(dir) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        entries => entries?,
    };
    let mut target = false;
    for entry in entries {
        let entry = entry?;
        if entry.file_name().to_string_lossy().ends_with(".dist-info") {
            target = true;
        } else if entry.file_type()?.is_dir() {
            sites(&entry.path(), found)?;
        }
    }
    if target {
        found.push(dir.to_path_buf());
    }
    Ok(())
}

/// The uv archives (`archive-v0/<id>` under `archives`) the environments under `dir` link by
/// symlink, each installed distribution by its `METADATA`.
fn symlinked(dir: &Path, archives: &Path, found: &mut HashSet<OsString>) -> io::Result<()> {
    let mut all = vec![];
    sites(dir, &mut all)?;
    for site in all {
        for entry in fs::read_dir(site)? {
            let entry = entry?;
            if !entry.file_name().to_string_lossy().ends_with(".dist-info") {
                continue;
            }
            match fs::read_link(entry.path().join("METADATA")) {
                Ok(target) => found.extend(target.strip_prefix(archives).ok().and_then(|rest| rest.iter().next()).map(OsString::from)),
                // None, or a copied or hard-linked one: it links nothing here.
                Err(error) if matches!(error.kind(), io::ErrorKind::NotFound | io::ErrorKind::InvalidInput) => {}
                Err(error) => return Err(error),
            }
        }
    }
    Ok(())
}

/// Whether an environment under `dir` links into `base`: a site's entry pointing there.
fn links_into(dir: &Path, base: &Path) -> io::Result<bool> {
    let mut all = vec![];
    sites(dir, &mut all)?;
    for site in all {
        for entry in fs::read_dir(site)? {
            if fs::read_link(entry?.path()).is_ok_and(|target| target.starts_with(base)) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// uv's pointers under `dir` to an unpacked wheel in `archive-v0`, by the archive's name: a
/// symlink, or where uv makes none (Windows) a file whose whole text is `archive-v0/<id>`. Each
/// has sidecars beside it (`<pointer>.rev`, `.http`, `.msgpack`).
fn uv_pointers(dir: &Path, found: &mut HashMap<std::ffi::OsString, Vec<PathBuf>>) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            uv_pointers(&entry.path(), found);
            continue;
        }
        let target = if kind.is_symlink() {
            fs::read_link(entry.path()).ok()
        } else {
            entry
                .metadata()
                .is_ok_and(|m| m.len() < 256)
                .then(|| fs::read_to_string(entry.path()).ok())
                .flatten()
                .map(|text| PathBuf::from(text.trim()))
        };
        let archive = target
            .as_deref()
            .filter(|t| t.parent().and_then(Path::file_name) == Some("archive-v0".as_ref()));
        if let Some(name) = archive.and_then(Path::file_name) {
            found.entry(name.to_owned()).or_default().push(entry.path());
        }
    }
}

/// A uv pointer and its sidecars, before the entry it names: never a pointer to nothing.
fn remove_pointer(pointer: &Path) {
    let (Some(dir), Some(name)) = (pointer.parent(), pointer.file_name()) else {
        return;
    };
    let sidecar = format!("{}.", name.to_string_lossy());
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        if entry.file_name().to_string_lossy().starts_with(&sidecar) {
            remove(&entry.path());
        }
    }
    remove(pointer);
}

/// The newest ctime under `path` (a link or unlink changes it), or None while a file under it
/// has another link, or cannot be read.
fn unlinked_since(path: &Path) -> Option<SystemTime> {
    let metadata = fs::symlink_metadata(path).ok()?;
    let changed = durable::changed(path).ok()?;
    if metadata.is_dir() {
        let children = fs::read_dir(path).ok()?.flatten();
        children
            .map(|entry| unlinked_since(&entry.path()))
            .try_fold(changed, |newest, child| Some(newest.max(child?)))
    } else if metadata.is_file() && durable::links(path).ok()? > 1 {
        None
    } else {
        Some(changed)
    }
}

/// TTL always; on a low disk, least recently used first until it is not (`Kind`'s order).
pub(crate) fn sweep(caches: &Caches) -> io::Result<Swept> {
    // One at a time: the reclaim thread's and a store admit's (`Service::reclaim_for`).
    static SWEEPING: Mutex<()> = Mutex::new(());
    let _one = SWEEPING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut swept = Swept::default();
    let engine = caches.engine;
    let root = &engine.root;
    let filesystem = FileId::at(root)?.dev;
    let open = open_files();
    // Spools of settled or unknown runs are leftovers of a crash, never needed again.
    for entry in fs::read_dir(root.join("staging"))?.flatten() {
        let id = entry.file_name().to_string_lossy().into_owned();
        let settled = match engine.get(&id) {
            Ok(record) => record.state.terminal(),
            Err(error) => error.kind() == io::ErrorKind::NotFound,
        };
        let bytes = releasable(&entry.path(), filesystem, &open).unwrap_or(0);
        if settled && remove(&entry.path()) {
            swept.add(Kind::Staging, 1, bytes);
        }
    }
    // Garbage first: uv entries no environment links.
    let uv = |swept: &mut Swept| caches.uv_cache.map_or(Ok(()), |cache| uv_pass(cache, caches.environments, caches.disk, swept));
    uv(&mut swept)?;
    let mut entries = vec![];
    let mut add = |kind, path: PathBuf, used, guard| entries.push(Entry { kind, path, used, hold: None, guard });
    // Result copies, once what they were kept for has them; until then they are durable outputs.
    for entry in fs::read_dir(root.join("results"))?.flatten() {
        let id = entry.file_name().to_string_lossy().into_owned();
        if engine.result_copies_spent(&id).unwrap_or(false) {
            let bytes = releasable(&entry.path(), filesystem, &open).unwrap_or(0);
            if remove(&entry.path()) {
                swept.add(Kind::Result, 1, bytes);
            }
        }
    }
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
    // record, its build lock free), an editable environment no generation names, a Runtime pair
    // neither selected nor kept to roll back to.
    let mut garbage = |kind, path: &Path, used| {
        let bytes = releasable(path, filesystem, &open).unwrap_or(0);
        if unused_for(used, IDLE) && remove(path) {
            swept.add(kind, 1, bytes);
        }
    };
    let generations = caches.catalog.root();
    let engine_dir = generations.parent().unwrap_or(generations);
    let mut named = HashSet::new();
    // A machine's own PyTorch bases other than the active one: an unbound environment on one is
    // never used again, so it goes once idle, and the base once no environment links it.
    let inactive: Vec<(PathBuf, String)> = match caches.torch {
        Some(torch @ crate::published::layer::Torch::Own { engine, .. }) => {
            let active = torch.base();
            crate::published::layer::bases(engine).into_iter().filter(|(base, _)| Some(base) != active.as_ref()).collect()
        }
        _ => vec![],
    };
    let mut stale = vec![];
    // Generations unbound by any installation, unfinished run or configured package: a
    // resolve touches `.hold`, and a holder's shared lock on it refuses collection.
    for entry in fs::read_dir(generations)?.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        named.extend(fs::read_link(entry.path().join("env")).ok().and_then(|env| durable::canonical(&env).ok()));
        if name.starts_with(".collect-") {
            remove(&entry.path()); // an interrupted collection
        } else if name.len() == 32
            && name.bytes().all(|b| b.is_ascii_hexdigit())
            && !caches.bound.contains(&name)
        {
            if entry.path().join("generation.json").is_file() {
                let used = modified(&entry.path().join(".hold"));
                // Not known to be on one, it is not stale.
                let on_inactive = inactive.iter().any(|(base, _)| links_into(&entry.path().join("env"), base).unwrap_or(false));
                match on_inactive && unused_for(used, IDLE) {
                    true => stale.push(Entry { kind: Kind::Generation, path: entry.path(), used, hold: None, guard: None }),
                    false => add(Kind::Generation, entry.path(), used, None),
                }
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
    let homes = fs::read_dir(engine_dir.join("editable")).into_iter().flatten().flatten();
    let homes = homes.flat_map(|actor| fs::read_dir(actor.path()).into_iter().flatten().flatten());
    for env in homes.flat_map(|home| fs::read_dir(home.path()).into_iter().flatten().flatten()) {
        let unnamed = durable::canonical(&env.path()).is_ok_and(|path| !named.contains(&path));
        // Projects' own generations name these too, and a closed project's are unseen here: one unnamed here goes
        // as a generation does, past its TTL or least recently installed on a low disk (cl-984).
        if env.file_name().to_string_lossy().starts_with("env-") && unnamed {
            add(Kind::Editable, env.path(), modified(&env.path()), None);
        }
    }
    let kept = crate::machine::update::kept_pairs(engine_dir);
    for pair in fs::read_dir(engine_dir.join("sdk")).into_iter().flatten().flatten() {
        let name = pair.file_name();
        if name.to_string_lossy().starts_with("candidate-") && !kept.iter().any(|k| k.file_name() == Some(&name)) {
            // A pair being staged is written to throughout.
            garbage(Kind::Pair, &pair.path(), last_use(&pair.path()));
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
        let label = (entry.kind == Kind::Generation).then(|| label(&entry.path));
        if entry.remove()? {
            swept.add(entry.kind, 1, bytes);
            swept.environments.extend(label);
        }
        Ok(())
    };
    for mut entry in stale {
        discard(&mut entry, &mut swept)?;
    }
    for (base, version) in inactive {
        match caches.environments.iter().try_fold(false, |used, root| Ok::<_, io::Error>(used || links_into(root, &base)?)) {
            Ok(false) => {}
            Ok(true) => continue,
            Err(error) => {
                tracing::warn!("reclaim keeps PyTorch {version}: its environments could not all be read: {error}");
                continue;
            }
        }
        let bytes = releasable(&base, filesystem, &open).unwrap_or(0);
        if remove(&base) {
            tracing::info!("removed PyTorch {version} ({}): not this machine's PyTorch, and no environment uses it", size(bytes));
            swept.add(Kind::Torch, 1, bytes);
        }
    }
    let mut kept = vec![];
    for mut entry in entries {
        match unused_for(entry.used, TTL) {
            true => discard(&mut entry, &mut swept)?,
            false => kept.push(entry),
        }
    }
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
    // The uv entries only the environments and bases just dropped linked.
    if !swept.is_empty() {
        uv(&mut swept)?;
    }
    Ok(swept)
}

/// A generation as people name it: its record's package and version, else its identity.
fn label(generation: &Path) -> String {
    let record: Option<serde_json::Value> = fs::read(generation.join("generation.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
    let name = generation.file_name().unwrap_or_default().to_string_lossy();
    match record.as_ref().and_then(|r| Some((r["package"].as_str()?, r["version"].as_str()?))) {
        Some((package, version)) => format!("{package} {version}"),
        None => name.into_owned(),
    }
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

static USAGE: Mutex<Option<Usage>> = Mutex::new(None);
/// The store's free bytes at the last measure.
static MEASURED_FREE: Mutex<Option<u64>> = Mutex::new(None);
/// The disk's free bytes moved this far from the last measure: what fills it is measured again.
const USAGE_MOVED: u64 = 64 << 20;
/// What is asked of the reclaim thread: a whole measure (or the first sweep), and how many asks for `reclaimable` alone came since
/// it last measured.
static ASKED: (Mutex<(bool, u32)>, Condvar) = (Mutex::new((false, 0)), Condvar::new());
/// How long the reclaim thread waits after an ask for `reclaimable` alone, so a busy executor's calls back to back are one measure.
pub(crate) const SETTLE: Duration = Duration::from_secs(1);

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
/// (used on shutdown so per-service stop flags are observed even when multiple services coexist).
pub(crate) fn wake_all() {
    let _asked = ASKED.0.lock().unwrap_or_else(PoisonError::into_inner);
    ASKED.1.notify_all();
}

/// Waits until asked, `stop` becomes `true`, or `most` passes (nothing asked); forever with no `most`.
pub(crate) fn wait_asked_or_stopped(most: Option<Duration>, stop: &std::sync::atomic::AtomicBool) -> Asked {
    let asked = ASKED.0.lock().unwrap_or_else(PoisonError::into_inner);
    let quiet = |asked: &mut (bool, u32)| {
        !asked.0 && asked.1 == 0 && !stop.load(std::sync::atomic::Ordering::Acquire)
    };
    let mut asked = match most {
        Some(most) => ASKED.1.wait_timeout_while(asked, most, quiet).unwrap_or_else(PoisonError::into_inner).0,
        None => ASKED.1.wait_while(asked, quiet).unwrap_or_else(PoisonError::into_inner),
    };
    if stop.load(std::sync::atomic::Ordering::Acquire) {
        return Asked::default();
    }
    let (whole, reclaimable) = std::mem::take(&mut *asked);
    Asked { whole, reclaimable }
}

/// Measures `reclaimable` alone, for `asks` asks (`ask_reclaimable`): what the store could free with `letting`, a read of the store's
/// holders and lanes (`Store::room`), none of the disk walks of `measure_usage`. False before the first whole measure.
pub(crate) fn measure_reclaimable(store: &crate::storage::Store, letting: &Letting, asks: u32) -> bool {
    if USAGE.lock().unwrap().is_none() {
        return false;
    }
    let began = std::time::Instant::now();
    let reclaimable = store.room().map_or(0, |room| room_freed(&room, letting));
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

/// Measures what fills the disk: the TensorFS store at `store`; the package environments under
/// `engine` (generations, editable ones: their own files, `own`) and the entries this machine
/// added to `uv_cache` that no environment hard-links; its runs' files (inputs and outputs); the rest of
/// `engine` (the Runtime pair, kernels, the toolchain, Pythons). And what the store could free with `letting` (`frees`), which
/// placement weighs a call's weights against (cl-1175): Status is told when that moved.
pub(crate) fn measure_usage(store: &crate::storage::Store, engine: &Path, uv_cache: Option<&Path>, letting: &Letting) {
    let (reclaimable, store) = (store.room().map_or(0, |room| room_freed(&room, letting)), store.root());
    let generations = engine.join("generations");
    let editable = engine.join("editable");
    let skip: Vec<PathBuf> = [generations.clone(), editable.clone(), engine.join("execution")].into_iter().chain(uv_cache.map(Path::to_path_buf)).collect();
    let changed = ENVIRONMENTS_CHANGED.load(std::sync::atomic::Ordering::Acquire);
    let kept = (*ENVIRONMENTS.lock().unwrap()).filter(|(at, ..)| *at == changed).map(|(_, environments, runtime)| (environments, runtime));
    let (environments, runtime) = kept.unwrap_or_else(|| {
        let named = |e: &fs::DirEntry| !e.file_name().to_string_lossy().starts_with('.');
        let mut environments: u64 = fs::read_dir(&generations).into_iter().flatten().flatten().filter(named).map(|g| own(&g.path())).sum();
        let homes = fs::read_dir(&editable).into_iter().flatten().flatten().flat_map(|a| fs::read_dir(a.path()).into_iter().flatten().flatten());
        let envs = homes.flat_map(|home| fs::read_dir(home.path()).into_iter().flatten().flatten()).filter(|e| e.file_name().to_string_lossy().starts_with("env-"));
        environments += envs.map(|env| own(&env.path())).sum::<u64>();
        let added = uv_cache.into_iter().flat_map(|cache| fs::read_dir(cache.join("archive-v0")).into_iter().flatten().flatten());
        environments += added.filter(|a| unlinked_since(&a.path()).is_some()).map(|a| du(&a.path(), &[])).sum::<u64>();
        let runtime = du(engine, &skip);
        // Kept at the count it began at: a change while it walked is walked again.
        *ENVIRONMENTS.lock().unwrap() = Some((changed, environments, runtime));
        (environments, runtime)
    });
    let free = measure(store).ok().map(|disk| disk.available);
    let usage = Usage { models: du(store, &[]), environments, runtime, runs: du(&engine.join("execution"), &[]), reclaimable };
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

/// A refusal's account of the disk under `path`, as sentences that follow it: what fills it, and the disk a rental would need to
/// also hold `missing` bytes more (cl-1084: said plainly, no command to paste).
pub(crate) fn advice(path: &Path, missing: u64) -> String {
    let Ok(disk) = measure(path) else {
        return String::new();
    };
    let held = usage().map_or(String::new(), |u| {
        format!("{} of models, {} of package environments and {} of Runtime; ", size(u.models), size(u.environments), size(u.runtime))
    });
    let gb = (disk.capacity.saturating_sub(disk.available) + missing + disk.reserve()).div_ceil(10_000_000_000) * 10;
    format!(
        " The disk holds {held}{} of {} is free. Uninstall packages you don't need, or {RENT}{gb}GB disk.",
        size(disk.available), size(disk.capacity)
    )
}

/// How `advice` names the disk to rent: a refusal that says it already has its advice (`advised`).
const RENT: &str = "rent a machine with a ";

/// `why`, with `advice` after it unless it has it.
pub(crate) fn advised(why: &str, path: &Path, missing: u64) -> String {
    match why.contains(RENT) {
        true => why.to_owned(),
        false => format!("{why}{}", advice(path, missing)),
    }
}
