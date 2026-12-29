//! A load's weights in RAM before it reads them (cl-1318; Paul, 11-19: "warming page cache; get the model into RAM / page-cache so it
//! can be read more quickly"): the chunks it reads that are on disk, read through the page cache in the order its load reads them (the
//! smallest component first, as the Start pass places them). TensorFS then reads each range the cache holds through it
//! (`tensorfs::io::cold`), so the load is bound by PCIe, not the disk.
//!
//! The page cache, not pinned memory or a tier of an executor's: varena's host number leaves clean cache out of what is held
//! (`Budget::held`), so nothing that holds memory has less room beside it, and the kernel takes it back first as anything grows. It
//! needs no process, GPU context or lock ahead, and the executor that loads reads it as it reads the store.
use std::{
    collections::HashSet,
    fs::File,
    io::Read,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use tensorfs::{
    format::{Header, ObjectRef},
    precision::is_cpu_resident_tensor,
};

use crate::storage::{self, Store};

/// Readers at once: enough requests in flight for an array of disks, as the executor's own reads keep.
const READERS: usize = 4;
/// Each reader's buffer, and how much it reads between looks at whether to stop.
const PIECE: usize = 8 << 20;
/// How long what the page cache holds of it is taken as said (`resident`): a Status read each second looks at hundreds of files.
const LOOKED: Duration = Duration::from_secs(1);

/// A chunk of a load.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Chunk {
    pub(crate) object: ObjectRef,
    /// It holds nothing but tables the load leaves in the file (`tables`).
    pub(crate) table: bool,
}

/// One read of a load's chunks into the page cache.
pub(crate) struct Stage {
    /// Each one's file and length, and whether it's a table's.
    chunks: Vec<(PathBuf, u64, bool)>,
    /// Of those, the ones linked from the folder of shared models, and what of them it found in RAM or read.
    linked: HashSet<PathBuf>,
    linked_in: AtomicU64,
    /// What of them the page cache held as it began.
    cached: AtomicU64,
    /// What it read from disk.
    read: AtomicU64,
    /// Readers still reading; it ended at 0.
    live: AtomicUsize,
    stopped: AtomicBool,
    /// It ended short of the room it was given.
    short: AtomicBool,
    began: Instant,
    took_ms: AtomicU64,
    /// What `resident` said last, and when.
    looked: Mutex<Option<(Instant, u64)>>,
}

impl Stage {
    pub(crate) fn total(&self) -> u64 {
        self.chunks.iter().map(|(_, length, _)| length).sum()
    }
    /// What of it is in RAM as far as it knows: what was there, and what it read.
    pub(crate) fn done(&self) -> u64 {
        self.cached.load(Ordering::Relaxed) + self.read.load(Ordering::Relaxed)
    }
    pub(crate) fn cached(&self) -> u64 {
        self.cached.load(Ordering::Relaxed)
    }
    pub(crate) fn read(&self) -> u64 {
        self.read.load(Ordering::Relaxed)
    }
    pub(crate) fn ended(&self) -> bool {
        self.live.load(Ordering::Acquire) == 0
    }
    pub(crate) fn short(&self) -> bool {
        self.short.load(Ordering::Relaxed)
    }
    pub(crate) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }
    pub(crate) fn took_ms(&self) -> u64 {
        self.took_ms.load(Ordering::Relaxed)
    }
    /// Its readers stop at their next piece.
    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
    }
    /// What of it the page cache holds now (the kernel may have taken some back since), as looked at within `LOOKED`. What's linked counts as
    /// it was read: Status asks each second, and never waits for that folder.
    pub(crate) fn resident(&self) -> u64 {
        let mut looked = self.looked.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((at, bytes)) = *looked {
            if at.elapsed() < LOOKED {
                return bytes;
            }
        }
        let own = self.chunks.iter().filter(|(path, ..)| !self.linked.contains(path));
        let bytes = own.map(|(path, length, _)| in_cache(path, *length)).sum::<u64>() + self.linked_in.load(Ordering::Relaxed);
        *looked = Some((Instant::now(), bytes));
        bytes
    }
}

/// What of `length` bytes of `path` the page cache holds.
fn in_cache(path: &PathBuf, length: u64) -> u64 {
    let Ok(file) = File::open(path) else { return 0 };
    match platform::durable::cached_pages(&file, 0, length) {
        Some((held, of)) if of > 0 => (length as u128 * held as u128 / of as u128) as u64,
        _ => 0,
    }
}

/// The chunks of `header` that hold nothing but tables a load leaves in the file, as Qwen4's 14 GB per-layer table is.
fn tables(header: &Header) -> HashSet<usize> {
    let chunks = |tables: bool| -> HashSet<usize> {
        let tensors = header.components().iter().flat_map(|c| &c.tensors);
        (tensors.filter(|t| is_cpu_resident_tensor(&t.key) == tables))
            .flat_map(|t| t.locations())
            .flat_map(|(_, at)| header.spans(&at))
            .map(|span| span.chunk)
            .collect()
    };
    let mut only = chunks(true);
    if !only.is_empty() {
        let rest = chunks(false);
        only.retain(|chunk| !rest.contains(chunk));
    }
    only
}

/// `selected`'s chunks the store holds, in the order a load reads them: the smallest component first, each component's in its order.
/// Last those no load waits for (`tables`).
pub(crate) fn ordered(store: &Store, selected: &[(String, Vec<String>)]) -> Vec<Chunk> {
    let mut last = HashSet::new();
    let mut components: Vec<(u64, Vec<ObjectRef>)> = (selected.iter())
        .filter_map(|(header, components)| Some((storage::checkpoint(store, header).ok()?, components)))
        .inspect(|(checkpoint, _)| {
            let header = checkpoint.header();
            last.extend(tables(header).into_iter().map(|chunk| header.chunks[chunk].sha256.clone()));
        })
        .flat_map(|(checkpoint, components)| {
            let each: Vec<Vec<ObjectRef>> = match components.is_empty() {
                true => vec![storage::chunks_for_checkpoint(store, &checkpoint, &[]).objects],
                false => components
                    .iter()
                    .map(|component| storage::chunks_for_checkpoint(store, &checkpoint, std::slice::from_ref(component)).objects)
                    .collect(),
            };
            each.into_iter().map(|objects| (objects.iter().map(|o| o.length).sum(), objects)).collect::<Vec<_>>()
        })
        .collect();
    components.sort_by_key(|(bytes, _)| *bytes);
    let mut seen = HashSet::new();
    let mut chunks: Vec<Chunk> = (components.into_iter().flat_map(|(_, objects)| objects))
        .filter(|object| seen.insert(object.sha256.clone()) && store.placed(object))
        .map(|object| Chunk { table: last.contains(&object.sha256), object })
        .collect();
    chunks.sort_by_key(|chunk| chunk.table);
    chunks
}

/// `chunks` read into the page cache on threads of their own, those it holds already skipped. What it reads from disk stays within
/// `room` of what the cache held as it began: past it, it ends short. `live` is asked before each chunk and between pieces; false ends it, as `stop` does.
/// `background`: at the lowest CPU and I/O priority, for a load not yet asked for. `ended` hears once its readers end.
///
/// No load waits for a table, so it is always read at that priority, and only while the machine has RAM nothing uses (`Budget::cache`,
/// asked before each piece): it pushes nothing out. Where it ends, a later call goes on.
pub(crate) fn start(
    store: &Store,
    chunks: Vec<Chunk>,
    room: impl FnOnce(u64) -> i64 + Send + 'static,
    live: impl Fn() -> bool + Send + Sync + 'static,
    background: bool,
    ended: impl FnOnce(&Stage) + Send + 'static,
) -> Arc<Stage> {
    start_beside(store, chunks, room, || varena::ledger::host::budget().cache(), live, background, ended)
}

fn start_beside(
    store: &Store,
    chunks: Vec<Chunk>,
    room: impl FnOnce(u64) -> i64 + Send + 'static,
    unused: impl Fn() -> i64 + Send + Sync + 'static,
    live: impl Fn() -> bool + Send + Sync + 'static,
    background: bool,
    ended: impl FnOnce(&Stage) + Send + 'static,
) -> Arc<Stage> {
    let linked = chunks.iter().filter(|chunk| store.is_link(&chunk.object.sha256)).filter_map(|chunk| store.path(&chunk.object).ok()).collect();
    let chunks = chunks.iter().filter_map(|Chunk { object, table }| Some((store.path(object).ok()?, object.length, *table))).collect();
    let stage = Arc::new(Stage {
        chunks,
        linked,
        linked_in: AtomicU64::new(0),
        cached: AtomicU64::new(0),
        read: AtomicU64::new(0),
        live: AtomicUsize::new(1),
        stopped: AtomicBool::new(false),
        short: AtomicBool::new(false),
        began: Instant::now(),
        took_ms: AtomicU64::new(0),
        looked: Mutex::new(None),
    });
    let owner = stage.clone();
    let started = std::thread::Builder::new().name("stage".into()).spawn(move || {
        let stage = owner;
        if background {
            platform::process::background_thread();
        }
        // What the cache holds already is in RAM; the rest is read, in order, while it fits.
        let cached: Vec<bool> = stage.chunks.iter().map(|(path, length, _)| in_cache(path, *length) >= *length).collect();
        let there: u64 = stage.chunks.iter().zip(&cached).filter(|(_, cached)| **cached).map(|((_, length, _), _)| length).sum();
        stage.cached.store(there, Ordering::Relaxed);
        let linked = stage.chunks.iter().zip(&cached).filter(|((path, ..), cached)| **cached && stage.linked.contains(path));
        stage.linked_in.store(linked.map(|((_, length, _), _)| length).sum(), Ordering::Relaxed);
        let room = AtomicI64::new(room(there));
        let next = AtomicUsize::new(0);
        // Each reader's next piece fits.
        let spare = || unused() >= (READERS * PIECE) as i64;
        let read = |stage: &Stage| {
            if background {
                platform::process::background_thread();
            }
            let mut buf = vec![0u8; PIECE];
            loop {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let Some((path, length, table)) = stage.chunks.get(at) else { return };
                if stage.stopped() || !live() {
                    stage.stop();
                    return;
                }
                if cached[at] {
                    continue;
                }
                let length = i64::try_from(*length).unwrap_or(i64::MAX);
                let fits = match table {
                    true => {
                        platform::process::background_thread();
                        spare()
                    }
                    false => room.fetch_sub(length, Ordering::Relaxed) >= length,
                };
                if !fits {
                    stage.short.store(true, Ordering::Relaxed);
                    return;
                }
                let Ok(mut file) = File::open(path) else { continue };
                while let Ok(n) = file.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    stage.read.fetch_add(n as u64, Ordering::Relaxed);
                    if stage.linked.contains(path) {
                        stage.linked_in.fetch_add(n as u64, Ordering::Relaxed);
                    }
                    if stage.stopped() || !live() {
                        stage.stop();
                        return;
                    }
                    if *table && !spare() {
                        stage.short.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            }
        };
        std::thread::scope(|scope| {
            for n in 1..READERS {
                if let Err(error) = std::thread::Builder::new().name(format!("stage-{n}")).spawn_scoped(scope, || read(&stage)) {
                    tracing::warn!("a reader of weights into RAM: {error}");
                }
            }
            read(&stage);
        });
        stage.took_ms.store(stage.began.elapsed().as_millis() as u64, Ordering::Relaxed);
        stage.live.store(0, Ordering::Release);
        ended(&stage);
    });
    if let Err(error) = started {
        tracing::warn!("reading weights into RAM ahead: {error}");
        stage.live.store(0, Ordering::Release);
    }
    stage
}

#[cfg(test)]
mod tests {
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor};

    use super::*;

    #[test]
    fn a_table_that_stays_in_the_file_is_read_last() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::shared(dir.path()).unwrap();
        // The table begins in the first chunk, beside a weight, and fills the second. The third holds a weight.
        let chunks: Vec<ObjectRef> = (0..3u8).map(|n| store.put_bytes(&[n; 8192]).unwrap()).collect();
        let tensor = |key: &str, chunk, offset, length| Tensor {
            key: key.into(),
            dtype: Dtype::U8,
            shape: vec![length],
            body: Body::Data(Location { chunk, offset, length }),
        };
        let model = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "0", "strassen"),
            config: Config::new(),
            tensors: vec![
                tensor("token_embd.weight", 0, 0, 4096),
                tensor("per_layer_token_embd.scale", 0, 4096, 4096),
                tensor("per_layer_token_embd.weight", 1, 0, 8192),
                tensor("output.weight", 2, 0, 8192),
            ],
            assets: Default::default(),
            config_file: None,
        };
        let header = Header::new(chunks.clone(), None, vec![model], Default::default()).unwrap();
        let id = store.put_bytes(&header.to_cbor().unwrap()).unwrap().id();
        let [first, table, last] = &chunks[..] else { unreachable!() };
        let chunk = |object: &ObjectRef, table| Chunk { object: object.clone(), table };
        assert_eq!(ordered(&store, &[(id, vec!["model".into()])]), [chunk(first, false), chunk(last, false), chunk(table, true)]);
    }

    /// On a disk: tmpfs has no page cache to empty.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_table_is_read_on_by_later_calls_and_only_into_unused_ram() {
        let dir = tempfile::tempdir_in("/var/tmp").unwrap();
        let store = Store::shared(dir.path()).unwrap();
        let all: Vec<Chunk> = (0..4u8)
            .map(|n| Chunk { object: store.put_bytes(&vec![n; 2 * PIECE]).unwrap(), table: n > 0 })
            .collect();
        for chunk in &all {
            let file = File::open(store.path(&chunk.object).unwrap()).unwrap();
            file.sync_all().unwrap();
            rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::DontNeed).unwrap();
        }
        let tables: Vec<Chunk> = all.iter().filter(|chunk| chunk.table).cloned().collect();
        let whole = |chunks: &[Chunk]| chunks.iter().map(|chunk| chunk.object.length).sum::<u64>();
        let run = |chunks: &[Chunk], room, unused, pieces: usize| {
            let left = AtomicUsize::new(pieces);
            let live = move || left.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1)).is_ok();
            let stage = start_beside(&store, chunks.to_vec(), move |_| room, move || unused, live, false, |_| {});
            while !stage.ended() {
                std::thread::sleep(Duration::from_millis(1));
            }
            stage
        };

        let full = run(&all, i64::MAX, 0, usize::MAX);
        assert_eq!((full.read(), full.short()), (2 * PIECE as u64, true), "a table waits for unused RAM");
        let first = run(&tables, 0, i64::MAX, 4);
        assert!(first.stopped() && first.read() > 0 && first.read() < whole(&tables), "the call ended first");
        let second = run(&tables, 0, i64::MAX, usize::MAX);
        assert_eq!((second.resident(), second.short()), (whole(&tables), false), "the next call reads the rest");
        assert_eq!(run(&tables, 0, i64::MAX, usize::MAX).read(), 0, "what's cached isn't read again");
    }

    /// Status asks each second what of it is still in RAM: once a folder of shared models hangs, that isn't looked at there.
    #[cfg(unix)]
    #[test]
    fn what_is_linked_is_not_looked_at_again() {
        let dir = tempfile::tempdir().unwrap();
        let (theirs, store) = (Store::shared(dir.path().join("base")).unwrap(), Store::shared(dir.path().join("store")).unwrap());
        let (shared, own) = (theirs.put_bytes(&[1; 8192]).unwrap(), store.put_bytes(&[2; 4096]).unwrap());
        let file = theirs.path(&shared).unwrap();
        let place = store.path(&shared).unwrap();
        std::fs::create_dir_all(place.parent().unwrap()).unwrap();
        platform::durable::symlink_dated(&file, &place, std::fs::metadata(&file).unwrap().modified().unwrap()).unwrap();
        let chunks = [&shared, &own].map(|object| Chunk { object: object.clone(), table: false }).to_vec();
        let stage = start_beside(&store, chunks, |_| i64::MAX, || i64::MAX, || true, false, |_| {});
        while !stage.ended() {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::fs::remove_file(&file).unwrap();
        assert!(std::process::Command::new("mkfifo").arg(&file).status().unwrap().success());
        let (tell, told) = std::sync::mpsc::channel();
        let asks = std::thread::spawn(move || tell.send(stage.resident()));
        let said = told.recv_timeout(Duration::from_secs(10));
        // Whoever still waits there goes on.
        let _ = std::fs::OpenOptions::new().read(true).write(true).open(&file);
        let _ = asks.join();
        assert_eq!(said, Ok(8192 + 4096));
    }
}
