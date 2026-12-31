//! The machine's one TensorFS store, opened with TensorFS's own cache policy: it evicts on its
//! own and never takes an open checkpoint's bytes. A model Engine keeps, it holds open.
//!
//! - A checkpoint's id is its cozytensors header's object (`sha256:<hex>`).
//! - Local models are `local/<name>` repos, never evicted: one commit, its newest.
//! - A Hub model this machine pulled is a cached ref naming its commit (`held_models::Pulled`).
//! - An adapter view (`adapter::compose`) lives only in this process's memory ([`keep_view`]):
//!   its id resolves here like a stored header's, and its executor is sent its bytes at Load.
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    io::{self, Write as _},
    path::Path,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) use tensorfs::store::Store;
use tensorfs::format::{Model, ObjectRef, TableIndex, Tree, TABLE_INDEX_PATH};
use tensorfs::store::retention::Hold;
use tensorfs::store::{StoreWriter, StoreWriterOptions};

/// Single daemon-owned TensorFS store writer handle (`!Clone` [`StoreWriter`] wrapped once at boot).
pub(crate) type SharedStoreWriter = Arc<Mutex<StoreWriter>>;

/// Opens the daemon's exclusive [`StoreWriter`] and a cloned writable [`Store`] sharing the same
/// `Arc<OwnerLock>` so `<root>/owner.lock` stays exclusively held until both the writer and every
/// cloned `Store` handle drop. `over` is diagnostic context only and never bypasses `owner.lock`.
pub(crate) fn open_writer(root: &Path, zero_trace: bool, over: Option<&str>) -> io::Result<(SharedStoreWriter, Arc<Store>)> {
    let writer = StoreWriter::open_with_options(root, StoreWriterOptions {
        zero_trace, take_over_holder: over.map(str::to_owned), ..Default::default()
    }).map_err(io_error)?;
    if let Err(error) = platform::durable::set_mode(writer.root(), 0o700) {
        tracing::warn!("{} stays readable by other users: {error}", writer.root().display());
    }
    let store = Arc::new(writer.store().clone());
    Ok((Arc::new(Mutex::new(writer)), store))
}

/// Opens (or creates) the machine store at `root`; one in an older format is refused.
/// It holds this machine's runs' inputs and outputs with its models: its owner's alone to read.
pub(crate) fn open(root: &Path) -> io::Result<Arc<Store>> {
    let store = Store::shared(root).map_err(io_error)?;
    if let Err(error) = platform::durable::set_mode(store.root(), 0o700) {
        tracing::warn!("{} stays readable by other users: {error}", store.root().display());
    }
    Ok(Arc::new(store))
}

/// Rental worker images built before the v1 format reset initialize their store format tag as
/// `tensorfs.store/3`, which has the identical on-disk layout to `tensorfs.store/1`. When a
/// rental self-updates over mTLS to a v1 Engine, re-stamp `format` in place so the update
/// succeeds without rolling back and cached objects remain usable.
pub(crate) fn normalize_rental_store_format(root: &Path) -> io::Result<()> {
    let record = root.join("format");
    let bytes = match std::fs::read(&record) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    #[derive(serde::Deserialize)]
    struct FormatRecord {
        format: String,
    }
    if let Ok(found) = serde_json::from_slice::<FormatRecord>(&bytes) {
        if found.format == "tensorfs.store/3" {
            let target_format = format!("tensorfs.store/{}", tensorfs::STORE_FORMAT);
            let target = format!("{{\"format\":\"{target_format}\"}}");
            platform::durable::replace(&record, target.as_bytes(), 0o644)
                .map_err(io::Error::from)?;
            tracing::info!(
                "{}: normalized rental store format {} -> {}",
                record.display(),
                found.format,
                target_format
            );
        }
    }
    Ok(())
}

/// Collect CAS digests for `selections` (`(manifest_or_tree, components)`) for a `StoreWriter` lease.
pub(crate) fn lease_digests_for(store: &Store, selections: &[(String, Vec<String>)]) -> Vec<String> {
    let mut digests = BTreeSet::new();
    for (id, components) in selections {
        if let Some(v) = view(id) {
            if let Ok(p) = tensorfs::format::Header::from_cbor(&v.header) {
                digests.extend(p.objects().map(|o| o.sha256.clone()));
            }
            continue;
        }
        let sha = id.trim().trim_start_matches("sha256:");
        if !tensorfs::format::is_digest(sha) { continue; }
        digests.insert(sha.to_owned());
        if let Ok((href, header)) = structure(store, sha) {
            digests.insert(href.sha256.clone());
            let files = repo_files_of_id(store, sha, &href);
            digests.extend(files.iter().flat_map(|f| f.values().map(|o| o.sha256.clone())));
            digests.extend(chunks_with_tables(store, sha, &header, files.as_ref(), components).objects.into_iter().map(|o| o.sha256));
        }
    }
    digests.into_iter().collect()
}

/// Admits a run object (an input, an output, a tree's document). With `expect`, one already here is
/// reused unread and other bytes are refused (`InvalidData`).
pub(crate) fn put(store: &Store, src: impl io::Read, expect: Option<&ObjectRef>) -> io::Result<ObjectRef> {
    store.put(src, expect).map_err(io_error)
}

/// A run object to read. A read is a use.
pub(crate) fn file(store: &Store, object: &ObjectRef) -> io::Result<std::fs::File> {
    match store.reuse(object).map_err(io_error)? {
        true => store.file(object).map_err(io_error),
        false => Err(io::Error::new(io::ErrorKind::NotFound, format!("object {} is absent", object.id()))),
    }
}

/// Keeps `object` for the store's TTL from now, under its own digest: an input, a child's result.
pub(crate) fn keep(store: &Store, object: &ObjectRef) -> io::Result<()> {
    store.used(&object.sha256, [object]).map_err(io_error)
}

/// How many objects one hold of recent additions grows to before the next starts.
const FOLD: usize = 256;

/// What this machine keeps from the store's eviction while it runs: an unfinished run's objects
/// and a run's held outputs. A store hold only grows, so what was added since the last `reset` is
/// held again whole with each addition, `FOLD` objects to a hold. One retention record: `Hold`
/// (tfs-310).
#[derive(Default)]
pub(crate) struct Roots {
    folded: Vec<Arc<Hold>>,
    recent: Vec<ObjectRef>,
    last: Option<Arc<Hold>>,
}

impl Roots {
    pub(crate) fn add(&mut self, store: &Store, objects: &[ObjectRef]) -> io::Result<()> {
        if objects.is_empty() {
            return Ok(());
        }
        self.recent.extend_from_slice(objects);
        let hold = store.hold(&self.recent).map_err(io_error)?;
        match self.recent.len() >= FOLD {
            true => {
                self.folded.push(hold);
                self.recent.clear();
                self.last = None;
            }
            false => {
                self.last = Some(hold);
            }
        }
        Ok(())
    }

    /// Holds exactly `objects` from now on: taken before the earlier holds are let go.
    pub(crate) fn reset(&mut self, store: &Store, objects: &[ObjectRef]) -> io::Result<()> {
        let hold = store.hold(objects).map_err(io_error)?;
        *self = Roots {
            folded: vec![hold],
            ..Roots::default()
        };
        Ok(())
    }
}

/// Pin a checkpoint manifest and its closure in `store` with a live [`Hold`].
pub(crate) fn hold_checkpoint(store: &Store, id: &str) -> io::Result<Arc<Hold>> {
    if let Some(view) = view(id) {
        let parsed = tensorfs::format::Header::from_cbor(&view.header)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let digests = parsed.objects().map(|o| o.sha256.clone()).collect::<Vec<_>>();
        return store.hold_digests(digests).map_err(io_error);
    }
    store.hold_checkpoint(id).map_err(io_error)
}

/// Pin a checkpoint's selected components (or full checkpoint when `components` is empty) in
/// `store` with a live [`Hold`].
pub(crate) fn hold_components(
    store: &Store,
    id: &str,
    components: &[String],
) -> io::Result<Arc<Hold>> {
    if components.is_empty() || view(id).is_some() {
        return hold_checkpoint(store, id);
    }
    store.hold_components(id, components).map_err(io_error)
}

/// Past this the transport log rotates to `transport.log.1`, so it holds at most twice this.
const TRANSPORT_ROTATE: u64 = 4 << 20;

/// One line of the store's transport log (`cozy machine logs <m> tensorfs`): what a download or
/// import did, or why it failed: `<unix seconds> <kind> <subject> <detail>`, one per completed
/// fetch, never per object. Never fatal.
pub(crate) fn transport(store: &Store, kind: &str, subject: &str, detail: &str) {
    let dir = store.root().join("logs");
    let path = dir.join("transport.log");
    let _ = platform::durable::create_dir_below(store.root(), &dir);
    if std::fs::metadata(&path).is_ok_and(|meta| meta.len() > TRANSPORT_ROTATE) {
        let _ = std::fs::rename(&path, dir.join("transport.log.1"));
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let at = now.map_or(0.0, |since| since.as_secs_f64());
    let line = format!("{at:.3} {kind} {subject} {detail}\n");
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = file.write_all(line.as_bytes());
    }
}

pub(crate) fn io_error(error: tensorfs::store::Error) -> io::Error {
    let kind = match &error {
        tensorfs::store::Error::Full { .. } | tensorfs::store::Error::Short { .. } | tensorfs::store::Error::Low { .. } | tensorfs::store::Error::Filled { .. } => io::ErrorKind::StorageFull,
        tensorfs::store::Error::Absent(_) => io::ErrorKind::NotFound,
        tensorfs::store::Error::StoreBusy { .. } => io::ErrorKind::AlreadyExists,
        tensorfs::store::Error::Reconciling { .. } => io::ErrorKind::WouldBlock,
        tensorfs::store::Error::Io { source, .. } => source.kind(),
        _ => io::ErrorKind::InvalidData,
    };
    io::Error::new(kind, error.to_string())
}

/// A local model: its commit (tree), that commit's lane and header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Local {
    pub tree: ObjectRef,
    pub lane: String,
    pub header: ObjectRef,
}

/// The local model `model` (`local/<name>`): its newest commit; None when the name holds nothing.
pub(crate) fn local(store: &Store, model: &str) -> io::Result<Option<Local>> {
    let Some(tree) = store.get_ref(model).map_err(io_error)?.and_then(|named| named.checkpoints.last().cloned()) else {
        return Ok(None);
    };
    let parsed = store.tree(&tree).map_err(io_error)?;
    let header = parsed.header().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?.1.clone();
    Ok(Some(Local { tree, lane: parsed.lane, header }))
}

/// Names `header` (with its source's model `files`, in lane `lane`) the local model
/// `local/<name>`: a new commit, replacing what the name held. It's kept here for good, so what of it is only linked, from the folder of
/// shared models, is copied in first.
pub(crate) fn set_local(store: &Store, name: &str, header: &ObjectRef, files: &BTreeMap<String, ObjectRef>, lane: &str) -> io::Result<ObjectRef> {
    set_local_with_room(store, name, header, files, lane, None)
}

/// Like [`set_local`], asking `room` for model disk headroom for any linked bytes before copying
/// them in. All objects in the checkpoint's closure and the new commit tree stay held against GC
/// until `update_ref` commits; if any copy or ref update fails, newly copied own blobs are
/// immediately reverted so no orphaned copies stay on disk.
pub(crate) fn set_local_with_room(
    store: &Store,
    name: &str,
    header: &ObjectRef,
    files: &BTreeMap<String, ObjectRef>,
    lane: &str,
    room: Option<&dyn Fn(&[ObjectRef]) -> Result<(), String>>,
) -> io::Result<ObjectRef> {
    let model = format!("local/{name}");
    if !tensorfs::format::model_name(&model) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{model:?} is not org/name")));
    }
    let tree_doc = Tree::of(lane, header.clone(), files).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    let mut closure = store.closure(header).map_err(io_error)?;
    closure.extend(files.values().cloned());
    let owned = store.own_objects_with(
        &closure,
        |linked| match room {
            Some(room) => room(linked).map_err(|why| io::Error::new(io::ErrorKind::StorageFull, why)),
            None => Ok(()),
        },
        io_error,
    )?;
    let (tree, tree_pin) = store.put_tree_pinned(&tree_doc).map_err(io_error)?;
    let updated = store
        .update_ref(&model, |_| { let mut model = Model::new(&model); model.add_checkpoint(tree.clone()); Some(model) })
        .map_err(io_error);
    match updated {
        Ok(_) => {
            owned.commit();
            drop(tree_pin);
            Ok(tree)
        }
        Err(error) => {
            drop(tree_pin);
            drop(owned);
            Err(error)
        }
    }
}

/// Whether `model` is one of the names this machine's owner gives (`local/<name>`), in any case, as the store reads names.
pub(crate) fn is_local(model: &str) -> bool {
    model.get(..6).is_some_and(|start| start.eq_ignore_ascii_case("local/"))
}

/// What this machine's local models are made of, by SHA-256: each one's commit, header and weights.
pub(crate) fn local_objects(store: &Store) -> io::Result<BTreeSet<String>> {
    let invalid = |e: tensorfs::format::Error| io::Error::new(io::ErrorKind::InvalidData, e.to_string());
    let mut objects = BTreeSet::new();
    for tree in store.refs().map_err(io_error)?.iter().filter(|model| is_local(&model.name)).flat_map(|model| &model.checkpoints) {
        let parsed = store.tree(tree).map_err(io_error)?;
        let header = parsed.header().map_err(invalid)?.1;
        if store.holds(header) {
            let read = tensorfs::format::Header::from_cbor(&store.read(header).map_err(io_error)?).map_err(invalid)?;
            objects.extend(read.chunks.into_iter().map(|chunk| chunk.sha256));
        }
        objects.extend([tree.sha256.clone(), header.sha256.clone()]);
    }
    Ok(objects)
}

/// An unlabelled commit of `header` alone.
pub(crate) fn tree_of(store: &Store, header: &ObjectRef) -> io::Result<ObjectRef> {
    let tree = Tree::of("", header.clone(), &BTreeMap::new()).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    store.put_tree(&tree).map_err(io_error)
}

/// The held object `object` read by its format: a tree (a commit), else a cozytensors header
/// (`None`); refused when it is neither.
pub(crate) fn tree_or_header(store: &Store, object: &ObjectRef) -> io::Result<Option<Tree>> {
    let bytes = store.read(object).map_err(io_error)?;
    if let Ok(tree) = Tree::from_json(&bytes) {
        return Ok(Some(tree));
    }
    tensorfs::format::Header::from_cbor(&bytes).map(|_| None).map_err(|e| {
        io::Error::new(io::ErrorKind::InvalidData, format!("{} is neither a tree nor a cozytensors header: {e}", object.id()))
    })
}

/// A header composed in memory, the objects it cites that no store holds (its graph), and what
/// composes it again.
#[derive(Debug)]
pub(crate) struct View {
    pub header: Vec<u8>,
    pub own: Vec<Vec<u8>>,
    pub recipe: crate::adapter::Recipe,
}

/// The views' bytes this process keeps; past them the oldest goes, and a run that names it again
/// composes it again (an H3 view is about 1 MB).
const VIEW_BYTES: usize = 256 << 20;

fn views() -> &'static Mutex<VecDeque<(String, Arc<View>)>> {
    static VIEWS: Mutex<VecDeque<(String, Arc<View>)>> = Mutex::new(VecDeque::new());
    &VIEWS
}

/// Keeps `header` (and `own`) as a view in memory, open over `store`; nothing is written.
pub(crate) fn keep_view(store: &Store, header: Vec<u8>, own: Vec<Vec<u8>>, recipe: crate::adapter::Recipe) -> io::Result<tensorfs::store::Checkpoint> {
    let checkpoint = store.view(&header, &own).map_err(io_error)?;
    let sha256 = checkpoint.id().sha256.clone();
    let mut views = views().lock().unwrap();
    views.retain(|(id, _)| *id != sha256);
    views.push_back((sha256, Arc::new(View { header, own, recipe })));
    let size = |views: &VecDeque<(String, Arc<View>)>| views.iter().map(|(_, v)| v.header.len() + v.own.iter().map(Vec::len).sum::<usize>()).sum::<usize>();
    while views.len() > 1 && size(&views) > VIEW_BYTES {
        views.pop_front();
    }
    Ok(checkpoint)
}

/// The view `id` (`sha256:<hex>` or bare hex) this process keeps.
pub(crate) fn view(id: &str) -> Option<Arc<View>> {
    let sha256 = id.trim_start_matches("sha256:");
    views().lock().unwrap().iter().find(|(id, _)| id == sha256).map(|(_, v)| v.clone())
}

/// The object `id` (`sha256:<hex>` or bare hex) as the store holds it, its length read off disk;
/// a view by its header's length.
pub(crate) fn held(store: &Store, id: &str) -> io::Result<ObjectRef> {
    let sha256 = id.trim_start_matches("sha256:").to_string();
    if let Some(view) = view(&sha256) {
        return Ok(ObjectRef { sha256, length: view.header.len() as u64 });
    }
    let path = store.path(&ObjectRef { sha256: sha256.clone(), length: 0 }).map_err(io_error)?;
    let length = std::fs::metadata(path)?.len();
    Ok(ObjectRef { sha256, length })
}

/// Checkpoint `id`'s header object and its header, read off disk and nothing more (cl-1202): a reader (Status, a quote) opens no
/// checkpoint, so it takes no hold, records no use and runs no upkeep. A header, a commit naming one, or a view this process keeps.
pub(crate) fn structure(store: &Store, id: &str) -> io::Result<(ObjectRef, tensorfs::format::Header)> {
    let parse = |bytes: &[u8]| tensorfs::format::Header::from_cbor(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()));
    if let Some(view) = view(id) {
        return Ok((ObjectRef::of(&view.header), parse(&view.header)?));
    }
    let object = held(store, id)?;
    let bytes = std::fs::read(store.path(&object).map_err(io_error)?)?;
    match Tree::from_json(&bytes) {
        Ok(tree) => {
            let header = tree.header().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?.1.clone();
            let bytes = std::fs::read(store.path(&header).map_err(io_error)?)?;
            let parsed = parse(&bytes)?;
            Ok((header, parsed))
        }
        Err(_) => Ok((object, parse(&bytes)?)),
    }
}

/// Whether checkpoint `id`'s structure is here (its header, and the commit naming it when `id` is one), from the store's files
/// alone: a commit is read (it is small), a header only stat'ed.
pub(crate) fn present(store: &Store, id: &str) -> bool {
    if view(id).is_some() {
        return true;
    }
    let Ok(object) = held(store, id) else { return false };
    let Ok(path) = store.path(&object) else { return false };
    let mut first = [0u8];
    let read = std::fs::File::open(&path).and_then(|mut file| std::io::Read::read_exact(&mut file, &mut first));
    if read.is_err() || first[0] != b'{' {
        return store.holds(&object);
    }
    let tree = std::fs::read(&path).ok().and_then(|bytes| Tree::from_json(&bytes).ok());
    tree.is_some_and(|tree| tree.header().is_ok_and(|(_, header)| store.holds(header)))
}

/// Component names to request from the Hub's `/v1/models/grants` for `header`: expands any
/// non-empty partial selection with the companion weightless tokenizer/processor/scheduler
/// components that [`chunks_of`] (`tensorfs::store::wanted`) reads alongside them.
pub(crate) fn grant_components(store: &Store, header: &ObjectRef, components: &[String]) -> Vec<String> {
    if components.is_empty() {
        return Vec::new();
    }
    match structure(store, &header.sha256) {
        Ok((_, parsed)) => tensorfs::store::wanted_components(&parsed, components),
        Err(_) => components.to_vec(),
    }
}

/// The chunks and assets `components` of the checkpoint whose header object is `id` read (all components when empty), from its
/// `header`, as [`chunks`].
///
/// Companion weightless tokenizer/processor/scheduler assets are automatically included by
/// `tensorfs::fetch::wanted` (`tensorfs::store::wanted`). Any requested component name absent from
/// `header` is logged and filtered out rather than letting `Err(REF_NOT_FOUND)` collapse a mixed
/// selection to `vec![]` (which would silently download 0 bytes and report `whole() == true`).
pub(crate) fn chunks_of(id: &str, header: &tensorfs::format::Header, components: &[String]) -> Vec<ObjectRef> {
    let own: Vec<String> = view(id).map(|v| v.own.iter().map(|o| ObjectRef::of(o).sha256).collect()).unwrap_or_default();
    let present: Vec<String>;
    let query = if components.is_empty() {
        None
    } else {
        let mut found = Vec::with_capacity(components.len());
        let mut missing = Vec::new();
        for name in components {
            if header.component(name).is_some() {
                found.push(name.clone());
            } else {
                missing.push(name.as_str());
            }
        }
        if !missing.is_empty() {
            let has: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            tracing::warn!(
                checkpoint = id,
                ?missing,
                ?has,
                "ignoring absent component(s) in checkpoint chunk selection"
            );
        }
        if found.is_empty() {
            return Vec::new();
        }
        present = found;
        Some(present.as_slice())
    };
    let wanted = match tensorfs::fetch::wanted(header, query) {
        Ok(objects) => objects,
        Err(error) => {
            tracing::warn!(checkpoint = id, ?components, %error, "failed to resolve wanted checkpoint objects");
            return Vec::new();
        }
    };
    wanted.into_iter().filter(|o| !own.contains(&o.sha256)).collect()
}

/// The checkpoint `id` names, held here (its structure; chunks may be absent): a header, a
/// commit's (a run's checkpoint output names its commit), or a view this process keeps.
///
/// When `id` names a bare header rather than a commit tree, resolves it once via `Pulled::of` to
/// its commit tree so commit side-file tables (`tables/index.json`) stay bound to the pulled
/// commit while `Store::checkpoint(header)` itself attaches no guessed repo files (`tfs-313` /
/// TV-2).
pub(crate) fn checkpoint(store: &Store, id: &str) -> io::Result<tensorfs::store::Checkpoint> {
    if let Some(view) = view(id) {
        return store.view(&view.header, &view.own).map_err(io_error);
    }
    let object = held(store, id)?;
    match store.tree(&object) {
        Ok(_) => store.at_checkpoint(&object).map_err(io_error),
        Err(_) => {
            if let Some(pulled) = crate::held_models::Pulled::of(store, &object)? {
                store.at_checkpoint(&pulled.tree).map_err(io_error)
            } else {
                store.checkpoint(&object).map_err(io_error)
            }
        }
    }
}

/// The chunks and assets `components` read (all components when empty), each once, that the
/// store holds or fetches: never a view's own objects (its graph), which live in memory. None
/// when it names a component the checkpoint lacks.
pub(crate) fn chunks(checkpoint: &tensorfs::store::Checkpoint, components: &[String]) -> Vec<ObjectRef> {
    chunks_of(&checkpoint.id().sha256, checkpoint.header(), components)
}

/// Resolved objects for a checkpoint component selection, noting whether `tables/index.json`
/// (`cozy.tables/1`) side-file tables actively replaced weight tensors and added commit
/// `repo_files`.
pub(crate) struct ComponentObjects {
    pub objects: Vec<ObjectRef>,
    pub uses_side_file_tables: bool,
}

/// Read a checkpoint's locally-held `tables/index.json` (`cozy.tables/1`) off disk without
/// taking a hold or hitting the network (safe for Status/quote readers per `cl-1202`).
pub(crate) fn table_index_of(
    store: &Store,
    repo_files: &BTreeMap<String, ObjectRef>,
) -> Option<(ObjectRef, TableIndex)> {
    let obj = repo_files.get(TABLE_INDEX_PATH)?;
    if !store.holds(obj) {
        return None;
    }
    let path = store.path(obj).ok()?;
    let bytes = std::fs::read(path).ok()?;
    let index = TableIndex::parse(&bytes).ok()?;
    (!index.tables.is_empty()).then_some((obj.clone(), index))
}

/// Read commit-level `repo_files` for checkpoint `id` (commit tree or header digest) off disk
/// without taking a hold (safe for Status/quote readers per `cl-1202`).
pub(crate) fn repo_files_of_id(
    store: &Store,
    id: &str,
    header: &ObjectRef,
) -> Option<BTreeMap<String, ObjectRef>> {
    if view(id).is_some() {
        return None;
    }
    if let Ok(object) = held(store, id) {
        if let Ok(path) = store.path(&object) {
            if let Ok(bytes) = std::fs::read(&path) {
                if let Ok(tree) = Tree::from_json(&bytes) {
                    let files: BTreeMap<String, ObjectRef> = tree
                        .repo_files()
                        .map(|(p, r)| (p.to_owned(), r.clone()))
                        .collect();
                    if !files.is_empty() {
                        return Some(files);
                    }
                }
            }
        }
    }
    let models = store.refs_best_effort().ok()?;
    let mut fallback: Option<BTreeMap<String, ObjectRef>> = None;
    for model in models {
        let releases = tensorfs::format::newest_first(model.releases.iter(), |r| r.version.as_str());
        let candidates = releases
            .into_iter()
            .flat_map(|r| r.lanes.values())
            .chain(model.checkpoints.iter().rev());
        for tree_ref in candidates {
            let Ok(path) = store.path(tree_ref) else { continue };
            let Ok(bytes) = std::fs::read(path) else { continue };
            let Ok(parsed) = Tree::from_json(&bytes) else { continue };
            if parsed.header().is_ok_and(|(_, h)| h == header) {
                let files: BTreeMap<String, ObjectRef> = parsed
                    .repo_files()
                    .map(|(p, r)| (p.to_owned(), r.clone()))
                    .collect();
                if files.contains_key(TABLE_INDEX_PATH) {
                    return Some(files);
                }
                if !files.is_empty() && fallback.is_none() {
                    fallback = Some(files);
                }
            }
        }
    }
    fallback
}

/// Resolve the chunks, component assets, and any active `cozy.tables/1` side-file tables needed
/// for `components` (all components when empty).
///
/// When `repo_files` attaches a locally-held `tables/index.json` with valid replacing table
/// entries for one or more requested components, excluded weight tensors (such as MiniMax-H3's
/// 26.11 GB BF16 `adaln_proj`) are pruned via `wanted_filtered` and the corresponding side-file
/// table objects are included instead. Otherwise falls back 1-to-1 to [`chunks_of`].
pub(crate) fn chunks_with_tables(
    store: &Store,
    id: &str,
    header: &tensorfs::format::Header,
    repo_files: Option<&BTreeMap<String, ObjectRef>>,
    components: &[String],
) -> ComponentObjects {
    let Some(repo_files) = repo_files else {
        return ComponentObjects {
            objects: chunks_of(id, header, components),
            uses_side_file_tables: false,
        };
    };
    let Some((_, index)) = table_index_of(store, repo_files) else {
        return ComponentObjects {
            objects: chunks_of(id, header, components),
            uses_side_file_tables: false,
        };
    };

    let target_components: Vec<String> = if components.is_empty() {
        header.components().iter().map(|c| c.name.clone()).collect()
    } else {
        let mut found = Vec::with_capacity(components.len());
        let mut missing = Vec::new();
        for name in components {
            if header.component(name).is_some() {
                found.push(name.clone());
            } else {
                missing.push(name.as_str());
            }
        }
        if !missing.is_empty() {
            let has: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            tracing::warn!(
                checkpoint = id,
                ?missing,
                ?has,
                "ignoring absent component(s) in checkpoint chunk selection"
            );
        }
        if found.is_empty() {
            return ComponentObjects {
                objects: Vec::new(),
                uses_side_file_tables: false,
            };
        }
        found
    };

    let mut selections = Vec::new();
    let mut side_files: BTreeSet<String> = BTreeSet::new();
    let mut declared: BTreeSet<&str> = BTreeSet::new();
    let mut any_replaced = false;

    for comp_name in &target_components {
        if !declared.insert(comp_name.as_str()) {
            continue;
        }
        let mut exclude_set: BTreeSet<String> = BTreeSet::new();
        for (_, entry) in index.for_component(comp_name) {
            if entry.replaces.is_empty() {
                continue;
            }
            if !repo_files.contains_key(&entry.file) {
                continue;
            }
            if let Some(ref meta) = entry.meta {
                if !repo_files.contains_key(meta) {
                    continue;
                }
            }
            any_replaced = true;
            exclude_set.extend(entry.replaces.iter().cloned());
            side_files.insert(TABLE_INDEX_PATH.to_owned());
            side_files.insert(entry.file.clone());
            if let Some(ref meta) = entry.meta {
                side_files.insert(meta.clone());
            }
        }
        selections.push(tensorfs::Selection::ComponentFilter {
            component: comp_name.clone(),
            include: None,
            exclude: exclude_set.into_iter().collect(),
            include_assets: true,
        });
    }

    if !any_replaced {
        return ComponentObjects {
            objects: chunks_of(id, header, components),
            uses_side_file_tables: false,
        };
    }

    if !components.is_empty() {
        for companion in tensorfs::store::wanted_components(header, &target_components) {
            if !declared.contains(companion.as_str()) {
                selections.push(tensorfs::Selection::Assets {
                    component: companion,
                    names: None,
                });
            }
        }
    }

    if !side_files.is_empty() {
        selections.push(tensorfs::Selection::RepoFiles {
            paths: side_files.into_iter().collect(),
        });
    }

    let own: Vec<String> = view(id)
        .map(|v| v.own.iter().map(|o| ObjectRef::of(o).sha256).collect())
        .unwrap_or_default();
    match tensorfs::store::checkpoint::wanted_filtered(header, Some(repo_files), &selections) {
        Ok(objects) => ComponentObjects {
            objects: objects.into_iter().filter(|o| !own.contains(&o.sha256)).collect(),
            uses_side_file_tables: true,
        },
        Err(error) => {
            tracing::warn!(
                checkpoint = id,
                ?components,
                %error,
                "failed to resolve table-filtered checkpoint objects; falling back to full component chunks"
            );
            ComponentObjects {
                objects: chunks_of(id, header, components),
                uses_side_file_tables: false,
            }
        }
    }
}

/// Table-aware equivalent of [`chunks`] for an already-opened checkpoint.
pub(crate) fn chunks_for_checkpoint(
    store: &Store,
    checkpoint: &tensorfs::store::Checkpoint,
    components: &[String],
) -> ComponentObjects {
    chunks_with_tables(
        store,
        &checkpoint.id().sha256,
        checkpoint.header(),
        Some(checkpoint.repo_files()),
        components,
    )
}

/// `text` is 64 lowercase hex digits (a bare sha256), or `sha256:` and them when `prefixed`.
pub(crate) fn check_digest(what: &str, text: &str, prefixed: bool) -> io::Result<()> {
    let hex = match prefixed {
        true => text.strip_prefix("sha256:"),
        false => Some(text),
    };
    match hex.is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))) {
        true => Ok(()),
        false => Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{what}: {text:?} is not a sha256 digest"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Header, Location, Tensor};

    fn fake_obj(tag: u8, len: u64) -> ObjectRef {
        ObjectRef { sha256: format!("{tag:02x}").repeat(32), length: len }
    }

    #[test]
    fn chunks_of_includes_weightless_processor_and_tokenizer_assets_for_partial_component_selection() {
        let te_chunk = fake_obj(0x11, 4096);
        let dit_chunk = fake_obj(0x22, 8192);
        let tok_cfg = fake_obj(0x33, 512);
        let tok_json = fake_obj(0x44, 2048);
        let vocab_json = fake_obj(0x55, 1024);
        let merges_txt = fake_obj(0x66, 768);
        let chat_tpl = fake_obj(0x77, 256);

        let mut proc_assets = BTreeMap::new();
        proc_assets.insert("tokenizer_config.json".into(), tok_cfg.clone());
        proc_assets.insert("tokenizer.json".into(), tok_json.clone());
        proc_assets.insert("vocab.json".into(), vocab_json.clone());
        proc_assets.insert("merges.txt".into(), merges_txt.clone());
        proc_assets.insert("chat_template.jinja".into(), chat_tpl.clone());

        let header = Header::new(
            vec![te_chunk.clone(), dit_chunk.clone()],
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLForConditionalGeneration"),
                    config: Config::new(),
                    tensors: vec![Tensor {
                        key: "model.embed_tokens.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 32 }),
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("diffusers", "0", "Transformer2DModel"),
                    config: Config::new(),
                    tensors: vec![Tensor {
                        key: "blocks.0.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 32 }),
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "processor".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLProcessor"),
                    config: Config::new(),
                    tensors: vec![],
                    assets: proc_assets,
                    config_file: Some("processor_config.json".into()),
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();

        let got = chunks_of("test-header", &header, &["text_encoder".to_string()]);
        assert!(got.contains(&te_chunk), "text_encoder weights must be fetched");
        assert!(got.contains(&tok_cfg), "processor/tokenizer_config.json must be fetched");
        assert!(got.contains(&tok_json), "processor/tokenizer.json must be fetched");
        assert!(got.contains(&vocab_json), "processor/vocab.json must be fetched");
        assert!(got.contains(&merges_txt), "processor/merges.txt must be fetched");
        assert!(got.contains(&chat_tpl), "processor/chat_template.jinja must be fetched");
        assert!(
            !got.contains(&dit_chunk),
            "unselected weighted sibling `transformer` must NOT be fetched"
        );
        // Unknown component selection still returns empty just as tensorfs::fetch::wanted does.
        assert!(chunks_of("test-header", &header, &["nonexistent".to_string()]).is_empty());

        // Mixed selection with one absent component alongside a valid component MUST NOT silently
        // collapse to `vec![]` (which would download 0 bytes and report `whole() == true`).
        let mixed = chunks_of(
            "test-header",
            &header,
            &["text_encoder".to_string(), "nonexistent".to_string()],
        );
        assert!(
            mixed.contains(&te_chunk),
            "valid text_encoder weights must still be returned when an absent sibling name is queried"
        );
        assert!(
            mixed.contains(&tok_json),
            "companion tokenizer assets must still be returned for mixed valid+absent selection"
        );
        assert!(
            !mixed.contains(&dit_chunk),
            "unselected weighted sibling transformer must remain excluded"
        );
    }

    #[test]
    fn engine_roots_and_checkpoint_holds_block_reclamation_and_gc() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(dir.path()).unwrap();
        let blob = store.put_bytes(&vec![0x5Au8; 4096]).unwrap();

        // Roots pins objects with a single TensorFS Hold.
        let mut roots = Roots::default();
        roots.add(&store, std::slice::from_ref(&blob)).unwrap();

        // Backdate blob and register a cache lane; engine reclaim::frees MUST refuse to evict it.
        store.used(&blob.sha256, [&blob]).unwrap();
        let old = std::time::SystemTime::now()
            .checked_sub(std::time::Duration::from_secs(7200))
            .unwrap();
        platform::durable::set_times(
            &store.path(&blob).unwrap(),
            std::fs::FileTimes::new().set_modified(old),
        )
        .unwrap();
        platform::durable::set_times(
            &store.root().join("uses").join(&blob.sha256),
            std::fs::FileTimes::new().set_modified(old),
        )
        .unwrap();

        let room = store.room().unwrap();
        let lane = room.lanes.iter().find(|l| l.keeps(&blob.sha256)).unwrap();
        assert!(
            lane.holders.contains(&std::process::id()),
            "RoomLane must report this process as holder while Roots holds a Hold"
        );
        let empty = std::collections::BTreeSet::new();
        let released = std::collections::BTreeSet::new();
        let loaded = std::collections::BTreeMap::new();
        let letting = crate::reclaim::Letting { ended: &empty, loaded: &loaded, released: &released };
        assert!(!crate::reclaim::frees(lane, &letting), "reclaim::frees must never evict a held lane");
        assert_eq!(
            crate::reclaim::room_freed(&store, &room, &letting),
            room.spare,
            "reclaim::room_freed must never count a held lane as freeable"
        );
        // One that only an idle executor holds goes for a download: what it holds counts, as it lets go of it.
        let idle = std::collections::BTreeSet::from([std::process::id()]);
        let letting = crate::reclaim::Letting { ended: &idle, loaded: &loaded, released: &released };
        assert_eq!(crate::reclaim::room_freed(&store, &room, &letting), room.spare + blob.length);
        assert_eq!(
            room.lane_exclusive_bytes(lane),
            blob.length,
            "lane_exclusive_bytes must still attribute held lane bytes for machine_disk_full diagnostics"
        );

        // Tight GC cannot delete the held blob.
        let _under_hold = store.collect_garbage(u64::MAX, std::time::Duration::ZERO).unwrap();
        assert!(store.holds(&blob));

        // Dropping Roots releases its Hold so GC reclaims the blob cleanly.
        drop(roots);
        assert!(
            store
                .room()
                .unwrap()
                .lanes
                .iter()
                .find(|l| l.keeps(&blob.sha256))
                .is_none_or(|l| l.holders.is_empty()),
            "dropping Roots must release its Hold"
        );
        platform::durable::set_times(
            &store.root().join("uses").join(&blob.sha256),
            std::fs::FileTimes::new().set_modified(old),
        )
        .unwrap();
        let _after_drop = store.collect_garbage(u64::MAX, std::time::Duration::ZERO).unwrap();
        assert!(!store.holds(&blob));
    }

    #[test]
    fn normalize_rental_store_format_upgrades_v3_and_preserves_objects() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(dir.path()).unwrap();
        let blob = store.put_bytes(b"cached-rental-weight-blob").unwrap();
        drop(store);

        // Simulate a pre-v1 rental worker image stamping `tensorfs.store/3`.
        let record = dir.path().join("format");
        std::fs::write(&record, br#"{"format":"tensorfs.store/3"}"#).unwrap();
        assert!(open(dir.path()).is_err(), "v3 format must fail before rental normalization");

        normalize_rental_store_format(dir.path()).unwrap();
        let reopened = open(dir.path()).expect("normalized rental store must open");
        assert!(reopened.holds(&blob), "existing cached blobs must survive format normalization");
        let on_disk = std::fs::read_to_string(&record).unwrap();
        assert_eq!(on_disk, format!("{{\"format\":\"tensorfs.store/{}\"}}", tensorfs::STORE_FORMAT));
    }

    #[test]
    fn normalize_rental_store_format_leaves_unknown_format_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let record = dir.path().join("format");
        std::fs::write(&record, br#"{"format":"tensorfs.store/99"}"#).unwrap();

        normalize_rental_store_format(dir.path()).unwrap();
        assert!(
            open(dir.path()).is_err(),
            "unknown future store format must remain refused"
        );
    }

    #[test]
    fn chunks_with_tables_excludes_replaced_adaln_chunks_and_selects_side_files() {
        use tensorfs::format::TableEntry;

        let dir = tempfile::tempdir().unwrap();
        let store = open(dir.path()).unwrap();

        let core_chunk = store.put_bytes(&vec![0x11u8; 64]).unwrap();
        let adaln_chunk = fake_obj(0xAA, 520_224_768); // Intentionally ABSENT from local store!
        let vae_chunk = store.put_bytes(&vec![0x22u8; 64]).unwrap();

        let header = Header::new(
            vec![core_chunk.clone(), adaln_chunk.clone(), vae_chunk.clone()],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("diffusers", "0", "MiniMaxH3Transformer3DModel"),
                    config: Config::new(),
                    tensors: vec![
                        Tensor {
                            key: "transformer_blocks.0.attn.to_q.weight".into(),
                            dtype: Dtype::BF16,
                            shape: vec![4, 8],
                            body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
                        },
                        Tensor {
                            key: "transformer_blocks.0.adaln_proj.linear.weight".into(),
                            dtype: Dtype::BF16,
                            shape: vec![4, 8],
                            body: Body::Data(Location { chunk: 1, offset: 0, length: 64 }),
                        },
                    ],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
                Component {
                    name: "vae".into(),
                    class: ClassRef::new("diffusers", "0", "AutoencoderKLMiniMaxH3"),
                    config: Config::new(),
                    tensors: vec![Tensor {
                        key: "decoder.conv_out.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 8],
                        body: Body::Data(Location { chunk: 2, offset: 0, length: 64 }),
                    }],
                    assets: BTreeMap::new(),
                    config_file: None,
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        let table_obj = store.put_bytes(b"fake-adaln-table-safetensors").unwrap();
        let meta_obj = store.put_bytes(br#"{"format":"cozy.tables/1"}"#).unwrap();
        let mut idx = TableIndex::new();
        idx.tables.insert(
            "adaln/transformer/default".into(),
            TableEntry {
                file: "tables/adaln_fl2va_default.safetensors".into(),
                meta: Some("tables/adaln_fl2va_default.json".into()),
                component: "transformer".into(),
                replaces: vec!["transformer_blocks.*.adaln_proj.*".into()],
                kind: "adaln_table".into(),
                schedule_fingerprint: None,
            },
        );
        let idx_obj = store.put_bytes(&idx.to_bytes().unwrap()).unwrap();

        let mut repo_files = BTreeMap::new();
        repo_files.insert(TABLE_INDEX_PATH.to_owned(), idx_obj.clone());
        repo_files.insert("tables/adaln_fl2va_default.safetensors".to_owned(), table_obj.clone());
        repo_files.insert("tables/adaln_fl2va_default.json".to_owned(), meta_obj.clone());

        // Record an older release WITHOUT tables/index.json and a newer release WITH tables/index.json
        // sharing the exact same immutable header SHA-256.
        let old_tree = store
            .put_tree(&Tree::of("bf16-full", header_ref.clone(), &BTreeMap::new()).unwrap())
            .unwrap();
        let new_tree = store
            .put_tree(&Tree::of("bf16-full", header_ref.clone(), &repo_files).unwrap())
            .unwrap();
        crate::held_models::Pulled {
            model: "minimaxai/minimax-h3".into(),
            release: "1.0.0-rc.8".into(),
            lane: "bf16-full".into(),
            tree: old_tree,
        }
        .record(&store, "https://hub.example", true)
        .unwrap();
        crate::held_models::Pulled {
            model: "minimaxai/minimax-h3".into(),
            release: "1.0.0-rc.9".into(),
            lane: "bf16-full".into(),
            tree: new_tree.clone(),
        }
        .record(&store, "https://hub.example", true)
        .unwrap();

        let pulled = crate::held_models::Pulled::of(&store, &header_ref)
            .unwrap()
            .expect("pulled record");
        assert_eq!(
            pulled.tree, new_tree,
            "Pulled::of must prefer the commit tree attaching tables/index.json"
        );

        let ck = checkpoint(&store, &header_ref.id()).unwrap();
        let tr = chunks_for_checkpoint(&store, &ck, &["transformer".to_string()]);
        assert!(tr.uses_side_file_tables);
        assert!(tr.objects.contains(&core_chunk), "core DiT chunk must be kept");
        assert!(!tr.objects.contains(&adaln_chunk), "replaced adaln_proj chunk must be skipped");
        assert!(tr.objects.contains(&idx_obj), "tables/index.json must be included");
        assert!(tr.objects.contains(&table_obj), "side-file safetensors must be included");
        assert!(tr.objects.contains(&meta_obj), "side-file meta json must be included");

        let vae = chunks_for_checkpoint(&store, &ck, &["vae".to_string()]);
        assert!(!vae.uses_side_file_tables, "components without side-file tables stay unfiltered");
        assert_eq!(vae.objects, vec![vae_chunk]);

        // Even though `adaln_chunk` is completely ABSENT on disk, `access::whole` must report
        // `transformer` as complete once core chunks + side-file tables are local.
        assert!(
            crate::access::whole(&store, &header_ref.id(), &["transformer".to_string()]),
            "access::whole must treat table-pruned transformer as complete without absent adaln_proj chunks"
        );
    }
}
