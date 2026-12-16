//! The machine's one TensorFS store, opened with TensorFS's own cache policy: it evicts on its
//! own and never takes an open checkpoint's bytes. A model Engine keeps, it holds open.
//!
//! - A checkpoint's id is its cozytensors header's object (`sha256:<hex>`).
//! - Local models are `local/<name>` repos, never evicted: one commit, its newest.
//! - A Hub model this machine pulled is a cached ref naming its commit (`held_models::Pulled`).
//! - An adapter view (`adapter::compose`) lives only in this process's memory ([`keep_view`]):
//!   its id resolves here like a stored header's, and its executor is sent its bytes at Load.
use std::{
    collections::{BTreeMap, VecDeque},
    io::{self, Write as _},
    path::Path,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) use tensorfs::store::Store;
use tensorfs::format::{ObjectRef, Model, Tree};
use tensorfs::lease::{LeaseScope, StoreLease};

/// Opens (or creates) the machine store at `root`; one in an older format is refused.
/// It holds this machine's runs' inputs and outputs with its models: its owner's alone to read.
pub(crate) fn open(root: &Path) -> io::Result<Arc<Store>> {
    let store = Store::open(root).map_err(io_error)?;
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

/// Locks an engine that can't exit (cl-977) may still hold, which this one would otherwise wait on for good: the store's GC fence
/// and each environment install's turn. A held one is replaced by a fresh file, as though that Engine had crashed mid-way, which
/// what those locks guard already survives.
pub(crate) fn take_over_locks(store: &Path, generations: &Path) {
    let installs = std::fs::read_dir(generations.join(".locks")).into_iter().flatten().flatten().map(|entry| entry.path());
    for path in std::iter::once(store.join("holds").join("gc.lock")).chain(installs) {
        let Ok(file) = std::fs::OpenOptions::new().read(true).write(true).open(&path) else { continue };
        if !matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock)) {
            continue;
        }
        let fresh = path.with_extension("fresh");
        match std::fs::File::create(&fresh).and_then(|_| std::fs::rename(&fresh, &path)) {
            Ok(()) => tracing::warn!("{} was held by the engine before this one: taken over", path.display()),
            Err(error) => tracing::warn!("{} is held by the engine before this one, and isn't taken over: {error}", path.display()),
        }
    }
}

/// The machine's claim on its store: `owner.lock` at the store's real path, held exclusively
/// (without waiting) for as long as the returned file lives; the OS releases it when the machine
/// exits. A second machine on the same store, by any path, is refused. Readers (`tfs`, the
/// library) never take it. Held by `over`, an earlier machine that can't exit (cl-977), it is taken over unclaimed.
pub(crate) fn claim(root: &Path, over: Option<&str>) -> io::Result<std::fs::File> {
    let real = std::fs::canonicalize(root)?;
    let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(real.join(OWNER_LOCK))?;
    match (platform::lock::try_claim(&file)?, over) {
        (true, _) => Ok(file),
        (false, Some(holder)) => {
            tracing::warn!("the store {} is held by {holder}; this machine takes it over", real.display());
            Ok(file)
        }
        (false, None) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("STORE_BUSY: this TensorFS store already has an owner ({})", real.display()),
        )),
    }
}

/// The machine's claim on its store (`claim`).
const OWNER_LOCK: &str = "owner.lock";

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
/// held again whole with each addition, `FOLD` objects to a hold. Each hold is mirrored in
/// TensorFS's atomic `LeaseTable` so in-process GC and reclamation check the single authority.
#[derive(Default)]
pub(crate) struct Roots {
    folded: Vec<Arc<tensorfs::store::retention::Hold>>,
    folded_leases: Vec<StoreLease>,
    recent: Vec<ObjectRef>,
    last: Option<Arc<tensorfs::store::retention::Hold>>,
    last_lease: Option<StoreLease>,
}

impl Roots {
    pub(crate) fn add(&mut self, store: &Store, objects: &[ObjectRef]) -> io::Result<()> {
        if objects.is_empty() {
            return Ok(());
        }
        self.recent.extend_from_slice(objects);
        let hold = store.hold(&self.recent).map_err(io_error)?;
        let lease = lease_objects(store, &self.recent, "engine_roots")?;
        match self.recent.len() >= FOLD {
            true => {
                self.folded.push(hold);
                self.folded_leases.push(lease);
                self.recent.clear();
                self.last = None;
                self.last_lease = None;
            }
            false => {
                self.last = Some(hold);
                self.last_lease = Some(lease);
            }
        }
        Ok(())
    }

    /// Holds exactly `objects` from now on: taken before the earlier holds are let go.
    pub(crate) fn reset(&mut self, store: &Store, objects: &[ObjectRef]) -> io::Result<()> {
        let hold = store.hold(objects).map_err(io_error)?;
        let lease = lease_objects(store, objects, "engine_roots")?;
        *self = Roots {
            folded: vec![hold],
            folded_leases: vec![lease],
            ..Roots::default()
        };
        Ok(())
    }
}

/// Pin a checkpoint manifest and its closure in `store`'s atomic GC `LeaseTable`.
pub(crate) fn lease_checkpoint(store: &Store, id: &str, owner: &str) -> io::Result<StoreLease> {
    if let Some(view) = view(id) {
        let parsed = tensorfs::format::Header::from_cbor(&view.header)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let digests = parsed.objects().map(|o| o.sha256.clone()).collect();
        return store
            .acquire_lease(LeaseScope::Objects(digests), owner, None)
            .map_err(io_error);
    }
    let sha = id.trim().strip_prefix("sha256:").unwrap_or(id.trim()).to_owned();
    store
        .acquire_lease(LeaseScope::Checkpoint(sha), owner, None)
        .map_err(io_error)
}

/// Pin a checkpoint's selected components (or full checkpoint when `components` is empty) in
/// `store`'s atomic GC `LeaseTable`.
pub(crate) fn lease_components(
    store: &Store,
    id: &str,
    components: &[String],
    owner: &str,
) -> io::Result<StoreLease> {
    if components.is_empty() || view(id).is_some() {
        return lease_checkpoint(store, id, owner);
    }
    let sha = id.trim().strip_prefix("sha256:").unwrap_or(id.trim()).to_owned();
    store
        .acquire_lease(
            LeaseScope::Components {
                digest: sha,
                components: components.iter().cloned().collect(),
            },
            owner,
            None,
        )
        .map_err(io_error)
}

/// Pin explicit `objects` in `store`'s atomic GC `LeaseTable`.
pub(crate) fn lease_objects(store: &Store, objects: &[ObjectRef], owner: &str) -> io::Result<StoreLease> {
    let digests = objects.iter().map(|o| o.sha256.clone()).collect();
    store
        .acquire_lease(LeaseScope::Objects(digests), owner, None)
        .map_err(io_error)
}

/// Past this the transport log rotates to `transport.log.1`, so it holds at most twice this.
const TRANSPORT_ROTATE: u64 = 4 << 20;

/// One line of the store's transport log (`cozy machine logs <m> tensorfs`): what a download or
/// import did, or why it failed: `<unix seconds> <kind> <subject> <detail>`, one per completed
/// fetch, never per object. Never fatal.
pub(crate) fn transport(store: &Store, kind: &str, subject: &str, detail: &str) {
    let dir = store.root().join("logs");
    let path = dir.join("transport.log");
    let _ = std::fs::create_dir_all(&dir);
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
        tensorfs::store::Error::Full { .. } => io::ErrorKind::StorageFull,
        tensorfs::store::Error::Absent(_) => io::ErrorKind::NotFound,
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
/// `local/<name>`: a new commit, replacing what the name held.
pub(crate) fn set_local(store: &Store, name: &str, header: &ObjectRef, files: &BTreeMap<String, ObjectRef>, lane: &str) -> io::Result<ObjectRef> {
    let tree = Tree::of(lane, header.clone(), files).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
    let tree = store.put_tree(&tree).map_err(io_error)?;
    let model = format!("local/{name}");
    store
        .update_ref(&model, |_| { let mut model = Model::new(&model); model.add_checkpoint(tree.clone()); Some(model) })
        .map_err(io_error)?;
    Ok(tree)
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
pub(crate) fn checkpoint(store: &Store, id: &str) -> io::Result<tensorfs::store::Checkpoint> {
    if let Some(view) = view(id) {
        return store.view(&view.header, &view.own).map_err(io_error);
    }
    let object = held(store, id)?;
    match store.tree(&object) {
        Ok(_) => store.at_checkpoint(&object),
        Err(_) => store.checkpoint(&object),
    }
    .map_err(io_error)
}

/// The chunks and assets `components` read (all components when empty), each once, that the
/// store holds or fetches: never a view's own objects (its graph), which live in memory. None
/// when it names a component the checkpoint lacks.
pub(crate) fn chunks(checkpoint: &tensorfs::store::Checkpoint, components: &[String]) -> Vec<ObjectRef> {
    chunks_of(&checkpoint.id().sha256, checkpoint.header(), components)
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
    fn engine_roots_and_checkpoint_leases_block_reclamation_and_gc() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(dir.path()).unwrap();
        let blob = store.put_bytes(&vec![0x5Au8; 4096]).unwrap();

        // Roots pins objects in TensorFS's atomic LeaseTable.
        let mut roots = Roots::default();
        roots.add(&store, std::slice::from_ref(&blob)).unwrap();
        assert!(store.leases().is_object_leased(&blob.sha256));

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
        assert!(lane.leased, "RoomLane must report leased=true while Roots holds a StoreLease");
        let empty = std::collections::BTreeSet::new();
        let released = std::collections::BTreeSet::new();
        let loaded = std::collections::BTreeMap::new();
        let letting = crate::reclaim::Letting { ended: &empty, loaded: &loaded, released: &released };
        assert!(!crate::reclaim::frees(lane, &letting), "reclaim::frees must never evict a leased lane");
        assert_eq!(
            crate::reclaim::room_freed(&room, &letting),
            room.spare,
            "reclaim::room_freed must never count a leased lane as freeable"
        );
        assert_eq!(
            room.lane_exclusive_bytes(lane),
            blob.length,
            "lane_exclusive_bytes must still attribute leased lane bytes for machine_disk_full diagnostics"
        );

        // Tight GC cannot delete the leased blob.
        let under_lease = store.collect_garbage(u64::MAX, std::time::Duration::ZERO).unwrap();
        assert!(store.holds(&blob));
        assert!(under_lease.skipped_leased_objects >= 1);

        // Dropping Roots releases its StoreLease so GC reclaims the blob cleanly.
        drop(roots);
        assert!(!store.leases().is_object_leased(&blob.sha256));
        platform::durable::set_times(
            &store.root().join("uses").join(&blob.sha256),
            std::fs::FileTimes::new().set_modified(old),
        )
        .unwrap();
        let after_drop = store.collect_garbage(u64::MAX, std::time::Duration::ZERO).unwrap();
        assert_eq!(after_drop.skipped_leased_objects, 0);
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
}
