//! Reading a checkpoint: one cozytensors, its header and the chunks and assets it cites, from a
//! store or a plain folder. Bytes come from the chunks by offset; an encoded tensor's logical
//! bytes come through the reference decode.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use super::retention::Hold;
use super::{fail, invalid, Error, Result, Store};
use crate::format::{
    self, decode, is_header, tensor_key_matches_pattern, Body, Component, Header, Location,
    ObjectRef, PartBytes, Pipeline, TableEntry, TableIndex, Tensor, Tree, CHUNKS_DIR,
    TABLE_INDEX_PATH,
};

use cozytensors::store::OpenedCheckpoint;
pub use cozytensors::store::Selection;

type ChunkIndex = Arc<BTreeMap<String, (u64, usize)>>;

/// Fetches missing components or objects for a [`Checkpoint`] on demand when a local store read
/// encounters [`Error::Absent`] (`ResidencyPolicy::ReadThrough`).
pub trait ObjectFetcher: Send + Sync {
    /// Ensure the requested component (or explicit object fallback) of `checkpoint_id`
    /// is downloaded locally into the store (single-flight, GC-pinned, progress-reported).
    fn ensure_component(
        &self,
        checkpoint_id: &str,
        component: Option<&str>,
        object: &str,
    ) -> Result<()>;

    /// Ensure the literal named `components` (each paired with its first missing object digest)
    /// of `checkpoint_id` are downloaded locally into the store. Implementors backed by a
    /// batching service can override this to coalesce all missing components into one batch.
    fn ensure_components(
        &self,
        checkpoint_id: &str,
        components: &[(String, String)],
    ) -> Result<()> {
        for (component, object) in components {
            self.ensure_component(checkpoint_id, Some(component.as_str()), object)?;
        }
        Ok(())
    }

    /// Ensure the exact object digests (`sha256` hex) belonging to `checkpoint_id`
    /// (chunks, companion assets, and/or commit repository side-files) are downloaded locally
    /// into the store (single-flight, GC-pinned, progress-reported).
    ///
    /// Required on every implementor so selective/side-file fetches never silently no-op
    /// (`tfs-313` / TV-3).
    fn ensure_objects(
        &self,
        checkpoint_id: &str,
        objects: &[String],
    ) -> Result<()>;
}

/// Controls how [`Checkpoint`] reacts when a local object read encounters [`Error::Absent`].
#[derive(Clone, Default)]
pub enum ResidencyPolicy {
    /// Never trigger remote fetches; return [`Error::Absent`] immediately (default for tests
    /// and air-gapped callers).
    #[default]
    StrictOffline,
    /// Transparently fetch the owning component (or explicit object fallback) via the supplied
    /// [`ObjectFetcher`] and retry opening the object once.
    ReadThrough(Arc<dyn ObjectFetcher>),
}

impl fmt::Debug for ResidencyPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StrictOffline => f.write_str("ResidencyPolicy::StrictOffline"),
            Self::ReadThrough(_) => f.write_str("ResidencyPolicy::ReadThrough(..)"),
        }
    }
}

#[derive(Clone)]
struct FetcherSlot(Arc<dyn ObjectFetcher>);

impl fmt::Debug for FetcherSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ObjectFetcher(..)")
    }
}

/// One cozytensors: its parsed header, and where its chunks and assets are read. Opening one
/// reads the header and nothing more; a chunk is found when it is read, so some may be absent
/// (a pull of some components, a thin folder). While open, it holds what it reads from a store.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    objects: Objects,
    id: ObjectRef,
    header: Arc<Header>,
    /// Repository side-files attached to the commit [`Tree`] (empty when opened from a standalone
    /// `.cozytensors` header without a matching commit tree).
    repo_files: Arc<BTreeMap<String, ObjectRef>>,
    /// Each chunk's index and length by digest, built once for every read source of this open.
    chunk_index: Arc<OnceLock<ChunkIndex>>,
    #[cfg_attr(not(feature = "net"), allow(dead_code))]
    header_file: Option<PathBuf>,
    fetcher: Option<FetcherSlot>,
    /// A view's base ([`Self::over`]).
    base: Option<Arc<str>>,
    _hold: Option<Arc<Hold>>,
}

#[derive(Clone, Debug)]
enum Objects {
    Store(Store),
    /// Zero-lock, zero-write read-only CAS store (`cozytensors::store::ReadOnlyStore`, `tfs-315`).
    ReadOnly(cozytensors::store::ReadOnlyStore),
    /// A plain folder's `chunks/<sha256>`, else the cache.
    Folder { dir: PathBuf, cache: Option<Store> },
    /// A header that lives only in memory ([`Store::view`]): its own small objects, by digest,
    /// here; everything else from the store.
    Memory { store: Store, own: Arc<BTreeMap<String, Arc<[u8]>>> },
    /// Read-only in-memory view (`ReadOnlyStore::view`, `tfs-315`): zero writes to the store dir.
    ReadOnlyMemory {
        store: cozytensors::store::ReadOnlyStore,
        own: Arc<BTreeMap<String, Arc<[u8]>>>,
    },
}

/// Zero-lock, zero-write read-only store handle backed by [`cozytensors::store::ReadOnlyStore`]
/// (`tfs-315`), checking each tensor with [`crate::ExecLayout::validate_canonical`] on every open but
/// the `_unvalidated` ones.
#[derive(Clone, Debug)]
pub struct ReadOnlyStore {
    inner: cozytensors::store::ReadOnlyStore,
}

impl ReadOnlyStore {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        Ok(Self { inner: cozytensors::store::ReadOnlyStore::open(root)? })
    }

    pub fn root(&self) -> &Path { self.inner.root() }
    pub fn inner(&self) -> &cozytensors::store::ReadOnlyStore { &self.inner }

    pub fn get_ref(&self, name: &str) -> Result<Option<crate::format::Model>> {
        Store::read_ref_in(self.root(), name)
    }

    pub fn refs_best_effort(&self) -> Result<Vec<crate::format::Model>> {
        Store::refs_best_effort_in(self.root())
    }

    fn wrap(&self, opened: OpenedCheckpoint) -> Checkpoint {
        Checkpoint::from_read_only(Objects::ReadOnly(self.inner.clone()), opened)
    }

    fn wrap_view(&self, opened: OpenedCheckpoint, own: &[Vec<u8>]) -> Checkpoint {
        let own_map: BTreeMap<String, Arc<[u8]>> =
            own.iter().map(|b| (ObjectRef::of(b).sha256, Arc::from(b.as_slice()))).collect();
        Checkpoint::from_read_only(
            Objects::ReadOnlyMemory { store: self.inner.clone(), own: Arc::new(own_map) },
            opened,
        )
    }

    pub fn checkpoint(&self, header: &ObjectRef) -> Result<Checkpoint> {
        Ok(self.wrap(self.inner.checkpoint(header)?))
    }

    pub fn checkpoint_unvalidated(&self, header: &ObjectRef) -> Result<Checkpoint> {
        Ok(self.wrap(self.inner.checkpoint_unvalidated(header)?))
    }

    pub fn at_checkpoint(&self, tree: &ObjectRef) -> Result<Checkpoint> {
        Ok(self.wrap(self.inner.at_checkpoint(tree)?))
    }

    pub fn at_checkpoint_unvalidated(&self, tree: &ObjectRef) -> Result<Checkpoint> {
        Ok(self.wrap(self.inner.at_checkpoint_unvalidated(tree)?))
    }

    pub fn checkpoint_by_digest(&self, sha256: &str) -> Result<Checkpoint> {
        Ok(self.wrap(self.inner.checkpoint_by_digest(sha256)?))
    }

    pub fn checkpoint_by_digest_unvalidated(&self, sha256: &str) -> Result<Checkpoint> {
        Ok(self.wrap(self.inner.checkpoint_by_digest_unvalidated(sha256)?))
    }

    pub fn view(&self, header: &[u8], own: &[Vec<u8>]) -> Result<Checkpoint> {
        Ok(self.wrap_view(OpenedCheckpoint::of(header)?.canonical()?, own))
    }
}

impl Store {
    /// The cozytensors whose header is `header`.
    ///
    /// Header-only opens never guess commit-level repository side-files across refs (`tfs-313` /
    /// TV-2): callers that need side-file tables (`tables/index.json`) must open by commit tree
    /// via [`Store::at_checkpoint`] (or pass a tree digest to [`Store::checkpoint_by_digest`]).
    pub fn checkpoint(&self, header: &ObjectRef) -> Result<Checkpoint> {
        let gc = self.gc_read();
        let parsed = Header::from_cbor(&self.read(header)?)?;
        let ck = Checkpoint::opened(
            Objects::Store(self.clone()),
            header.clone(),
            parsed,
            None,
        )?;
        drop(gc);
        self.used(&header.sha256, ck.closure())?;
        self.maintain(0)?;
        Ok(ck)
    }

    /// The cozytensors whose header (or commit tree) blob has digest `sha256` (strictly 64
    /// lowercase hex chars).
    pub fn checkpoint_by_digest(&self, sha256: &str) -> Result<Checkpoint> {
        let path = self.blob(sha256)?;
        let gc = self.gc_read();
        let mut file = self.open_blob(sha256)?;
        let length = file.metadata().map_err(fail("stat", &path))?.len();
        if length > super::gc::MAX_DOCUMENT {
            return Err(invalid(
                &path,
                format!("checkpoint header exceeds {} bytes", super::gc::MAX_DOCUMENT),
            ));
        }
        let mut bytes = Vec::with_capacity(length as usize);
        file.read_to_end(&mut bytes).map_err(fail("read", &path))?;
        drop(file);
        if bytes.first() == Some(&b'{') && Tree::from_json(&bytes).is_ok() {
            let tree_ref = ObjectRef {
                sha256: sha256.to_owned(),
                length: bytes.len() as u64,
            };
            drop(gc);
            return self.at_checkpoint(&tree_ref);
        }
        let header = ObjectRef { sha256: sha256.to_owned(), length: bytes.len() as u64 };
        let parsed = Header::from_cbor(&bytes)?;
        let ck = Checkpoint::opened(
            Objects::Store(self.clone()),
            header.clone(),
            parsed,
            None,
        )?;
        drop(gc);
        self.used(&header.sha256, ck.closure())?;
        self.maintain(0)?;
        Ok(ck)
    }

    /// A header kept only in memory: `header` (cozytensors CBOR) and the objects it cites that
    /// no store holds (`own`, a view's graph), over the chunks and assets of this store, held
    /// while open. An in-process retention hold pins them; header/own bytes stay in memory.
    pub fn view(&self, header: &[u8], own: &[Vec<u8>]) -> Result<Checkpoint> {
        let parsed = Header::from_cbor(header)?;
        let own: BTreeMap<String, Arc<[u8]>> = own.iter().map(|b| (ObjectRef::of(b).sha256, Arc::from(b.as_slice()))).collect();
        let objects = Objects::Memory { store: self.clone(), own: Arc::new(own) };
        let _gc = self.gc_read();
        Checkpoint::opened(objects, ObjectRef::of(header), parsed, None)
    }

    /// The tree document `tree`.
    pub fn tree(&self, tree: &ObjectRef) -> Result<Tree> {
        Ok(Tree::from_json(&self.read(tree)?)?)
    }

    /// The cozytensors of commit `tree`.
    pub fn at_checkpoint(&self, tree: &ObjectRef) -> Result<Checkpoint> {
        let gc = self.gc_read();
        let parsed = self.tree(tree)?;
        let header = parsed.header()?.1;
        let repo_files: BTreeMap<String, ObjectRef> = parsed
            .repo_files()
            .map(|(p, r)| (p.to_owned(), r.clone()))
            .collect();
        let ck = Checkpoint::opened_with_repo_files(
            Objects::Store(self.clone()),
            header.clone(),
            Header::from_cbor(&self.read(header)?)?,
            None,
            repo_files,
        )?;
        let files = std::iter::once(tree).chain(parsed.files.values());
        if let Some(hold) = &ck._hold {
            hold.extend(files.clone().map(|o| o.sha256.clone()))?;
        }
        drop(gc);
        self.used(&tree.sha256, files.chain(ck.closure()))?;
        self.maintain(0)?;
        Ok(ck)
    }
}

impl Checkpoint {
    fn from_read_only(objects: Objects, opened: OpenedCheckpoint) -> Self {
        let OpenedCheckpoint { id, header, repo_files } = opened;
        Self { objects, id, header, repo_files, chunk_index: Arc::default(), header_file: None, fetcher: None, base: None, _hold: None }
    }

    /// Holds the header and what it cites in the store it reads, and the snapshot folder it is in.
    fn opened(objects: Objects, id: ObjectRef, header: Header, header_file: Option<PathBuf>) -> Result<Self> {
        Self::opened_with_repo_files(objects, id, header, header_file, BTreeMap::new())
    }

    fn opened_with_repo_files(
        objects: Objects,
        id: ObjectRef,
        header: Header,
        header_file: Option<PathBuf>,
        repo_files: BTreeMap<String, ObjectRef>,
    ) -> Result<Self> {
        let hold = match &objects {
            Objects::Store(store) | Objects::Folder { cache: Some(store), .. } | Objects::Memory { store, .. } => {
                let mut held: Vec<String> = std::iter::once(&id)
                    .chain(header.objects())
                    .chain(repo_files.values())
                    .map(|o| o.sha256.clone())
                    .collect();
                if let Objects::Folder { dir, .. } = &objects {
                    let real = platform::durable::canonical(dir).ok();
                    let snapshot = real.as_deref().and_then(|r| r.strip_prefix(store.root().join("snapshots")).ok());
                    held.extend(snapshot.and_then(|p| p.iter().next()?.to_str().map(str::to_owned)));
                }
                Some(Hold::new_locked(store, held))
            }
            Objects::ReadOnly(_) | Objects::ReadOnlyMemory { .. } | Objects::Folder { cache: None, .. } => None,
        };
        Ok(Self {
            objects,
            id,
            header: Arc::new(header),
            repo_files: Arc::new(repo_files),
            chunk_index: Arc::default(),
            header_file,
            fetcher: None,
            base: None,
            _hold: hold,
        })
    }

    /// This checkpoint as a view over the checkpoint `base` (its header's digest): the same weights, with adapters beside them.
    pub fn over(mut self, base: &str) -> Self {
        self.base = Some(base.trim_start_matches("sha256:").into());
        self
    }

    /// The digest that names these weights without a view's adapters: its base's, else its own. Two of them alike can share a loaded model.
    pub fn base_sha256(&self) -> &str {
        self.base.as_deref().unwrap_or(&self.id.sha256)
    }

    /// Repository side-files attached to this checkpoint's commit [`Tree`] (empty for standalone
    /// `.cozytensors` headers with no commit tree).
    pub fn repo_files(&self) -> &BTreeMap<String, ObjectRef> {
        &self.repo_files
    }

    fn read_repo_file_local(&self, path: &str, object: &ObjectRef) -> Result<Vec<u8>> {
        if let Objects::Memory { own, .. } | Objects::ReadOnlyMemory { own, .. } = &self.objects {
            if let Some(bytes) = own.get(&object.sha256) {
                return Ok(bytes.to_vec());
            }
        }
        let mut file = match self.open_object_local(object) {
            Ok(file) => file,
            Err(Error::Absent(sha)) => {
                if let Objects::Folder { dir, .. } = &self.objects {
                    let direct = dir.join(path);
                    if let Ok(file) = File::open(&direct) {
                        let len = file.metadata().map_err(fail("stat", &direct))?.len();
                        if len == object.length {
                            let mut bytes = Vec::with_capacity(object.length as usize);
                            let mut file = file;
                            file.read_to_end(&mut bytes).map_err(fail("read", path))?;
                            return Ok(bytes);
                        }
                    }
                }
                return Err(Error::Absent(sha));
            }
            Err(other) => return Err(other),
        };
        let mut bytes = Vec::with_capacity(object.length as usize);
        file.read_to_end(&mut bytes).map_err(fail("read", path))?;
        Ok(bytes)
    }

    /// Read a repository side-file (`path`, e.g. `"tables/index.json"`) from the CAS store,
    /// triggering [`ObjectFetcher::ensure_objects`] once on miss in `ReadThrough` mode.
    pub fn read_repo_file(&self, path: &str) -> Result<Vec<u8>> {
        let Some(object) = self.repo_files.get(path) else {
            return Err(Error::Absent(format!("repo file {path:?}")));
        };
        match self.read_repo_file_local(path, object) {
            Ok(bytes) => Ok(bytes),
            Err(Error::Absent(sha)) => {
                let Some(fetcher) = &self.fetcher else {
                    return Err(Error::Absent(sha));
                };
                fetcher
                    .0
                    .ensure_objects(&self.id.sha256, std::slice::from_ref(&object.sha256))?;
                self.read_repo_file_local(path, object)
            }
            Err(other) => Err(other),
        }
    }

    /// Parse this checkpoint's side-file table index (`tables/index.json`, `cozy.tables/1`), or
    /// `Ok(None)` when the commit does not attach a `tables/index.json` file.
    pub fn table_index(&self) -> Result<Option<TableIndex>> {
        if !self.repo_files.contains_key(TABLE_INDEX_PATH) {
            return Ok(None);
        }
        let bytes = self.read_repo_file(TABLE_INDEX_PATH)?;
        Ok(Some(TableIndex::parse(&bytes)?))
    }

    /// Read a precomputed side-file table by `table_id` from `tables/index.json`, returning
    /// `(entry, table_bytes, optional_meta_bytes)`.
    pub fn read_table_side_file(
        &self,
        table_id: &str,
    ) -> Result<(TableEntry, Vec<u8>, Option<Vec<u8>>)> {
        let Some(index) = self.table_index()? else {
            return Err(Error::Absent(format!(
                "table index ({TABLE_INDEX_PATH}) for table {table_id:?}"
            )));
        };
        let Some(entry) = index.find(table_id).cloned() else {
            return Err(Error::Absent(format!("table {table_id:?}")));
        };
        let Some(table_obj) = self.repo_files.get(&entry.file) else {
            return Err(Error::Absent(format!("repo file {:?}", entry.file)));
        };
        let meta_obj = match &entry.meta {
            Some(meta_path) => {
                let Some(obj) = self.repo_files.get(meta_path) else {
                    return Err(Error::Absent(format!("repo file {meta_path:?}")));
                };
                Some((meta_path.as_str(), obj))
            }
            None => None,
        };
        let mut missing_digests = Vec::new();
        if !self.holds(table_obj)? {
            missing_digests.push(table_obj.sha256.clone());
        }
        if let Some((_, obj)) = meta_obj {
            if !self.holds(obj)? && !missing_digests.contains(&obj.sha256) {
                missing_digests.push(obj.sha256.clone());
            }
        }
        if !missing_digests.is_empty() {
            if let Some(fetcher) = &self.fetcher {
                fetcher
                    .0
                    .ensure_objects(&self.id.sha256, &missing_digests)?;
            }
        }
        let table_bytes = self.read_repo_file_local(&entry.file, table_obj)?;
        let meta_bytes = match meta_obj {
            Some((meta_path, obj)) => Some(self.read_repo_file_local(meta_path, obj)?),
            None => None,
        };
        Ok((entry, table_bytes, meta_bytes))
    }

    /// Ensure every object spanned by `selections` (filtered component tensors, assets, and/or
    /// repository side-files) is held locally.
    ///
    /// Returns `Ok(())` immediately if every required object is already resident; otherwise
    /// computes the exact missing object set once and invokes [`ObjectFetcher::ensure_objects`]
    /// once in `ReadThrough` mode, then verifies every required object is now local.
    pub fn ensure_selection(&self, selections: &[Selection]) -> Result<()> {
        let required = wanted_filtered(&self.header, Some(&self.repo_files), selections)?;
        let mut missing = Vec::new();
        for object in &required {
            if !self.holds(object)? {
                missing.push(object);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let Some(fetcher) = &self.fetcher else {
            return Err(Error::Absent(missing[0].sha256.clone()));
        };
        let digests: Vec<String> = missing.iter().map(|o| o.sha256.clone()).collect();
        fetcher.0.ensure_objects(&self.id.sha256, &digests)?;
        for object in &missing {
            if !self.holds(object)? {
                return Err(Error::Absent(object.sha256.clone()));
            }
        }
        Ok(())
    }

    /// Attach an [`ObjectFetcher`] (`ResidencyPolicy::ReadThrough`), enabling transparent
    /// component-batched fetch-on-miss whenever a local read encounters [`Error::Absent`].
    pub fn with_fetcher(mut self, fetcher: Arc<dyn ObjectFetcher>) -> Self {
        self.fetcher = Some(FetcherSlot(fetcher));
        self
    }

    /// Configure the [`ResidencyPolicy`] for this open checkpoint handle.
    pub fn with_residency_policy(mut self, policy: ResidencyPolicy) -> Self {
        self.fetcher = match policy {
            ResidencyPolicy::StrictOffline => None,
            ResidencyPolicy::ReadThrough(fetcher) => Some(FetcherSlot(fetcher)),
        };
        self
    }

    /// The current [`ResidencyPolicy`] for this open checkpoint handle.
    pub fn residency_policy(&self) -> ResidencyPolicy {
        match &self.fetcher {
            Some(slot) => ResidencyPolicy::ReadThrough(Arc::clone(&slot.0)),
            None => ResidencyPolicy::StrictOffline,
        }
    }

    /// Ensure the literal named component, as in an explicit dependency plan.
    ///
    /// Returns `Ok(())` immediately if every object is already held locally. Otherwise, if a
    /// [`ResidencyPolicy::ReadThrough`] fetcher is attached, issues a single component-scoped
    /// fetch and verifies every object of `component` is now held locally (strictly 1 fetch +
    /// 1 check, never looping). In [`ResidencyPolicy::StrictOffline`] mode, returns
    /// [`Error::Absent`] for the first missing object.
    pub fn ensure_component(&self, component: &str) -> Result<()> {
        let required = wanted_exact(&self.header, Some(&[component.to_owned()]))?;
        let mut first_absent: Option<&ObjectRef> = None;
        for object in &required {
            if !self.holds(object)? {
                first_absent = Some(object);
                break;
            }
        }
        let Some(missing) = first_absent else {
            return Ok(());
        };
        let Some(fetcher) = &self.fetcher else {
            return Err(Error::Absent(missing.sha256.clone()));
        };
        fetcher
            .0
            .ensure_component(&self.id.sha256, Some(component), &missing.sha256)?;
        for object in &required {
            if !self.holds(object)? {
                return Err(Error::Absent(object.sha256.clone()));
            }
        }
        Ok(())
    }

    /// Validate the full declaration before requesting any missing data. A read-through
    /// miss asks for the missing literal components once (batched when multiple components
    /// are absent) and then checks every required object.
    pub fn ensure_components(&self, components: &[String]) -> Result<()> {
        if components.is_empty() {
            return Err(format::Error::Invalid("empty list of required components".into()).into());
        }
        for name in components {
            self.component(name)?;
        }
        let all_required = wanted_exact(&self.header, Some(components))?;
        let mut missing_components: Vec<(String, String)> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for name in components {
            if !seen.insert(name.as_str()) {
                continue;
            }
            let required = wanted_exact(&self.header, Some(std::slice::from_ref(name)))?;
            for object in &required {
                if !self.holds(object)? {
                    missing_components.push((name.clone(), object.sha256.clone()));
                    break;
                }
            }
        }
        if missing_components.is_empty() {
            return Ok(());
        }
        let Some(fetcher) = &self.fetcher else {
            return Err(Error::Absent(missing_components[0].1.clone()));
        };
        match missing_components.as_slice() {
            [(component, object)] => {
                fetcher
                    .0
                    .ensure_component(&self.id.sha256, Some(component.as_str()), object)?;
            }
            many => {
                fetcher.0.ensure_components(&self.id.sha256, many)?;
            }
        }
        for object in &all_required {
            if !self.holds(object)? {
                return Err(Error::Absent(object.sha256.clone()));
            }
        }
        Ok(())
    }

    /// The header and every object it cites.
    fn closure(&self) -> impl Iterator<Item = &ObjectRef> {
        std::iter::once(&self.id).chain(self.header.objects())
    }

    /// The plain folder `dir` (or a thin header file): its one header, and its chunks and assets from
    /// `dir/chunks/`, else from `cache`. Lengths are checked; digests are checked where bytes
    /// enter a store ([`Store::admit_folder`]).
    ///
    /// Complete portable `.cozytensors` files with embedded payload are refused without reading the
    /// payload into memory; open those with `Client::open` or admit them with [`Store::admit_file`].
    pub fn folder(dir: &Path, cache: Option<&Store>) -> Result<Checkpoint> {
        // No collection runs between reading the header and holding what it names.
        let _gc = cache.map(Store::gc_read);
        if dir.is_file() {
            let parent = dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let (id, parsed) = read_thin_header(dir)?;
            crate::ExecLayout::validate_header(&parsed)?;
            return Self::opened(
                Objects::Folder { dir: parent.to_path_buf(), cache: cache.cloned() },
                id,
                parsed,
                Some(dir.to_path_buf()),
            );
        }
        let found: Vec<String> = super::folder_files(dir, "")?.into_iter().filter(|name| is_header(name)).collect();
        let name = match <[String; 1]>::try_from(found) {
            Ok([one]) => one,
            Err(found) => return Err(invalid(dir, format!("a model folder holds one .cozytensors file (has {found:?})"))),
        };
        let path = dir.join(&name);
        let (id, parsed) = match read_thin_header(&path) {
            Ok(ok) => ok,
            Err(Error::Io { source, .. }) if source.kind() == io::ErrorKind::NotFound => {
                return Err(Error::Absent(path.display().to_string()));
            }
            Err(err) => return Err(err),
        };
        crate::ExecLayout::validate_header(&parsed)?;
        Self::opened(Objects::Folder { dir: dir.to_path_buf(), cache: cache.cloned() }, id, parsed, Some(path))
    }

    /// The header's object: the cozytensors' id.
    pub fn id(&self) -> &ObjectRef {
        &self.id
    }

    #[cfg(feature = "net")]
    pub(crate) fn verification_file(&self, object: &ObjectRef) -> Result<File> {
        if let (Some(path), true) = (&self.header_file, object == &self.id) {
            return File::open(path).map_err(fail("open", path));
        }
        let store = match &self.objects {
            Objects::Store(store) => Some(store),
            Objects::ReadOnly(ro) => {
                let path = ro.blob_path(&object.sha256)?;
                return verification_open(&path)?
                    .ok_or_else(|| Error::Absent(object.sha256.clone()));
            }
            Objects::ReadOnlyMemory { store, own } => match own.get(&object.sha256) {
                Some(bytes) => return frozen_in_dir(&std::env::temp_dir(), bytes),
                None => {
                    let path = store.blob_path(&object.sha256)?;
                    return verification_open(&path)?
                        .ok_or_else(|| Error::Absent(object.sha256.clone()));
                }
            },
            Objects::Folder { dir, cache } => {
                if let Some(file) = verification_open(&dir.join(CHUNKS_DIR).join(&object.sha256))? {
                    return Ok(file);
                }
                cache.as_ref()
            }
            Objects::Memory { store, own } => match own.get(&object.sha256) {
                Some(bytes) => return frozen(store, bytes),
                None => Some(store),
            },
        };
        if let Some(store) = store {
            let path = store.path(object)?;
            if let Some(file) = verification_open(&path)? {
                file.lock_shared().map_err(fail("lock", &path))?;
                return Ok(file);
            }
        }
        Err(Error::Absent(object.sha256.clone()))
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Each chunk's length and index by digest.
    pub(crate) fn chunk_index(&self) -> Arc<BTreeMap<String, (u64, usize)>> {
        self.chunk_index
            .get_or_init(|| {
                Arc::new(
                    self.header
                        .chunks
                        .iter()
                        .enumerate()
                        .map(|(i, c)| (c.sha256.clone(), (c.length, i)))
                        .collect(),
                )
            })
            .clone()
    }

    pub fn pipeline(&self) -> Option<&Pipeline> {
        self.header.pipeline()
    }

    /// The components, in construction order.
    pub fn components(&self) -> &[Component] {
        self.header.components()
    }

    pub fn component(&self, name: &str) -> Result<&Component> {
        self.header.component(name).ok_or_else(|| {
            let has: Vec<&str> = self.components().iter().map(|c| c.name.as_str()).collect();
            format::Error::Invalid(format!("no component {name:?} (has {has:?})")).into()
        })
    }

    /// Deterministic SHA-256 fingerprint over the sorted weighted tensors of `component` ONLY,
    /// strictly excluding tokenizer/processor/chat-template assets, `component.config`,
    /// `component.class`, and checkpoint header metadata (`Header::metadata`, `Header::pipeline`).
    ///
    /// Two checkpoints sharing identical weight tensors (e.g. `Qwen3-VL-4B` packaged with
    /// different `tokenizer_config.json` / `chat_template.jinja` / `processor/*` assets, or
    /// `Flux2Vae` packaged across `flux-2`, `fibo-2`, and `flux-3-klein`) produce the exact same
    /// 64-character lowercase hex digest with zero disk reads.
    pub fn component_weights_fingerprint(&self, component: &str) -> Result<String> {
        component_weights_fingerprint(self, component)
    }

    /// Chunk `i`'s file (`i` indexes `Header::chunks`).
    pub fn chunk(&self, i: usize) -> Result<File> {
        self.chunk_for_component(i, None)
    }

    fn chunk_for_component(&self, i: usize, component_hint: Option<&str>) -> Result<File> {
        match self.header.chunks.get(i) {
            Some(chunk) => self.object_with_component(chunk, component_hint),
            None => Err(format::Error::Invalid(format!("no chunk {i}")).into()),
        }
    }

    /// Where chunk `i` is read: the folder's copy when it has one, else the store's.
    pub fn chunk_path(&self, i: usize) -> PathBuf {
        let sha256 = &self.header.chunks[i].sha256;
        match &self.objects {
            Objects::Store(store) | Objects::Memory { store, .. } => store.object_path(sha256),
            Objects::ReadOnly(store) | Objects::ReadOnlyMemory { store, .. } => {
                store.root().join("blobs").join(&sha256[..2]).join(&sha256[2..4]).join(sha256)
            }
            Objects::Folder { dir, cache } => {
                let own = dir.join(CHUNKS_DIR).join(sha256);
                match (own.exists(), cache) {
                    (false, Some(cache)) => cache.object_path(sha256),
                    _ => own,
                }
            }
        }
    }

    /// Identify which component in `self.header` owns `sha256` (checking companion assets first,
    /// then tensor chunk spans) so a fetch-on-miss downloads the whole owning component in
    /// parallel rather than serializing single-chunk fetches.
    fn owning_component(&self, sha256: &str) -> Option<&str> {
        for c in self.header.components() {
            if c.assets.values().any(|a| a.sha256 == sha256) {
                return Some(c.name.as_str());
            }
        }
        if let Some(&(_, chunk_idx)) = self.chunk_index().get(sha256) {
            for c in self.header.components() {
                for t in &c.tensors {
                    for (_, at) in t.locations() {
                        if self.header.spans(&at).into_iter().any(|s| s.chunk == chunk_idx) {
                            return Some(c.name.as_str());
                        }
                    }
                }
            }
        }
        None
    }

    fn open_object_local(&self, object: &ObjectRef) -> Result<File> {
        match &self.objects {
            Objects::Store(store) => store.file(object),
            Objects::ReadOnly(store) => Ok(store.open_object(object)?),
            Objects::Memory { store, own } => match own.get(&object.sha256) {
                Some(bytes) => frozen(store, bytes),
                None => store.file(object),
            },
            Objects::ReadOnlyMemory { store, own } => match own.get(&object.sha256) {
                Some(bytes) => frozen_in_dir(&std::env::temp_dir(), bytes),
                None => Ok(store.open_object(object)?),
            },
            Objects::Folder { dir, cache } => match folder_file(dir, object)? {
                Some(file) => Ok(file),
                None => match cache {
                    Some(cache) => cache.file(object),
                    None => Err(Error::Absent(object.sha256.clone())),
                },
            },
        }
    }

    fn object_with_component(
        &self,
        object: &ObjectRef,
        component_hint: Option<&str>,
    ) -> Result<File> {
        match self.open_object_local(object) {
            Ok(file) => Ok(file),
            Err(Error::Absent(sha256)) => {
                let Some(fetcher) = &self.fetcher else {
                    return Err(Error::Absent(sha256));
                };
                let owning = component_hint.or_else(|| self.owning_component(&sha256));
                fetcher
                    .0
                    .ensure_component(&self.id.sha256, owning, &sha256)?;
                // Strictly 1 fetch + 1 retry: never loop if the object is still absent.
                self.open_object_local(object)
            }
            Err(other) => Err(other),
        }
    }

    /// Any object of its closure (a chunk, an asset), opened to read.
    pub fn object(&self, object: &ObjectRef) -> Result<File> {
        self.object_with_component(object, None)
    }

    /// True when `object` can be read here.
    pub fn holds(&self, object: &ObjectRef) -> Result<bool> {
        match &self.objects {
            Objects::Store(store) => store.reuse(object),
            Objects::ReadOnly(store) => Ok(store.has_object(object)?),
            Objects::Memory { store, own } => Ok(own.contains_key(&object.sha256) || store.reuse(object)?),
            Objects::ReadOnlyMemory { store, own } => {
                Ok(own.contains_key(&object.sha256) || store.has_object(object)?)
            }
            Objects::Folder { dir, cache } => Ok(folder_file(dir, object)?.is_some()
                || cache.as_ref().map(|c| c.reuse(object)).transpose()?.unwrap_or(false)),
        }
    }

    /// Asset `name` of `component`.
    pub fn asset(&self, component: &str, name: &str) -> Result<Vec<u8>> {
        let Some(object) = self.component(component)?.assets.get(name) else {
            return Err(format::Error::Invalid(format!("{component} has no asset {name:?}")).into());
        };
        if let Objects::Memory { own, .. } | Objects::ReadOnlyMemory { own, .. } = &self.objects {
            if let Some(bytes) = own.get(&object.sha256) {
                return Ok(bytes.to_vec());
            }
        }
        let mut bytes = Vec::with_capacity(object.length as usize);
        (self.object_with_component(object, Some(component))?.read_to_end(&mut bytes))
            .map_err(fail("read", name))?;
        Ok(bytes)
    }

    /// Open a streaming reader for asset `name` of `component` without buffering the whole blob
    /// into host RAM (used e.g. for streaming multi-hundred-MiB bundled `mmproj*.gguf` assets).
    pub fn asset_reader(&self, component: &str, name: &str) -> Result<Box<dyn Read + Send>> {
        let Some(object) = self.component(component)?.assets.get(name) else {
            return Err(format::Error::Invalid(format!("{component} has no asset {name:?}")).into());
        };
        if let Objects::Memory { own, .. } | Objects::ReadOnlyMemory { own, .. } = &self.objects {
            if let Some(bytes) = own.get(&object.sha256) {
                return Ok(Box::new(std::io::Cursor::new(bytes.to_vec())));
            }
        }
        Ok(Box::new(self.object_with_component(object, Some(component))?))
    }

    pub fn tensor(&self, component: &str, key: &str) -> Result<&Tensor> {
        self.header
            .tensor(component, key)
            .ok_or_else(|| absent(component, key))
    }

    /// The stored bytes at `at` (a plain tensor's data or one part) into `buf`.
    pub fn bytes_into(&self, at: &Location, buf: &mut [u8]) -> Result<()> {
        self.read_targets_host(&mut [(at, buf)])
    }

    /// Read `buf.len()` bytes starting at byte `offset` within `component/key`'s stored part
    /// (`role == ""` for plain `Body::Data`, or the encoded part role).
    #[cfg(feature = "net")]
    pub(crate) fn read_part_range(
        &self,
        component: &str,
        key: &str,
        role: &str,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<()> {
        let tensor = self.tensor(component, key)?;
        let loc = match (&tensor.body, role) {
            (Body::Data(at), "") => *at,
            (Body::Data(_), _) => {
                return Err(format::Error::Invalid(format!(
                    "{component}/{key} is plain, has no part {role:?}"
                ))
                .into());
            }
            (Body::Encoded { .. }, "") => {
                return Err(format::Error::Invalid(format!(
                    "{component}/{key} is encoded; name a part role"
                ))
                .into());
            }
            (Body::Encoded { .. }, r) => tensor
                .part(r)
                .ok_or_else(|| {
                    format::Error::Invalid(format!("{component}/{key} has no part {r:?}"))
                })?
                .at(),
        };
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or_else(|| format::Error::Invalid("tensor read range overflow".into()))?;
        if end > loc.length {
            return Err(format::Error::Invalid(format!(
                "{component}/{key}: range {offset}..{end} exceeds length {}",
                loc.length
            ))
            .into());
        }
        if buf.is_empty() {
            return Ok(());
        }
        self.check_location(&loc)?;
        let mut skip = offset;
        let mut rest: &mut [u8] = buf;
        for span in self.header.spans(&loc) {
            if rest.is_empty() {
                break;
            }
            if skip >= span.length {
                skip -= span.length;
                continue;
            }
            let take = ((span.length - skip) as usize).min(rest.len());
            let (head, tail) = rest.split_at_mut(take);
            let file = self.chunk_for_component(span.chunk, Some(component))?;
            cozytensors::direct::read_file_exact_at(&file, head, span.start + skip)
                .map_err(|e| fail("read", self.chunk_path(span.chunk))(e))?;
            skip = 0;
            rest = tail;
        }
        Ok(())
    }

    /// Reads multiple `(location, buffer)` host targets in one batched call:
    /// each referenced chunk file is opened once and spans are read in chunk/offset order
    /// via safe positioned `pread` (`cozytensors::direct::read_file_exact_at`), automatically
    /// parallelizing multi-MiB batches and large contiguous spans across worker threads.
    pub fn read_targets_host(&self, targets: &mut [(&Location, &mut [u8])]) -> Result<()> {
        self.read_targets_host_for_component(targets, None)
    }

    fn read_targets_host_for_component(
        &self,
        targets: &mut [(&Location, &mut [u8])],
        component_hint: Option<&str>,
    ) -> Result<()> {
        const PARALLEL_HOST_READ_MAX_WORKERS: usize = 8;
        let max_workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(PARALLEL_HOST_READ_MAX_WORKERS);
        self.read_targets_host_for_component_with_workers(targets, component_hint, max_workers)
    }

    fn read_targets_host_for_component_with_workers(
        &self,
        targets: &mut [(&Location, &mut [u8])],
        component_hint: Option<&str>,
        max_workers: usize,
    ) -> Result<()> {
        const PARALLEL_HOST_READ_MIN_BYTES: usize = 2 * 1024 * 1024;
        const PARALLEL_HOST_READ_MIN_SLICE_BYTES: usize = 1024 * 1024;
        const PARALLEL_HOST_READ_MAX_SLICE_BYTES: usize = 4 * 1024 * 1024;

        if targets.is_empty() {
            return Ok(());
        }
        let mut spans: Vec<(usize, u64, &mut [u8])> = Vec::with_capacity(targets.len());
        for (at, buf) in targets.iter_mut() {
            if buf.len() as u64 != at.length {
                return Err(format::Error::Invalid(format!(
                    "a {} byte buffer for {} bytes",
                    buf.len(),
                    at.length
                ))
                .into());
            }
            if at.length == 0 {
                continue;
            }
            self.check_location(at)?;
            let loc_spans = self.header.spans(at);
            let mut rest: &mut [u8] = buf;
            for s in loc_spans {
                let len = s.length as usize;
                let (head, tail) = rest.split_at_mut(len);
                spans.push((s.chunk, s.start, head));
                rest = tail;
            }
        }
        if spans.is_empty() {
            return Ok(());
        }
        spans.sort_by_key(|(chunk, start, _)| (*chunk, *start));

        let mut file_spans: Vec<(usize, u64, &mut [u8])> = Vec::with_capacity(spans.len());
        let mut files: BTreeMap<usize, (File, PathBuf)> = BTreeMap::new();
        let mut total_file_bytes = 0usize;
        for (chunk, start, dst) in spans {
            if let Objects::ReadOnlyMemory { own, .. } = &self.objects {
                if let Some(bytes) = self.header.chunks.get(chunk).and_then(|o| own.get(&o.sha256)) {
                    let lo = usize::try_from(start)
                        .map_err(|_| invalid("memory", "chunk offset overflows"))?;
                    let hi = lo
                        .checked_add(dst.len())
                        .filter(|&h| h <= bytes.len())
                        .ok_or_else(|| invalid("memory", "chunk slice out of bounds"))?;
                    dst.copy_from_slice(&bytes[lo..hi]);
                    continue;
                }
            }
            if let std::collections::btree_map::Entry::Vacant(e) = files.entry(chunk) {
                let file = self.chunk_for_component(chunk, component_hint)?;
                e.insert((file, self.chunk_path(chunk)));
            }
            total_file_bytes = total_file_bytes.saturating_add(dst.len());
            file_spans.push((chunk, start, dst));
        }

        if file_spans.is_empty() {
            return Ok(());
        }
        if max_workers <= 1 || total_file_bytes < PARALLEL_HOST_READ_MIN_BYTES {
            for (chunk, start, dst) in file_spans {
                let (file, path) = &files[&chunk];
                cozytensors::direct::read_file_exact_at(file, dst, start)
                    .map_err(|e| fail("read", path)(e))?;
            }
            return Ok(());
        }

        let slice_cap = total_file_bytes
            .div_ceil(max_workers)
            .clamp(PARALLEL_HOST_READ_MIN_SLICE_BYTES, PARALLEL_HOST_READ_MAX_SLICE_BYTES);
        let mut tasks: Vec<(usize, u64, &mut [u8])> = Vec::with_capacity(file_spans.len());
        for (chunk, mut start, mut dst) in file_spans {
            while dst.len() > slice_cap {
                let (head, tail) = dst.split_at_mut(slice_cap);
                tasks.push((chunk, start, head));
                start = start.saturating_add(slice_cap as u64);
                dst = tail;
            }
            if !dst.is_empty() {
                tasks.push((chunk, start, dst));
            }
        }
        if tasks.len() <= 1 {
            for (chunk, start, dst) in tasks {
                let (file, path) = &files[&chunk];
                cozytensors::direct::read_file_exact_at(file, dst, start)
                    .map_err(|e| fail("read", path)(e))?;
            }
            return Ok(());
        }

        let worker_count = max_workers.min(tasks.len());
        let target_per_worker = total_file_bytes.div_ceil(worker_count);
        let mut buckets: Vec<Vec<(usize, u64, &mut [u8])>> = Vec::with_capacity(worker_count);
        let mut current_bucket: Vec<(usize, u64, &mut [u8])> = Vec::new();
        let mut current_bytes = 0usize;
        for task in tasks {
            let len = task.2.len();
            if !current_bucket.is_empty()
                && current_bytes >= target_per_worker
                && buckets.len() + 1 < worker_count
            {
                buckets.push(std::mem::take(&mut current_bucket));
                current_bytes = 0;
            }
            current_bytes = current_bytes.saturating_add(len);
            current_bucket.push(task);
        }
        if !current_bucket.is_empty() {
            buckets.push(current_bucket);
        }

        let files_ref = &files;
        let first_err: Option<Error> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(buckets.len());
            for bucket in buckets {
                handles.push(scope.spawn(move || -> Result<()> {
                    for (chunk, start, dst) in bucket {
                        let (file, path) = &files_ref[&chunk];
                        cozytensors::direct::read_file_exact_at(file, dst, start)
                            .map_err(|e| fail("read", path)(e))?;
                    }
                    Ok(())
                }));
            }
            let mut err: Option<Error> = None;
            for handle in handles {
                match handle.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) if err.is_none() => err = Some(e),
                    Ok(Err(_)) => {}
                    Err(_) if err.is_none() => {
                        err = Some(fail("read", PathBuf::from("<parallel-worker>"))(
                            io::Error::other("parallel checkpoint host read worker panicked"),
                        ));
                    }
                    Err(_) => {}
                }
            }
            err
        });
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    fn check_location(&self, at: &Location) -> Result<()> {
        let mut chunk = usize::try_from(at.chunk)
            .map_err(|_| format::Error::Invalid(format!("chunk index {} overflows", at.chunk)))?;
        let mut start = at.offset;
        let mut left = at.length;
        while left > 0 {
            let Some(c) = self.header.chunks.get(chunk) else {
                return Err(format::Error::Invalid(format!("no chunk {chunk}")).into());
            };
            if start > c.length {
                return Err(format::Error::Invalid(format!(
                    "offset {start} exceeds chunk {chunk} length {}",
                    c.length
                ))
                .into());
            }
            let take = left.min(c.length - start);
            left -= take;
            chunk += 1;
            start = 0;
        }
        Ok(())
    }

    /// Read selected top-level rows (`row_ids`) from `component/key`, mapping each
    /// `row_id * row_bytes` across multi-chunk `header.spans` (so multi-GB embedding tables
    /// spanning 64 MiB chunk boundaries work identically for every token ID, including rows
    /// starting in later chunks or straddling a chunk boundary).
    ///
    /// Duplicate IDs are deduplicated before positioned I/O and expanded back in the caller's
    /// exact `row_ids` order. Works for both plain `Body::Data` and `Body::Encoded` tensors.
    pub fn read_rows(&self, component: &str, key: &str, row_ids: &[u64]) -> Result<Vec<u8>> {
        let tensor = self.tensor(component, key)?;
        let Some(&num_rows) = tensor.shape.first() else {
            return Err(format::Error::Invalid(format!(
                "{component}/{key}: rank-0 tensor has no rows"
            ))
            .into());
        };
        for &id in row_ids {
            if id >= num_rows {
                return Err(format::Error::Invalid(format!(
                    "{component}/{key}: row_id {id} out of bounds for {num_rows} rows"
                ))
                .into());
            }
        }
        if row_ids.is_empty() {
            return Ok(Vec::new());
        }
        let known_row_bytes = tensor.dtype.byte_len(&tensor.shape[1..]);
        let invalid_row = |msg: String| Error::from(format::Error::Invalid(msg));

        match &tensor.body {
            Body::Data(base_loc) => {
                let row_bytes = match known_row_bytes {
                    Some(rb) => {
                        if num_rows.checked_mul(rb) != Some(base_loc.length) {
                            return Err(invalid_row(format!(
                                "{component}/{key}: data length {} != {num_rows} rows * {rb} B",
                                base_loc.length
                            )));
                        }
                        rb
                    }
                    None if num_rows > 0 && base_loc.length.is_multiple_of(num_rows) => {
                        base_loc.length / num_rows
                    }
                    None => {
                        return Err(invalid_row(format!(
                            "{component}/{key}: data length {} not divisible by {num_rows} rows",
                            base_loc.length
                        )));
                    }
                };
                if row_bytes == 0 {
                    return Ok(Vec::new());
                }
                let row_bytes_usize = usize::try_from(row_bytes)
                    .map_err(|_| invalid_row(format!("{component}/{key}: row size overflows")))?;
                let total_out_bytes = row_ids
                    .len()
                    .checked_mul(row_bytes_usize)
                    .ok_or_else(|| invalid_row(format!("{component}/{key}: output size overflows")))?;

                self.check_location(base_loc)?;
                let base_spans = self.header.spans(base_loc);
                let mut span_ends = Vec::with_capacity(base_spans.len());
                let mut acc = 0u64;
                for span in &base_spans {
                    acc = acc.checked_add(span.length).ok_or_else(|| {
                        invalid_row(format!("{component}/{key}: span length overflow"))
                    })?;
                    span_ends.push(acc);
                }

                let mut unique_ids = row_ids.to_vec();
                unique_ids.sort_unstable();
                unique_ids.dedup();
                let already_unique_sorted = unique_ids.len() == row_ids.len()
                    && row_ids.windows(2).all(|w| w[0] < w[1]);

                let mut locs = Vec::with_capacity(unique_ids.len());
                for &id in &unique_ids {
                    let row_offset = id.checked_mul(row_bytes).ok_or_else(|| {
                        invalid_row(format!("{component}/{key}: row_id {id} offset overflows"))
                    })?;
                    let span_idx = span_ends.partition_point(|&end| end <= row_offset);
                    let span = base_spans.get(span_idx).ok_or_else(|| {
                        invalid_row(format!(
                            "{component}/{key}: row_id {id} offset {row_offset} outside spans"
                        ))
                    })?;
                    let span_start = if span_idx == 0 { 0 } else { span_ends[span_idx - 1] };
                    let chunk_offset = span
                        .start
                        .checked_add(row_offset - span_start)
                        .ok_or_else(|| invalid_row(format!("{component}/{key}: chunk offset overflow")))?;
                    let chunk = u64::try_from(span.chunk)
                        .map_err(|_| invalid_row(format!("{component}/{key}: chunk index overflows")))?;
                    locs.push(Location {
                        chunk,
                        offset: chunk_offset,
                        length: row_bytes,
                    });
                }

                let unique_bytes = unique_ids
                    .len()
                    .checked_mul(row_bytes_usize)
                    .ok_or_else(|| invalid_row(format!("{component}/{key}: buffer size overflows")))?;
                let mut unique_buf = vec![0u8; unique_bytes];
                {
                    let mut targets: Vec<(&Location, &mut [u8])> = locs
                        .iter()
                        .zip(unique_buf.chunks_exact_mut(row_bytes_usize))
                        .collect();
                    self.read_targets_host_for_component(&mut targets, Some(component))?;
                }
                if already_unique_sorted {
                    return Ok(unique_buf);
                }

                let mut out = vec![0u8; total_out_bytes];
                for (i, &id) in row_ids.iter().enumerate() {
                    let u_idx = unique_ids.binary_search(&id).map_err(|_| {
                        invalid_row(format!("{component}/{key}: missing deduplicated row_id {id}"))
                    })?;
                    let src_off = u_idx * row_bytes_usize;
                    let dst_off = i * row_bytes_usize;
                    out[dst_off..dst_off + row_bytes_usize]
                        .copy_from_slice(&unique_buf[src_off..src_off + row_bytes_usize]);
                }
                Ok(out)
            }
            Body::Encoded { .. } => {
                let decoded = self.read(component, key)?;
                let decoded_len = decoded.len() as u64;
                let row_bytes = match known_row_bytes {
                    Some(rb) if num_rows.checked_mul(rb) == Some(decoded_len) => rb,
                    None if num_rows > 0 && decoded_len.is_multiple_of(num_rows) => {
                        decoded_len / num_rows
                    }
                    _ => {
                        return Err(invalid_row(format!(
                            "{component}/{key}: decoded length {decoded_len} disagrees with {num_rows} rows"
                        )));
                    }
                };
                let row_bytes_usize = usize::try_from(row_bytes)
                    .map_err(|_| invalid_row(format!("{component}/{key}: row size overflows")))?;
                let total_out_bytes = row_ids
                    .len()
                    .checked_mul(row_bytes_usize)
                    .ok_or_else(|| invalid_row(format!("{component}/{key}: output size overflows")))?;
                let mut out = vec![0u8; total_out_bytes];
                for (i, &id) in row_ids.iter().enumerate() {
                    let src_off = usize::try_from(id)
                        .ok()
                        .and_then(|r| r.checked_mul(row_bytes_usize))
                        .ok_or_else(|| invalid_row(format!("{component}/{key}: row_id {id} overflows")))?;
                    let dst_off = i * row_bytes_usize;
                    out[dst_off..dst_off + row_bytes_usize]
                        .copy_from_slice(&decoded[src_off..src_off + row_bytes_usize]);
                }
                Ok(out)
            }
        }
    }

    /// A tensor's logical bytes, in its dtype: encoded parts go through the pure-Rust reference
    /// decoder ([`cozytensors::format::decode`]).
    pub fn read(&self, component: &str, key: &str) -> Result<Vec<u8>> {
        let tensor = self.tensor(component, key)?;
        let raw = |at: &Location| {
            let mut buf = vec![0; at.length as usize];
            self.read_targets_host_for_component(&mut [(at, &mut buf)], Some(component))
                .map(|_| buf)
        };
        match &tensor.body {
            Body::Data(at) => raw(at),
            Body::Encoded { encoding, parts } => {
                let bytes = parts
                    .iter()
                    .map(|p| raw(&p.at()))
                    .collect::<Result<Vec<_>>>()?;
                let views: BTreeMap<&str, PartBytes<'_>> = parts
                    .iter()
                    .zip(&bytes)
                    .map(|(p, b)| {
                        let view = PartBytes {
                            dtype: &p.dtype,
                            shape: &p.shape,
                            bytes: b,
                        };
                        (p.role.as_str(), view)
                    })
                    .collect();
                Ok(decode(&tensor.dtype, &tensor.shape, encoding, &views)?)
            }
        }
    }
}

/// Reads a thin `.cozytensors` header using bounded CBOR framing (`MAX_DOCUMENT`), refusing
/// complete portable archives with trailing embedded payload without reading them into memory.
fn read_thin_header(path: &Path) -> Result<(ObjectRef, Header)> {
    let (file, bytes, parsed) = super::file::header(path)?;
    let file_len = file.metadata().map_err(fail("stat", path))?.len();
    if file_len > bytes.len() as u64 {
        return Err(invalid(
            path,
            format!(
                "complete portable .cozytensors file ({file_len} bytes, {} byte header) has embedded payload; \
                 open it with Client::open or admit it with Store::admit_file instead of Checkpoint::folder",
                bytes.len()
            ),
        ));
    }
    Ok((ObjectRef::of(&bytes), parsed))
}

/// One of a memory view's own objects as a file: written inside its owning store and unlinked at
/// once on Unix (or opened `FILE_FLAG_DELETE_ON_CLOSE` on Windows), so this descriptor is the
/// only way to it and it is gone when that closes.
fn frozen(store: &Store, bytes: &[u8]) -> Result<File> {
    frozen_in_dir(&store.root().join("tmp"), bytes)
}

fn frozen_in_dir(dir: &Path, bytes: &[u8]) -> Result<File> {
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".tensorfs-view-{}-{n}", std::process::id()));
        let mut opts = fs::OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x0000_0100;
            const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
            opts.custom_flags(FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_TEMPORARY);
        }
        let mut file = match opts.open(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(fail("create", &path)(e)),
        };
        #[cfg(not(windows))]
        let _ = fs::remove_file(&path);
        file.write_all(bytes).map_err(fail("write", &path))?;
        file.seek(SeekFrom::Start(0)).map_err(fail("seek", &path))?;
        return Ok(file);
    }
}

fn absent(component: &str, key: &str) -> super::Error {
    format::Error::Invalid(format!("no tensor {component}/{key}")).into()
}

/// A folder's copy of `object`, when it has one of its length.
#[cfg(feature = "net")]
fn verification_open(path: &Path) -> Result<Option<File>> {
    match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(fail("open", path)(error)),
    }
}

fn folder_file(dir: &Path, object: &ObjectRef) -> Result<Option<File>> {
    let path = dir.join(CHUNKS_DIR).join(&object.sha256);
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(fail("open", &path)(e)),
    };
    let length = file.metadata().map_err(fail("stat", &path))?.len();
    if length != object.length {
        return Err(Error::Mismatch {
            expected: object.clone(),
            got: format!("{length} bytes at {}", path.display()),
        });
    }
    Ok(Some(file))
}

/// Compute a deterministic SHA-256 fingerprint over the sorted weighted tensors of `component`
/// in `checkpoint` ONLY — strictly excluding tokenizer/processor/chat-template assets,
/// `component.config`, `component.class`, and checkpoint header metadata.
pub fn component_weights_fingerprint(checkpoint: &Checkpoint, component: &str) -> Result<String> {
    Ok(cozytensors::store::component_weights_fingerprint_header(
        checkpoint.header(),
        component,
    )?)
}

/// Whether a weightless checkpoint component holds companion tokenizer/processor/scheduler
/// metadata or vocabulary assets needed when running weighted components of the same checkpoint
/// (e.g. `processor` carrying `tokenizer.json`/`tokenizer_config.json`/`vocab.json`/`merges.txt`/
/// `chat_template.jinja` alongside `text_encoder`, or `tokenizer`/`scheduler` alongside
/// `transformer`).
fn is_companion_asset_component(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "processor"
            | "tokenizer"
            | "tokenizer_2"
            | "tokenizer_3"
            | "t5_tokenizer"
            | "tokenizer_config"
            | "scheduler"
            | "feature_extractor"
            | "image_processor"
    ) || lower.starts_with("tokenizer")
        || lower.ends_with("_tokenizer")
        || lower.starts_with("processor")
        || lower.ends_with("_processor")
}

/// The chunks the tensors of `components` (every component when `None`) live in, then their
/// assets — plus sibling weightless companion tokenizer/processor/scheduler assets when specific
/// components are selected; each once.
/// Expand a non-empty partial component selection to include any companion weightless asset
/// components (tokenizer, processor, scheduler, etc.) that [`wanted`] automatically fetches
/// alongside those components, filtering out names absent from `header`.
///
/// Returns an empty vector when `components` is empty (meaning the whole checkpoint).
pub fn wanted_components(header: &Header, components: &[String]) -> Vec<String> {
    if components.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(components.len());
    for name in components {
        if header.component(name).is_some() && !out.iter().any(|existing| existing == name) {
            out.push(name.clone());
        }
    }
    if !out.is_empty() {
        for c in header.components() {
            if c.tensors.is_empty()
                && !c.assets.is_empty()
                && is_companion_asset_component(&c.name)
                && !out.iter().any(|existing| existing == &c.name)
            {
                out.push(c.name.clone());
            }
        }
    }
    out
}

pub fn wanted(header: &Header, components: Option<&[String]>) -> Result<Vec<ObjectRef>> {
    select_objects(header, components, true)
}

/// Resolve a consumer's complete declaration, including any named asset components.
/// No inference by filename or sibling name. None selects the full header, Some(&[]) only metadata.
pub fn wanted_exact(header: &Header, components: Option<&[String]>) -> Result<Vec<ObjectRef>> {
    select_objects(header, components, false)
}

fn select_objects(header: &Header, components: Option<&[String]>, legacy_companions: bool) -> Result<Vec<ObjectRef>> {
    let picked: Vec<&Component> = match components {
        None => header.components().iter().collect(),
        Some(names) => {
            let mut out = Vec::new();
            for name in names {
                match header.component(name) {
                    Some(c) => out.push(c),
                    None => {
                        let has: Vec<&str> =
                            header.components().iter().map(|c| c.name.as_str()).collect();
                        return Err(Error::Absent(format!("component {name:?} (has {has:?})")));
                    }
                }
            }
            if legacy_companions && !out.is_empty() {
                for c in header.components() {
                    if c.tensors.is_empty()
                        && !c.assets.is_empty()
                        && is_companion_asset_component(&c.name)
                        && !out.iter().any(|existing| existing.name == c.name)
                    {
                        out.push(c);
                    }
                }
            }
            out
        }
    };
    let mut chunks = std::collections::BTreeSet::new();
    let mut assets = Vec::new();
    for c in picked {
        for t in &c.tensors {
            for (_, at) in t.locations() {
                chunks.extend(header.spans(&at).into_iter().map(|s| s.chunk));
            }
        }
        assets.extend(c.assets.values().cloned());
    }
    let mut out: Vec<ObjectRef> = chunks.into_iter().map(|i| header.chunks[i].clone()).collect();
    out.extend(assets);
    let mut seen = std::collections::HashMap::with_capacity(out.len());
    let mut unique = Vec::with_capacity(out.len());
    for object in out {
        match seen.insert(object.sha256.clone(), object.length) {
            Some(prior) if prior != object.length => {
                return Err(format::Error::Invalid(format!("conflicting lengths for {}", object.id())).into());
            }
            None => unique.push(object),
            Some(_) => {}
        }
    }
    Ok(unique)
}

/// Resolve the deduplicated union of [`ObjectRef`]s required by `selections`, spanning ONLY:
/// - chunk blobs covered by included / non-excluded tensors,
/// - requested component assets, and
/// - requested repository side-files from `repo_files`.
pub fn wanted_filtered(
    header: &Header,
    repo_files: Option<&BTreeMap<String, ObjectRef>>,
    selections: &[Selection],
) -> Result<Vec<ObjectRef>> {
    let mut seen: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    let mut unique: Vec<ObjectRef> = Vec::new();
    let mut add = |object: &ObjectRef| -> Result<()> {
        match seen.insert(object.sha256.clone(), object.length) {
            Some(prior) if prior != object.length => {
                return Err(format::Error::Invalid(format!(
                    "conflicting lengths for {}",
                    object.id()
                ))
                .into());
            }
            None => unique.push(object.clone()),
            Some(_) => {}
        }
        Ok(())
    };

    for selection in selections {
        match selection {
            Selection::All => {
                for object in header.objects() {
                    add(object)?;
                }
            }
            Selection::MetadataOnly => {}
            Selection::ExactComponents(components) => {
                for object in wanted_exact(header, Some(components))? {
                    add(&object)?;
                }
            }
            Selection::Components(components) => {
                for object in wanted(header, Some(components))? {
                    add(&object)?;
                }
            }
            Selection::ComponentFilter {
                component,
                include,
                exclude,
                include_assets,
            } => {
                let comp = header.component(component).ok_or_else(|| {
                    let has: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
                    Error::Absent(format!("component {component:?} (has {has:?})"))
                })?;
                let mut chunks = std::collections::BTreeSet::new();
                for tensor in &comp.tensors {
                    let included = match include {
                        None => true,
                        Some(patterns) => patterns
                            .iter()
                            .any(|pat| tensor_key_matches_pattern(&tensor.key, pat)),
                    };
                    if !included {
                        continue;
                    }
                    let excluded = exclude
                        .iter()
                        .any(|pat| tensor_key_matches_pattern(&tensor.key, pat));
                    if excluded {
                        continue;
                    }
                    for (_, at) in tensor.locations() {
                        chunks.extend(header.spans(&at).into_iter().map(|s| s.chunk));
                    }
                }
                for chunk_idx in chunks {
                    add(&header.chunks[chunk_idx])?;
                }
                if *include_assets {
                    for asset in comp.assets.values() {
                        add(asset)?;
                    }
                }
            }
            Selection::RepoFiles { paths } => {
                for path in paths {
                    let Some(object) = repo_files.and_then(|files| files.get(path)) else {
                        return Err(Error::Absent(format!("repo file {path:?}")));
                    };
                    add(object)?;
                }
            }
            Selection::Tensors { component, keys } => {
                if header.component(component).is_none() {
                    let has: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
                    return Err(Error::Absent(format!("component {component:?} (has {has:?})")));
                }
                for key in keys {
                    let tensor = header.tensor(component, key).ok_or_else(|| absent(component, key))?;
                    for (_, at) in tensor.locations() {
                        for span in header.spans(&at) {
                            add(&header.chunks[span.chunk])?;
                        }
                    }
                }
            }
            Selection::Part {
                component,
                key,
                role,
                range,
            } => {
                let tensor = header.tensor(component, key).ok_or_else(|| absent(component, key))?;
                if role.is_none() && range.is_some() && matches!(&tensor.body, Body::Encoded { .. }) {
                    return Err(format::Error::Invalid(
                        "an encoded raw byte range needs an explicit stored part role".into(),
                    )
                    .into());
                }
                let mut matched = false;
                for (name, location) in tensor.locations() {
                    if role.as_deref().is_some_and(|wanted_role| wanted_role != name) {
                        continue;
                    }
                    matched = true;
                    let range = range.clone().unwrap_or(0..location.length);
                    if range.start > range.end || range.end > location.length {
                        return Err(format::Error::Invalid(format!(
                            "{component}/{key}#{name}: range exceeds part length"
                        ))
                        .into());
                    }
                    let mut offset = 0;
                    for span in header.spans(&location) {
                        if range.start < offset + span.length && range.end > offset {
                            add(&header.chunks[span.chunk])?;
                        }
                        offset += span.length;
                    }
                }
                if !matched {
                    return Err(Error::Absent(format!(
                        "tensor part {component}/{key}#{role:?}"
                    )));
                }
            }
            Selection::Assets { component, names } => {
                let comp = header.component(component).ok_or_else(|| {
                    let has: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
                    Error::Absent(format!("component {component:?} (has {has:?})"))
                })?;
                match names {
                    None => {
                        for asset in comp.assets.values() {
                            add(asset)?;
                        }
                    }
                    Some(names) => {
                        for name in names {
                            let asset = comp
                                .assets
                                .get(name)
                                .ok_or_else(|| Error::Absent(format!("asset {component}/{name}")))?;
                            add(asset)?;
                        }
                    }
                }
            }
        }
    }

    Ok(unique)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::Value as FormatValue;
    use crate::format::{ClassRef, Dtype, Tensor};
    use std::io::Write;

    #[test]
    fn folder_rejects_complete_portable_file_without_oom_and_accepts_thin_header() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Real complete portable `.cozytensors` file (header + padded payload).
        let portable = dir.path().join("complete.cozytensors");
        let (header, weights, _, _) = super::super::file::tests::complete(&portable);
        let err = Checkpoint::folder(&portable, None).unwrap_err().to_string();
        assert!(
            err.contains("Store::admit_file") && err.contains("Client::open"),
            "expected actionable complete-file refusal, got: {err}"
        );

        // 2. Sparse 20 GiB file starting with a valid header CBOR: must refuse without OOM!
        let giant = dir.path().join("giant.cozytensors");
        let header_bytes = header.to_cbor().unwrap();
        {
            let mut f = File::create(&giant).unwrap();
            f.write_all(&header_bytes).unwrap();
            f.set_len(20u64 << 30).unwrap();
        }
        let err = Checkpoint::folder(&giant, None).unwrap_err().to_string();
        assert!(
            err.contains("Store::admit_file"),
            "giant portable file must be rejected cleanly via bounded header read, got: {err}"
        );

        // 3. Thin header file beside `chunks/<sha256>` opens cleanly and reads tensor bytes.
        let thin_dir = dir.path().join("thin");
        fs::create_dir_all(thin_dir.join(CHUNKS_DIR)).unwrap();
        let thin_header = thin_dir.join("model.cozytensors");
        fs::write(&thin_header, &header_bytes).unwrap();
        fs::write(thin_dir.join(CHUNKS_DIR).join(&header.chunks[0].sha256), &weights).unwrap();

        let ck = Checkpoint::folder(&thin_header, None).unwrap();
        assert_eq!(ck.read("model", "weight").unwrap(), weights);
        let ck_dir = Checkpoint::folder(&thin_dir, None).unwrap();
        assert_eq!(ck_dir.read("model", "weight").unwrap(), weights);
    }

    #[test]
    fn checkpoint_by_digest_validates_hex_and_opens_blob() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());
        let (header, weights, _, _) = super::super::file::tests::complete(&dir.path().join("src.cozytensors"));
        let _chunk = store.put_bytes(&weights).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        // Rejects malformed / uppercase / prefixed digests.
        assert!(store.checkpoint_by_digest("not-a-digest").is_err());
        assert!(store.checkpoint_by_digest(&header_ref.sha256.to_uppercase()).is_err());
        assert!(store.checkpoint_by_digest(&format!("sha256:{}", header_ref.sha256)).is_err());
        assert!(matches!(
            store.checkpoint_by_digest(&"0".repeat(64)),
            Err(Error::Absent(_))
        ));

        // Opens cleanly by strict lowercase 64-hex digest.
        let ck = store.checkpoint_by_digest(&header_ref.sha256).unwrap();
        assert_eq!(ck.id(), &header_ref);
        assert_eq!(ck.read("model", "weight").unwrap(), weights);
    }

    #[test]
    fn read_targets_host_batches_multiple_locations_and_spans() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());

        // Two chunks (12 KiB and 8 KiB) with distinct deterministic byte patterns.
        let c0: Vec<u8> = (0u32..12288).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let c1: Vec<u8> = (0u32..8192).map(|i| ((i * 13 + 11) % 241) as u8).collect();
        let o0 = store.put_bytes(&c0).unwrap();
        let o1 = store.put_bytes(&c1).unwrap();

        let l_a = Location { chunk: 0, offset: 0, length: 4096 };
        let l_b = Location { chunk: 0, offset: 4096, length: 4096 };
        // Cross-chunk spanning location (4 KiB aligned): last 4096 bytes of chunk 0 + first 2048 bytes of chunk 1.
        let l_cross = Location { chunk: 0, offset: 8192, length: 6144 };
        let l_c = Location { chunk: 1, offset: 4096, length: 4096 };

        let component = Component {
            name: "m".into(),
            class: ClassRef::new("test", "1", "Batch"),
            config: Default::default(),
            tensors: vec![
                Tensor { key: "a".into(), dtype: Dtype::U8, shape: vec![4096], body: Body::Data(l_a) },
                Tensor { key: "b".into(), dtype: Dtype::U8, shape: vec![4096], body: Body::Data(l_b) },
                Tensor { key: "cross".into(), dtype: Dtype::U8, shape: vec![6144], body: Body::Data(l_cross) },
                Tensor { key: "c".into(), dtype: Dtype::U8, shape: vec![4096], body: Body::Data(l_c) },
            ],
            ..Default::default()
        };
        let header = Header::new(vec![o0, o1], None, vec![component], BTreeMap::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        // Empty batch is a no-op.
        ck.read_targets_host(&mut []).unwrap();

        // Batched read in unsorted order across both chunks + cross-chunk span.
        let mut buf_c = vec![0u8; 4096];
        let mut buf_a = vec![0u8; 4096];
        let mut buf_cross = vec![0u8; 6144];
        let mut buf_b = vec![0u8; 4096];
        ck.read_targets_host(&mut [
            (&l_c, &mut buf_c),
            (&l_a, &mut buf_a),
            (&l_cross, &mut buf_cross),
            (&l_b, &mut buf_b),
        ])
        .unwrap();

        assert_eq!(buf_a, &c0[0..4096]);
        assert_eq!(buf_b, &c0[4096..8192]);
        assert_eq!(&buf_cross[..4096], &c0[8192..12288]);
        assert_eq!(&buf_cross[4096..], &c1[0..2048]);
        assert_eq!(buf_c, &c1[4096..8192]);

        // Mismatched buffer length and out-of-bounds location return errors without panicking.
        let mut wrong = vec![0u8; 10];
        assert!(ck.read_targets_host(&mut [(&l_a, &mut wrong)]).is_err());
        let oob = Location { chunk: 99, offset: 0, length: 16 };
        let mut oob_buf = vec![0u8; 16];
        assert!(ck.read_targets_host(&mut [(&oob, &mut oob_buf)]).is_err());
    }

    #[test]
    fn read_targets_host_parallel_chunk_reads_match_single_threaded_byte_exact() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());

        // Two multi-MiB chunks (6 MiB + 4 MiB = 10 MiB total, exceeding both the 2 MiB parallel
        // threshold and the 4 MiB sub-span split cap) with non-repeating deterministic patterns.
        let mib = 1024usize * 1024;
        let c0: Vec<u8> = (0..(6 * mib))
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 7).wrapping_mul(17) ^ 0x5A) & 0xFF) as u8)
            .collect();
        let c1: Vec<u8> = (0..(4 * mib))
            .map(|i| ((i.wrapping_mul(47) ^ (i >> 9).wrapping_mul(29) ^ 0xC3) & 0xFF) as u8)
            .collect();
        let o0 = store.put_bytes(&c0).unwrap();
        let o1 = store.put_bytes(&c1).unwrap();

        // Large single-span tensor (5 MiB in chunk 0 -> exercises intra-span splitting),
        // cross-chunk spanning tensor (1 MiB tail of chunk 0 + 2 MiB head of chunk 1),
        // and trailing tensor (2 MiB in chunk 1).
        let l_big = Location { chunk: 0, offset: 0, length: (5 * mib) as u64 };
        let l_cross = Location { chunk: 0, offset: (5 * mib) as u64, length: (3 * mib) as u64 };
        let l_tail = Location { chunk: 1, offset: (2 * mib) as u64, length: (2 * mib) as u64 };

        let component = Component {
            name: "te".into(),
            class: ClassRef::new("test", "1", "ParallelBatch"),
            config: Default::default(),
            tensors: vec![
                Tensor { key: "big".into(), dtype: Dtype::U8, shape: vec![(5 * mib) as u64], body: Body::Data(l_big) },
                Tensor { key: "cross".into(), dtype: Dtype::U8, shape: vec![(3 * mib) as u64], body: Body::Data(l_cross) },
                Tensor { key: "tail".into(), dtype: Dtype::U8, shape: vec![(2 * mib) as u64], body: Body::Data(l_tail) },
            ],
            ..Default::default()
        };
        let header = Header::new(vec![o0, o1], None, vec![component], BTreeMap::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        let read_with = |workers: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut big = vec![0u8; 5 * mib];
            let mut cross = vec![0u8; 3 * mib];
            let mut tail = vec![0u8; 2 * mib];
            // Pass in unsorted order to exercise sorting + parallel bucket partitioning.
            ck.read_targets_host_for_component_with_workers(
                &mut [
                    (&l_tail, &mut tail),
                    (&l_big, &mut big),
                    (&l_cross, &mut cross),
                ],
                Some("te"),
                workers,
            )
            .unwrap();
            (big, cross, tail)
        };

        let expected = read_with(1);
        assert_eq!(expected.0, &c0[0..5 * mib]);
        assert_eq!(&expected.1[..mib], &c0[5 * mib..6 * mib]);
        assert_eq!(&expected.1[mib..], &c1[0..2 * mib]);
        assert_eq!(expected.2, &c1[2 * mib..4 * mib]);

        for workers in [2usize, 4, 8] {
            let got = read_with(workers);
            assert_eq!(got.0, expected.0, "big tensor mismatch at workers={workers}");
            assert_eq!(got.1, expected.1, "cross tensor mismatch at workers={workers}");
            assert_eq!(got.2, expected.2, "tail tensor mismatch at workers={workers}");
        }

        // Public `read_targets_host` entry point must also match byte-for-byte.
        let mut pub_big = vec![0u8; 5 * mib];
        let mut pub_cross = vec![0u8; 3 * mib];
        let mut pub_tail = vec![0u8; 2 * mib];
        ck.read_targets_host(&mut [
            (&l_cross, &mut pub_cross),
            (&l_tail, &mut pub_tail),
            (&l_big, &mut pub_big),
        ])
        .unwrap();
        assert_eq!(pub_big, expected.0);
        assert_eq!(pub_cross, expected.1);
        assert_eq!(pub_tail, expected.2);
    }

    #[test]
    fn component_weights_fingerprint_ignores_metadata_and_assets_and_detects_weight_changes() {
        use crate::format::{Encoding, Metadata, Part};

        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());

        let w0 = store.put_bytes(&[1u8; 64]).unwrap();
        let w1 = store.put_bytes(&[2u8; 64]).unwrap();
        let w_extra = store.put_bytes(&[9u8; 32]).unwrap();
        let tok_a = store.put_bytes(b"{\"chat_template\": \"template-a\"}").unwrap();
        let tok_b = store.put_bytes(b"{\"chat_template\": \"template-b-different\"}").unwrap();
        let jinja_b = store.put_bytes(b"{% for m in messages %}{{ m }}{% endfor %}").unwrap();

        // Checkpoint A: tensors in order [a, b], tokenizer_config A, header metadata A, chunks [w0, w1].
        let mut assets_a = BTreeMap::new();
        assets_a.insert("tokenizer_config.json".into(), tok_a);
        let mut meta_a: Metadata = BTreeMap::new();
        meta_a.insert("source".into(), FormatValue::Str("dreamfast/qwen3-vl-4b-heretic".into()));
        let comp_a = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.50.0", "Qwen3VLModel"),
            config: [("chat_template".into(), serde_json::json!("a"))].into_iter().collect(),
            tensors: vec![
                Tensor {
                    key: "layers.0.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
                },
                Tensor {
                    key: "layers.1.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 1, offset: 0, length: 64 }),
                },
            ],
            assets: assets_a,
            config_file: None,
        };
        let hdr_a = Header::new(vec![w0.clone(), w1.clone()], None, vec![comp_a], meta_a).unwrap();
        let ck_a = store.checkpoint(&store.put_bytes(&hdr_a.to_cbor().unwrap()).unwrap()).unwrap();

        // Checkpoint B: IDENTICAL weights, but:
        // - tensors listed in reverse order [b, a]
        // - extra unrelated chunk prepended so chunk indices shifted (0->1, 1->2)!
        // - completely different tokenizer/chat_template assets, processor sibling component,
        //   component.config, component.class, and Header::metadata!
        let mut assets_b = BTreeMap::new();
        assets_b.insert("tokenizer_config.json".into(), tok_b);
        assets_b.insert("chat_template.jinja".into(), jinja_b);
        let mut meta_b: Metadata = BTreeMap::new();
        meta_b.insert("source".into(), FormatValue::Str("bria/qwen3-vl-4b-fibo".into()));
        let comp_b = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.51.0", "Qwen3VLForConditionalGeneration"),
            config: [("chat_template".into(), serde_json::json!("b"))].into_iter().collect(),
            tensors: vec![
                Tensor {
                    key: "layers.1.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 2, offset: 0, length: 64 }),
                },
                Tensor {
                    key: "layers.0.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 1, offset: 0, length: 64 }),
                },
            ],
            assets: assets_b,
            config_file: Some("alt_config.json".into()),
        };
        let proc_comp = Component {
            name: "processor".into(),
            class: ClassRef::new("transformers", "4.51.0", "Qwen3VLProcessor"),
            ..Default::default()
        };
        let hdr_b = Header::new(
            vec![w_extra.clone(), w0.clone(), w1.clone()],
            None,
            vec![comp_b, proc_comp],
            meta_b,
        )
        .unwrap();
        let ck_b = store.checkpoint(&store.put_bytes(&hdr_b.to_cbor().unwrap()).unwrap()).unwrap();

        assert_ne!(
            ck_a.id().sha256,
            ck_b.id().sha256,
            "checkpoint header digests must differ"
        );
        let fp_a = component_weights_fingerprint(&ck_a, "text_encoder").unwrap();
        let fp_b = component_weights_fingerprint(&ck_b, "text_encoder").unwrap();
        assert_eq!(fp_a.len(), 64);
        assert_eq!(
            fp_a, fp_b,
            "identical weight tensors with different tokenizer/chat-template metadata & chunk indices must share the exact same weights fingerprint"
        );

        // Checkpoint C: different weight bytes -> MUST produce a distinct fingerprint!
        let w1_diff = store.put_bytes(&[3u8; 64]).unwrap();
        let comp_c = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.50.0", "Qwen3VLModel"),
            tensors: vec![
                Tensor {
                    key: "layers.0.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 0, offset: 0, length: 64 }),
                },
                Tensor {
                    key: "layers.1.weight".into(),
                    dtype: Dtype::BF16,
                    shape: vec![4, 8],
                    body: Body::Data(Location { chunk: 1, offset: 0, length: 64 }),
                },
            ],
            ..Default::default()
        };
        let hdr_c = Header::new(vec![w0.clone(), w1_diff], None, vec![comp_c], BTreeMap::new()).unwrap();
        let ck_c = store.checkpoint(&store.put_bytes(&hdr_c.to_cbor().unwrap()).unwrap()).unwrap();
        let fp_c = component_weights_fingerprint(&ck_c, "text_encoder").unwrap();
        assert_ne!(fp_a, fp_c, "distinct weight bytes must produce distinct fingerprint");

        // Checkpoint D: encoded tensor scheme/parts are included in the fingerprint!
        let w_enc = store.put_bytes(&[1u8; 8192]).unwrap();
        let enc_comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("test", "1", "Enc"),
            tensors: vec![Tensor {
                key: "layers.0.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![4, 8],
                body: Body::Encoded {
                    encoding: Encoding {
                        scheme: "int8.convrot".into(),
                        params: [("block_size".into(), FormatValue::Int(32))].into_iter().collect(),
                    },
                    parts: vec![
                        Part {
                            role: "data".into(),
                            dtype: Dtype::I8,
                            shape: vec![4, 8],
                            chunk: 0,
                            offset: 0,
                            length: 32,
                        },
                        Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![4],
                            chunk: 0,
                            offset: 4096,
                            length: 16,
                        },
                    ],
                },
            }],
            ..Default::default()
        };
        let hdr_d = Header::new(vec![w_enc], None, vec![enc_comp], BTreeMap::new()).unwrap();
        let ck_d = store.checkpoint(&store.put_bytes(&hdr_d.to_cbor().unwrap()).unwrap()).unwrap();
        let fp_d = component_weights_fingerprint(&ck_d, "text_encoder").unwrap();
        assert_ne!(fp_a, fp_d);

        // Missing component returns Err.
        assert!(component_weights_fingerprint(&ck_a, "nonexistent").is_err());

        // Empty-tensor component (e.g. processor / metadata-only stub) MUST return Err rather
        // than a constant colliding hash!
        assert!(
            component_weights_fingerprint(&ck_b, "processor").is_err(),
            "empty-tensor component must be rejected to prevent hash collisions"
        );
    }

    #[test]
    fn wanted_includes_weightless_companion_tokenizer_and_processor_assets() {
        let fake_obj = |tag: u8, len: u64| ObjectRef {
            sha256: format!("{tag:02x}").repeat(32),
            length: len,
        };
        let te_chunk = fake_obj(0x11, 4096);
        let dit_chunk = fake_obj(0x22, 8192);
        let tok_json = fake_obj(0x33, 2048);
        let proc_cfg = fake_obj(0x44, 512);
        let sched_cfg = fake_obj(0x55, 256);
        let extra_asset = fake_obj(0x66, 128);

        let header = Header::new(
            vec![te_chunk.clone(), dit_chunk.clone()],
            None,
            vec![
                Component {
                    name: "text_encoder".into(),
                    class: ClassRef::new("transformers", "5", "Qwen3VLForConditionalGeneration"),
                    tensors: vec![Tensor {
                        key: "model.embed_tokens.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location {
                            chunk: 0,
                            offset: 0,
                            length: 32,
                        }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("diffusers", "0", "Transformer2DModel"),
                    tensors: vec![Tensor {
                        key: "blocks.0.weight".into(),
                        dtype: Dtype::BF16,
                        shape: vec![4, 4],
                        body: Body::Data(Location {
                            chunk: 1,
                            offset: 0,
                            length: 32,
                        }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "tokenizer".into(),
                    class: ClassRef::new("transformers", "5", "Tokenizer"),
                    assets: [("tokenizer.json".into(), tok_json.clone())]
                        .into_iter()
                        .collect(),
                    ..Default::default()
                },
                Component {
                    name: "processor".into(),
                    class: ClassRef::new("transformers", "5", "Processor"),
                    assets: [("chat_template.jinja".into(), proc_cfg.clone())]
                        .into_iter()
                        .collect(),
                    ..Default::default()
                },
                Component {
                    name: "scheduler".into(),
                    class: ClassRef::new("diffusers", "0", "Scheduler"),
                    assets: [("scheduler_config.json".into(), sched_cfg.clone())]
                        .into_iter()
                        .collect(),
                    ..Default::default()
                },
                Component {
                    name: "misc_weights_metadata".into(),
                    class: ClassRef::new("custom", "1", "Misc"),
                    assets: [("notes.txt".into(), extra_asset.clone())]
                        .into_iter()
                        .collect(),
                    ..Default::default()
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();

        let te_only = wanted(&header, Some(&["text_encoder".to_string()])).unwrap();
        assert!(te_only.contains(&te_chunk), "text_encoder weights must be included");
        assert!(te_only.contains(&tok_json), "companion tokenizer asset must be included");
        assert!(te_only.contains(&proc_cfg), "companion processor asset must be included");
        assert!(te_only.contains(&sched_cfg), "companion scheduler asset must be included");
        assert!(!te_only.contains(&dit_chunk), "unselected weighted sibling must be excluded");
        assert!(!te_only.contains(&extra_asset), "non-companion asset component must be excluded");

        let dit_only = wanted(&header, Some(&["transformer".to_string()])).unwrap();
        assert!(dit_only.contains(&dit_chunk), "transformer weights must be included");
        assert!(dit_only.contains(&tok_json), "companion tokenizer asset must be included");
        assert!(dit_only.contains(&sched_cfg), "companion scheduler asset must be included");
        assert!(!dit_only.contains(&te_chunk), "unselected text_encoder must be excluded");

        // Consumer-owned declarations keep unrelated assets out of the working set.
        assert_eq!(wanted_exact(&header, Some(&["transformer".into()])).unwrap(), [dit_chunk]);
        let explicit = wanted_exact(&header, Some(&["text_encoder".into(), "tokenizer".into(), "tokenizer".into()])).unwrap();
        assert_eq!(explicit, [te_chunk, tok_json]);
        assert!(wanted_exact(&header, Some(&["text_encoder".into(), "missing".into()])).is_err());
        assert!(wanted_exact(&header, Some(&[])).unwrap().is_empty());

        // Explicit empty selection stays empty; absent component still errors.
        assert!(wanted(&header, Some(&[])).unwrap().is_empty());
        assert!(matches!(
            wanted(&header, Some(&["nonexistent".to_string()])),
            Err(Error::Absent(_))
        ));
    }

    #[test]
    fn read_through_fetches_owning_component_for_chunks_and_assets_and_respects_strict_offline() {
        use std::sync::Mutex;

        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());

        let fl2va_bytes: Vec<u8> = (0u32..4096).map(|i| ((i * 3 + 1) % 251) as u8).collect();
        let ref2va_bytes: Vec<u8> = (0u32..4096).map(|i| ((i * 5 + 7) % 241) as u8).collect();
        let tok_bytes = b"{\"version\":\"1.0\",\"model\":{\"vocab\":{\"hello\":1}}}".to_vec();

        // Only `transformer` (chunk 0) is pre-populated locally; `transformer_ref` (chunk 1) and
        // companion `tokenizer/tokenizer.json` are absent on disk.
        let c_fl2va = store.put_bytes(&fl2va_bytes).unwrap();
        let c_ref2va = ObjectRef::of(&ref2va_bytes);
        let a_tok = ObjectRef::of(&tok_bytes);

        let mut tok_assets = BTreeMap::new();
        tok_assets.insert("tokenizer.json".into(), a_tok.clone());

        let header = Header::new(
            vec![c_fl2va.clone(), c_ref2va.clone()],
            None,
            vec![
                Component {
                    name: "transformer".into(),
                    class: ClassRef::new("diffusers", "0", "Transformer"),
                    tensors: vec![Tensor {
                        key: "block.0.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "transformer_ref".into(),
                    class: ClassRef::new("diffusers", "0", "TransformerRef"),
                    tensors: vec![Tensor {
                        key: "ref_block.0.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 4096 }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "tokenizer".into(),
                    class: ClassRef::new("transformers", "5", "Tokenizer"),
                    tensors: vec![],
                    assets: tok_assets,
                    ..Default::default()
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        // 1. Default `StrictOffline` returns `Error::Absent` for missing chunk, asset, and ensure.
        let offline = store.checkpoint(&header_ref).unwrap();
        assert!(matches!(offline.residency_policy(), ResidencyPolicy::StrictOffline));
        assert_eq!(offline.read("transformer", "block.0.weight").unwrap(), fl2va_bytes);
        assert!(matches!(
            offline.read("transformer_ref", "ref_block.0.weight"),
            Err(Error::Absent(ref sha)) if sha == &c_ref2va.sha256
        ));
        assert!(matches!(
            offline.asset("tokenizer", "tokenizer.json"),
            Err(Error::Absent(ref sha)) if sha == &a_tok.sha256
        ));
        assert!(matches!(
            offline.ensure_component("transformer_ref"),
            Err(Error::Absent(ref sha)) if sha == &c_ref2va.sha256
        ));
        // Resident component `ensure_component` succeeds even in `StrictOffline`.
        offline.ensure_component("transformer").unwrap();

        // 2. `ReadThrough` intercepts `Error::Absent`, passes exact owning component, populates
        //    the local store, and succeeds transparently on single retry.
        struct RecordingFetcher {
            store: Store,
            ref2va_bytes: Vec<u8>,
            tok_bytes: Vec<u8>,
            calls: Mutex<Vec<(String, Option<String>, String)>>,
        }
        impl ObjectFetcher for RecordingFetcher {
            fn ensure_component(
                &self,
                checkpoint_id: &str,
                component: Option<&str>,
                object: &str,
            ) -> Result<()> {
                self.calls.lock().unwrap().push((
                    checkpoint_id.to_owned(),
                    component.map(str::to_owned),
                    object.to_owned(),
                ));
                match component {
                    Some("transformer_ref") => {
                        self.store.put_bytes(&self.ref2va_bytes)?;
                    }
                    Some("tokenizer") => {
                        self.store.put_bytes(&self.tok_bytes)?;
                    }
                    other => panic!("unexpected owning component: {other:?}"),
                }
                Ok(())
            }
            fn ensure_objects(&self, _: &str, _: &[String]) -> Result<()> {
                panic!("ensure_objects should not be called in RecordingFetcher test")
            }
        }

        let fetcher = Arc::new(RecordingFetcher {
            store: store.clone(),
            ref2va_bytes: ref2va_bytes.clone(),
            tok_bytes: tok_bytes.clone(),
            calls: Mutex::new(Vec::new()),
        });
        let online = offline.with_fetcher(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>);
        assert!(matches!(online.residency_policy(), ResidencyPolicy::ReadThrough(_)));

        // Direct `object()` read WITHOUT explicit component hint must infer `"transformer_ref"`.
        let mut raw_chunk = Vec::new();
        online.object(&c_ref2va).unwrap().read_to_end(&mut raw_chunk).unwrap();
        assert_eq!(raw_chunk, ref2va_bytes);
        // Subsequent `read()` hits local disk with zero extra fetches.
        assert_eq!(online.read("transformer_ref", "ref_block.0.weight").unwrap(), ref2va_bytes);

        // `asset()` read on absent companion asset must pass `"tokenizer"` and succeed.
        assert_eq!(online.asset("tokenizer", "tokenizer.json").unwrap(), tok_bytes);
        // Resident `ensure_component` is a no-op with zero extra fetches.
        online.ensure_component("transformer_ref").unwrap();
        online.ensure_component("tokenizer").unwrap();

        let calls = fetcher.calls.lock().unwrap().clone();
        assert_eq!(
            calls,
            vec![
                (header_ref.sha256.clone(), Some("transformer_ref".into()), c_ref2va.sha256.clone()),
                (header_ref.sha256.clone(), Some("tokenizer".into()), a_tok.sha256.clone()),
            ]
        );
    }

    #[test]
    fn read_through_propagates_fetch_error_and_never_loops_when_still_absent() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());
        let missing_bytes = vec![42u8; 4096];
        let c_missing = ObjectRef::of(&missing_bytes);
        let tok_bytes = b"{}".to_vec();
        let a_tok = ObjectRef::of(&tok_bytes);
        let mut tok_assets = BTreeMap::new();
        tok_assets.insert("tokenizer.json".into(), a_tok.clone());

        let header = Header::new(
            vec![c_missing.clone()],
            None,
            vec![
                Component {
                    name: "transformer_ref".into(),
                    class: ClassRef::new("diffusers", "0", "TransformerRef"),
                    tensors: vec![Tensor {
                        key: "w".into(),
                        dtype: Dtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }),
                    }],
                    ..Default::default()
                },
                Component {
                    name: "tokenizer".into(),
                    class: ClassRef::new("transformers", "5", "Tokenizer"),
                    assets: tok_assets,
                    ..Default::default()
                },
            ],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        // 1. Failing fetcher propagates its exact error without retrying.
        struct FailingFetcher(AtomicUsize);
        impl ObjectFetcher for FailingFetcher {
            fn ensure_component(
                &self,
                checkpoint_id: &str,
                _component: Option<&str>,
                _object: &str,
            ) -> Result<()> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Err(Error::Io {
                    op: "fetch",
                    path: PathBuf::from(checkpoint_id),
                    source: io::Error::other("simulated network outage"),
                })
            }
            fn ensure_objects(&self, checkpoint_id: &str, _: &[String]) -> Result<()> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Err(Error::Io {
                    op: "fetch",
                    path: PathBuf::from(checkpoint_id),
                    source: io::Error::other("simulated network outage"),
                })
            }
        }
        let failing = Arc::new(FailingFetcher(AtomicUsize::new(0)));
        let ck_fail = store
            .checkpoint(&header_ref)
            .unwrap()
            .with_residency_policy(ResidencyPolicy::ReadThrough(Arc::clone(&failing) as Arc<dyn ObjectFetcher>));
        let err = ck_fail.read("transformer_ref", "w").unwrap_err();
        assert!(
            err.to_string().contains("simulated network outage"),
            "expected underlying fetch error, got: {err}"
        );
        assert_eq!(failing.0.load(Ordering::SeqCst), 1);

        // 2. No-op fetcher that returns Ok(()) without writing bytes strictly retries ONCE and
        //    returns Error::Absent without looping.
        struct NoopFetcher(AtomicUsize);
        impl ObjectFetcher for NoopFetcher {
            fn ensure_component(&self, _: &str, _: Option<&str>, _: &str) -> Result<()> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn ensure_objects(&self, _: &str, _: &[String]) -> Result<()> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }
        let noop = Arc::new(NoopFetcher(AtomicUsize::new(0)));
        let ck_noop = store
            .checkpoint(&header_ref)
            .unwrap()
            .with_fetcher(Arc::clone(&noop) as Arc<dyn ObjectFetcher>);
        assert!(matches!(
            ck_noop.read("transformer_ref", "w"),
            Err(Error::Absent(ref sha)) if sha == &c_missing.sha256
        ));
        assert_eq!(noop.0.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn side_file_tables_read_through_and_ensure_selection_work_end_to_end() {
        use std::sync::Mutex;

        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());

        let core_bytes = vec![0xAAu8; 4096];
        let adaln_bytes = vec![0xBBu8; 4096];
        let table_bytes = b"SIDE_TABLE_PAYLOAD".to_vec();
        let meta_bytes = br#"{"final_normalization":{"table_key":"norm_out.table"}}"#.to_vec();

        // Only core chunk is pre-seeded? Neither core nor table is seeded initially; adaln stays absent!
        let c_core = ObjectRef::of(&core_bytes);
        let c_adaln = ObjectRef::of(&adaln_bytes);
        let o_table = ObjectRef::of(&table_bytes);
        let o_meta = ObjectRef::of(&meta_bytes);

        let mut idx = TableIndex::new();
        idx.tables.insert(
            "adaln/transformer/default".into(),
            TableEntry {
                file: "tables/adaln_fl2va.safetensors".into(),
                meta: Some("tables/adaln_fl2va.json".into()),
                component: "transformer".into(),
                replaces: vec!["transformer_blocks.*.adaln_proj.*".into()],
                kind: "adaln_table".into(),
                schedule_fingerprint: Some("fp-1".into()),
            },
        );
        let idx_bytes = idx.to_bytes().unwrap();
        let o_idx = ObjectRef::of(&idx_bytes);

        let header = Header::new(
            vec![c_core.clone(), c_adaln.clone()],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0", "MiniMaxH3"),
                tensors: vec![
                    Tensor {
                        key: "transformer_blocks.0.attn.to_q.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 0, offset: 0, length: 4096 }),
                    },
                    Tensor {
                        key: "transformer_blocks.0.adaln_proj.linear.weight".into(),
                        dtype: Dtype::U8,
                        shape: vec![4096],
                        body: Body::Data(Location { chunk: 1, offset: 0, length: 4096 }),
                    },
                ],
                ..Default::default()
            }],
            BTreeMap::new(),
        )
        .unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();

        let mut repo_files = BTreeMap::new();
        repo_files.insert(TABLE_INDEX_PATH.to_owned(), o_idx.clone());
        repo_files.insert("tables/adaln_fl2va.safetensors".to_owned(), o_table.clone());
        repo_files.insert("tables/adaln_fl2va.json".to_owned(), o_meta.clone());

        let tree_doc = Tree::of("bf16", header_ref.clone(), &repo_files).unwrap();
        let tree_ref = store.put_tree(&tree_doc).unwrap();
        store
            .update_ref("local/h3-side-table", |_| {
                let mut m = format::Model::new("local/h3-side-table");
                m.add_checkpoint(tree_ref.clone());
                Some(m)
            })
            .unwrap();

        // Opening by bare header digest attaches NO guessed commit repo_files (TV-2);
        // opening by commit tree digest attaches that exact commit's repo_files.
        let ck_from_header = store.checkpoint_by_digest(&header_ref.sha256).unwrap();
        assert!(ck_from_header.repo_files().is_empty());
        let ck_from_tree = store.checkpoint_by_digest(&tree_ref.sha256).unwrap();
        assert_eq!(ck_from_tree.repo_files().len(), 3);

        // `wanted_filtered` excluding adaln_proj + requesting table side-files skips 100% of c_adaln!
        let selections = vec![
            Selection::ComponentFilter {
                component: "transformer".into(),
                include: None,
                exclude: vec!["transformer_blocks.*.adaln_proj.*".into()],
                include_assets: false,
            },
            Selection::RepoFiles {
                paths: vec![
                    TABLE_INDEX_PATH.to_owned(),
                    "tables/adaln_fl2va.safetensors".to_owned(),
                    "tables/adaln_fl2va.json".to_owned(),
                ],
            },
        ];
        let wanted = wanted_filtered(
            ck_from_tree.header(),
            Some(ck_from_tree.repo_files()),
            &selections,
        )
        .unwrap();
        assert!(wanted.contains(&c_core));
        assert!(!wanted.contains(&c_adaln), "excluded adaln chunk must be skipped");
        assert!(wanted.contains(&o_idx));
        assert!(wanted.contains(&o_table));
        assert!(wanted.contains(&o_meta));

        struct SideFileFetcher {
            store: Store,
            blobs: BTreeMap<String, Vec<u8>>,
            object_calls: Mutex<Vec<Vec<String>>>,
        }
        impl ObjectFetcher for SideFileFetcher {
            fn ensure_component(&self, _: &str, _: Option<&str>, _: &str) -> Result<()> {
                panic!("ensure_component should not be called during selective prefetch")
            }
            fn ensure_objects(&self, _: &str, objects: &[String]) -> Result<()> {
                self.object_calls.lock().unwrap().push(objects.to_vec());
                for sha in objects {
                    let bytes = self
                        .blobs
                        .get(sha)
                        .unwrap_or_else(|| panic!("unexpected object digest: {sha}"));
                    self.store.put_bytes(bytes)?;
                }
                Ok(())
            }
        }

        let mut blobs = BTreeMap::new();
        blobs.insert(c_core.sha256.clone(), core_bytes.clone());
        blobs.insert(o_idx.sha256.clone(), idx_bytes.clone());
        blobs.insert(o_table.sha256.clone(), table_bytes.clone());
        blobs.insert(o_meta.sha256.clone(), meta_bytes.clone());
        let fetcher = Arc::new(SideFileFetcher {
            store: store.clone(),
            blobs,
            object_calls: Mutex::new(Vec::new()),
        });
        let ck = ck_from_tree.with_fetcher(Arc::clone(&fetcher) as Arc<dyn ObjectFetcher>);

        // Read-through on `read_table_side_file` fetches tables/index.json, then table + meta in one batch!
        let (entry, got_table, got_meta) = ck.read_table_side_file("adaln/transformer/default").unwrap();
        assert_eq!(entry.component, "transformer");
        assert_eq!(got_table, table_bytes);
        assert_eq!(got_meta.as_deref(), Some(meta_bytes.as_slice()));
        assert_eq!(fetcher.object_calls.lock().unwrap().len(), 2);

        // `ensure_selection` fetches only core chunk (side-files already resident) and NEVER fetches adaln!
        ck.ensure_selection(&selections).unwrap();
        assert_eq!(fetcher.object_calls.lock().unwrap().len(), 3);
        assert_eq!(fetcher.object_calls.lock().unwrap()[2], vec![c_core.sha256.clone()]);
        assert!(store.holds(&c_core));
        assert!(!store.holds(&c_adaln), "excluded adaln chunk must remain un-downloaded");
        assert_eq!(ck.read("transformer", "transformer_blocks.0.attn.to_q.weight").unwrap(), core_bytes);
    }

    #[test]
    fn read_decodes_int8_convrot_text_encoder_tensor_pure_rust() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());

        // Mirrors live SDXL `text_encoder` CLIP-L `int8.convrot` weight read (`Checkpoint::read`).
        let w_codes: [i8; 8] = [10, 20, 30, 40, -4, 8, -12, 16];
        let w_bytes: Vec<u8> = w_codes.iter().map(|&v| v as u8).collect();
        let s_bytes: Vec<u8> = [0.25f32, 0.5f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let mut chunk = vec![0u8; 8192];
        chunk[..w_bytes.len()].copy_from_slice(&w_bytes);
        chunk[4096..4096 + s_bytes.len()].copy_from_slice(&s_bytes);
        let chunk_ref = store.put_bytes(&chunk).unwrap();

        let key = "text_model.encoder.layers.1.self_attn.k_proj.weight";
        let comp = Component {
            name: "text_encoder".into(),
            class: ClassRef::new("transformers", "4.44.0", "CLIPTextModel"),
            tensors: vec![Tensor {
                key: key.into(),
                dtype: Dtype::BF16,
                shape: vec![2, 4],
                body: Body::Encoded {
                    encoding: crate::format::Encoding::int8_convrot(4),
                    parts: vec![
                        crate::format::Part {
                            role: "weight".into(),
                            dtype: Dtype::I8,
                            shape: vec![2, 4],
                            chunk: 0,
                            offset: 0,
                            length: w_bytes.len() as u64,
                        },
                        crate::format::Part {
                            role: "scale".into(),
                            dtype: Dtype::F32,
                            shape: vec![2],
                            chunk: 0,
                            offset: 4096,
                            length: s_bytes.len() as u64,
                        },
                    ],
                },
            }],
            ..Default::default()
        };
        let header = Header::new(vec![chunk_ref], None, vec![comp], BTreeMap::new()).unwrap();
        let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();

        let decoded = ck.read("text_encoder", key).unwrap();
        let expected: Vec<u8> = [2.5f32, 5.0, 7.5, 10.0, -6.0, 8.0, -2.0, 4.0]
            .into_iter()
            .flat_map(|v| crate::format::decode::bf16(v).to_le_bytes())
            .collect();
        assert_eq!(decoded, expected);

        #[cfg(feature = "net")]
        {
            let sess = crate::session::Checkpoint::from_managed(
                ck,
                None,
                None,
                Vec::new(),
                store.clone(),
            )
            .unwrap();
            let comp_handle = sess.component("text_encoder").unwrap();
            assert_eq!(comp_handle.read_decoded(key).unwrap(), expected);
        }
    }

    #[test]
    fn open_read_only_works_on_chmod_0555_store_and_enforces_exec_layout_gate() {
        use crate::format::{Encoding, GlobalScale, NibbleOrder, Part, ScaleLayout};

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("ro");
        let (hdr, weights, _) = super::super::file::tests::fixture();
        let own = b"{\"view\":true}".to_vec();
        let put = |b: &[u8]| -> ObjectRef {
            let o = ObjectRef::of(b);
            let p = root.join("blobs").join(&o.sha256[..2]).join(&o.sha256[2..4]).join(&o.sha256);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b).unwrap();
            o
        };
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("format"), format!("{{\"format\":\"{}\"}}", super::super::FORMAT)).unwrap();
        let w_ref = put(&weights);
        let hdr_bytes = hdr.to_cbor().unwrap();
        let hdr_ref = put(&hdr_bytes);
        let mut view_comp = hdr.components()[0].clone();
        view_comp.assets.insert("g.json".into(), ObjectRef::of(&own));
        let view_bytes = Header::new(hdr.chunks.clone(), None, vec![view_comp], BTreeMap::new()).unwrap().to_cbor().unwrap();

        #[cfg(unix)]
        let _restore = {
            use std::os::unix::fs::PermissionsExt;
            fn chmod_all(p: &Path, d: u32, f: u32) {
                if (d & 0o200) != 0 { let _ = fs::set_permissions(p, fs::Permissions::from_mode(d)); }
                for e in fs::read_dir(p).into_iter().flatten().flatten() {
                    if e.path().is_dir() { chmod_all(&e.path(), d, f); } else { let _ = fs::set_permissions(e.path(), fs::Permissions::from_mode(f)); }
                }
                if (d & 0o200) == 0 { let _ = fs::set_permissions(p, fs::Permissions::from_mode(d)); }
            }
            struct Restore(PathBuf);
            impl Drop for Restore { fn drop(&mut self) { chmod_all(&self.0, 0o755, 0o644); } }
            chmod_all(&root, 0o555, 0o444);
            Restore(root.clone())
        };

        let ro = Store::open_read_only(&root).unwrap();
        let ck = ro.checkpoint_by_digest(&hdr_ref.sha256).unwrap();
        assert!(ck.holds(&w_ref).unwrap() && ck.read("model", "weight").unwrap() == weights);
        let vck = ro.view(&view_bytes, &[own.clone()]).unwrap();
        assert_eq!(vck.asset("model", "g.json").unwrap(), own);
        assert_eq!(vck.read("model", "weight").unwrap(), weights);
        assert!(!root.join("holds").exists(), "ReadOnlyStore must never create holds/gc.lock");

        // A ComfyUI NVFP4 header outside the closed set is refused, as a view and as a folder.
        let bad_dir = dir.path().join("bad-folder");
        fs::create_dir_all(bad_dir.join(CHUNKS_DIR)).unwrap();
        let bad = Header::new(vec![ObjectRef::of(&vec![0u8; 16384])], None, vec![Component {
            name: "t".into(), class: ClassRef::new("cozy", "1", "Toy"),
            tensors: vec![Tensor { key: "q".into(), dtype: Dtype::BF16, shape: vec![64, 64], body: Body::Encoded {
                encoding: Encoding::nvfp4(GlobalScale::Divide, NibbleOrder::HighFirst, ScaleLayout::Cublas128x4),
                parts: vec![
                    Part { role: "weight".into(), dtype: Dtype::F4, shape: vec![64, 64], chunk: 0, offset: 0, length: 2048 },
                    Part { role: "scale".into(), dtype: Dtype::F8_E4M3, shape: vec![64, 4], chunk: 0, offset: 4096, length: 256 },
                    Part { role: "scale_2".into(), dtype: Dtype::F32, shape: vec![1], chunk: 0, offset: 8192, length: 4 },
                ],
            } }], ..Default::default()
        }], BTreeMap::new()).unwrap().to_cbor().unwrap();
        assert!(ro.view(&bad, &[]).unwrap_err().to_string().contains("high_first"));
        fs::write(bad_dir.join("model.cozytensors"), bad).unwrap();
        assert!(Checkpoint::folder(&bad_dir, None).unwrap_err().to_string().contains("high_first"));
    }

    #[test]
    fn read_rows_spans_multi_chunk_boundaries_and_deduplicates_ids() {
        let dir = tempfile::tempdir().unwrap();
        let (_w, store) = super::super::test_store(dir.path());

        // Three 16 KiB chunks with a BF16 `[70, 300]` table (600 B/row, 42,000 B) starting at
        // 4 KiB-aligned offset 4096 in chunk 0: row 20 straddles chunk 0->1 (288 B + 312 B),
        // row 47 straddles chunk 1->2 (472 B + 128 B), and row 69 resides in chunk 2.
        let chunk_len = 16 * 1024usize;
        let c0: Vec<u8> = (0..chunk_len).map(|i| ((i.wrapping_mul(17) ^ 0x11) & 0xFF) as u8).collect();
        let c1: Vec<u8> = (0..chunk_len).map(|i| ((i.wrapping_mul(31) ^ 0x5A) & 0xFF) as u8).collect();
        let c2: Vec<u8> = (0..chunk_len).map(|i| ((i.wrapping_mul(47) ^ 0xC3) & 0xFF) as u8).collect();
        let (o0, o1, o2) = (store.put_bytes(&c0).unwrap(), store.put_bytes(&c1).unwrap(), store.put_bytes(&c2).unwrap());

        let (num_rows, hidden, row_bytes) = (70u64, 300u64, 600usize);
        let loc = Location { chunk: 0, offset: 4096, length: num_rows * row_bytes as u64 };
        let component = Component {
            name: "language_model".into(),
            class: ClassRef::new("test", "1", "Embedding"),
            config: Default::default(),
            tensors: vec![Tensor {
                key: "embed_tokens.weight".into(),
                dtype: Dtype::BF16,
                shape: vec![num_rows, hidden],
                body: Body::Data(loc),
            }],
            ..Default::default()
        };
        let header = Header::new(vec![o0, o1, o2], None, vec![component], BTreeMap::new()).unwrap();
        let ck = store.checkpoint(&store.put_bytes(&header.to_cbor().unwrap()).unwrap()).unwrap();
        let full = ck.read("language_model", "embed_tokens.weight").unwrap();

        for ids in [&[69u64, 0, 20, 30, 20, 47, 69, 60][..], &[0, 20, 21, 47, 48, 69][..]] {
            let got = ck.read_rows("language_model", "embed_tokens.weight", ids).unwrap();
            assert_eq!(got.len(), ids.len() * row_bytes);
            for (i, &id) in ids.iter().enumerate() {
                let expected = &full[(id as usize) * row_bytes..(id as usize + 1) * row_bytes];
                assert_eq!(&got[i * row_bytes..(i + 1) * row_bytes], expected, "row {id} mismatch");
            }
        }
        assert!(ck.read_rows("language_model", "embed_tokens.weight", &[]).unwrap().is_empty());
        assert!(ck.read_rows("language_model", "embed_tokens.weight", &[num_rows]).is_err());
    }
}
