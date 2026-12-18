use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::failure::{fail, Kind, Result};
use crate::format::{self, Body, ObjectRef, PartBytes};
use crate::io::{Dst, ReadOpts, Target};
use crate::store::retention::Hold;
use crate::store::{Checkpoint as Stored, Store};

use super::{remote::Remote, Download, Fetched, Format, Ref, Selection};

struct LocalRepo {
    root: PathBuf,
    files: BTreeMap<String, PathBuf>,
}

struct Data {
    raw: Stored,
    header_bytes: Arc<[u8]>,
    named: Option<Ref>,
    tree: Option<ObjectRef>,
    remote: Option<Remote>,
    store: Store,
    local_repo: Option<LocalRepo>,
    _extra: Option<Arc<Hold>>,
}

// Scope a synchronous miss to a driver independent of the blocked caller.
// A Tokio worker may itself belong to TensorFS's two-worker runtime. Joining
// work on that same runtime can park its last worker. A LocalSet can also
// forbid block_in_place even when the enclosing runtime is multithreaded.
fn blocking_fetch<F, T>(remote: Option<&Remote>, work: F) -> Result<T>
where
    F: std::future::Future<Output = Result<T>> + Send,
    T: Send,
{
    use tokio::runtime::{Builder, Handle, RuntimeFlavor};
    let Ok(caller) = Handle::try_current() else {
        return crate::raw::block_on(work);
    };
    if caller.runtime_flavor() == RuntimeFlavor::CurrentThread
        && remote.is_some_and(|source| {
            !source.offline
                && ["http://", "https://", "s3://"].iter()
                    .any(|scheme| source.endpoint.inner.url().starts_with(*scheme))
        })
    {
        return fail(Kind::Unsupported,
            "a synchronous network read would block the current-thread runtime; await checkpoint.ensure(&[selection]) before reading");
    }
    let driver = crate::raw::runtime()?;
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new().name("tensorfs-read".into())
            .spawn_scoped(scope, move || {
                if driver.handle().id() == caller.id() {
                    // A private event loop drives both the transfer and its
                    // spawned I/O tasks, even if every process worker is parked.
                    let runtime = Builder::new_current_thread().enable_all().build()
                        .map_err(|e| super::io_failure("starting model fetch runtime", e))?;
                    runtime.block_on(work)
                } else {
                    driver.block_on(work)
                }
            })
            .map_err(|e| super::io_failure("starting model fetch", e))?;
        handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

impl Data {
    /// Only a missing *declared* object authorizes recovery. Missing keys,
    /// corrupt bytes, and I/O failures keep their original error.
    fn read_or_fetch<T>(
        &self,
        mut read: impl FnMut() -> crate::store::Result<T>,
        selection: impl FnOnce() -> Selection,
    ) -> Result<T> {
        match read() {
            Ok(data) => Ok(data),
            Err(crate::store::Error::Absent(sha)) => {
                let Some(remote) = self.remote.as_ref().filter(|r| !r.offline || r.mirror.is_some()) else {
                    return Err(crate::store::Error::Absent(sha).into());
                };
                let required = super::selection::objects(&self.raw, &selection())?;
                if !required.iter().any(|obj| obj.sha256 == sha) {
                    return Err(crate::store::Error::Absent(sha).into());
                }
                // Pin every required object across both fetch and read() so concurrent GC
                // cannot evict a freshly healed (or sibling) object before read() opens it.
                let _hold = self.store.hold(&required)?;
                let mut missing = vec![];
                for obj in &required {
                    if !self.raw.holds(obj)? {
                        missing.push(obj.clone());
                    }
                }
                if !missing.is_empty() {
                    blocking_fetch(Some(remote), remote.fetch(&missing, &Download::default()))?;
                }
                Ok(read()?)
            }
            Err(err) => Err(err.into()),
        }
    }
}

/// An owned source. A cloned component keeps this data alive after its parent drops.
#[derive(Clone)]
pub struct Checkpoint {
    data: Arc<Data>,
    components: Arc<[Component]>,
}

impl fmt::Debug for Checkpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Checkpoint")
            .field("id", self.id())
            .field("named", &self.data.named)
            .finish()
    }
}

impl Checkpoint {
    pub(super) fn local(raw: Stored, source: Remote, path: &Path) -> Result<Self> {
        let header_bytes = local_header_bytes(&raw, path)?;
        let local_repo = if path.is_dir() {
            let mut repo = LocalRepo {
                root: path.to_path_buf(),
                files: BTreeMap::new(),
            };
            let mut files = BTreeMap::new();
            local_repo_files(&repo, path, &mut files)?;
            repo.files = files;
            Some(repo)
        } else {
            None
        };
        let store = source.store.clone();
        let data = Data {
            raw,
            header_bytes: header_bytes.into(),
            named: None,
            tree: None,
            remote: Some(source),
            _extra: None,
            store,
            local_repo,
        };
        Ok(Self::from_data(data))
    }

    /// A header held in memory ([`Stored`] from `Store::view`): its own bytes, and `source` for
    /// what the store lacks.
    pub(super) fn memory(raw: Stored, header_bytes: Vec<u8>, source: Remote) -> Self {
        let store = source.store.clone();
        Self::from_data(Data {
            raw,
            header_bytes: header_bytes.into(),
            named: None,
            tree: None,
            remote: Some(source),
            _extra: None,
            store,
            local_repo: None,
        })
    }

    pub(super) fn managed(
        raw: Stored,
        named: Option<Ref>,
        tree: Option<ObjectRef>,
        remote: Option<Remote>,
        extra: Vec<ObjectRef>,
        store: Store,
    ) -> Result<Self> {
        let extra = Some(store.hold(&extra)?);
        let header_bytes = store.read(raw.id())?;
        Ok(Self::from_data(Data {
            raw,
            header_bytes: header_bytes.into(),
            named,
            tree,
            remote,
            _extra: extra,
            store,
            local_repo: None,
        }))
    }

    fn from_data(data: Data) -> Self {
        let data = Arc::new(data);
        let components = data
            .raw
            .components()
            .iter()
            .map(|c| Component {
                data: Arc::clone(&data),
                name: c.name.clone(),
            })
            .collect::<Vec<_>>()
            .into();
        Self { data, components }
    }

    pub(super) fn stored(&self) -> &Stored {
        &self.data.raw
    }

    pub(super) fn header_bytes(&self) -> Arc<[u8]> {
        self.data.header_bytes.clone()
    }

    pub fn id(&self) -> &ObjectRef {
        self.data.raw.id()
    }
    pub fn header(&self) -> &format::Header {
        self.data.raw.header()
    }
    pub fn metadata(&self) -> &format::Metadata {
        &self.header().metadata
    }
    /// The lane of the commit it was opened from.
    pub fn lane(&self) -> Option<&str> {
        self.data.named.as_ref().and_then(|r| r.lane.as_deref())
    }
    pub fn named(&self) -> Option<&Ref> {
        self.data.named.as_ref()
    }
    /// The chunk objects its header lists.
    pub fn chunks(&self) -> &[ObjectRef] {
        &self.header().chunks
    }
    /// Its pipeline (class and config), when it has one.
    pub fn pipeline(&self) -> Option<&format::Pipeline> {
        self.data.raw.pipeline()
    }
    /// Its components, in header order.
    pub fn components(&self) -> &[Component] {
        &self.components
    }

    pub fn component(&self, name: &str) -> Result<&Component> {
        self.components
            .iter()
            .find(|c| c.name == name)
            .ok_or_else(|| crate::failure::Failure {
                kind: Kind::NotFound,
                detail: format!("no component {name:?}"),
            })
    }

    pub fn missing(&self, selection: &Selection) -> Result<Vec<ObjectRef>> {
        self.absent(&self.wanted(selection)?)
    }

    pub(super) fn hold_selection(&self, objects: &[ObjectRef]) -> Result<std::sync::Arc<crate::store::retention::Hold>> {
        let mut pinned = Vec::with_capacity(objects.len() + 1);
        pinned.push(self.id().clone());
        pinned.extend(objects.iter().cloned());
        Ok(self.data.store.hold(&pinned)?)
    }

    pub(super) fn absent(&self, objects: &[ObjectRef]) -> Result<Vec<ObjectRef>> {
        objects.iter()
            .filter_map(|object| match self.data.raw.holds(object) {
                Ok(true) => None,
                Ok(false) => Some(Ok(object.clone())),
                Err(error) => Some(Err(error.into())),
            })
            .collect()
    }

    pub async fn download(&self, want: &Download<'_>) -> Result<Fetched> {
        let objects = self.wanted(&want.selection)?;
        self.fetch_list(objects, want).await
    }

    pub(super) async fn fetch_list(&self, objects: Vec<ObjectRef>, want: &Download<'_>) -> Result<Fetched> {
        let total = objects.iter().map(|o| o.length).sum();
        let mut local = 0;
        let mut missing = Vec::new();
        for object in objects {
            if object == *self.id() || self.data.raw.holds(&object)? {
                local += object.length;
            } else {
                missing.push(object);
            }
        }
        if missing.is_empty() {
            if let Some(report) = want.progress {
                report(total, total)?;
            }
            return Ok(Fetched {
                local,
                ..Fetched::default()
            });
        }
        match &self.data.remote {
            Some(remote) => {
                let progress = |held, _| match want.progress {
                    Some(report) => report(local + held, total),
                    None => Ok(()),
                };
                let selected = Download {
                    priority: want.priority,
                    progress: want.progress.map(|_| &progress as &super::Progress<'_>),
                    ..Download::default()
                };
                let mut landed = remote.fetch(&missing, &selected).await?;
                landed.local += local;
                Ok(landed)
            }
            None => fail(
                Kind::NotFound,
                format!("{} is not present", missing[0].id()),
            ),
        }
    }

    fn wanted(&self, selection: &Selection) -> Result<Vec<ObjectRef>> {
        super::selection::objects(&self.data.raw, selection)
    }

    /// Download the checkpoint and known repository files, then write an explicit directory.
    /// `decode` writes each encoded tensor in its logical dtype (safetensors only); otherwise
    /// the stored encoding is kept.
    pub async fn materialize(&self, dir: &Path, format: Format, decode: bool) -> Result<PathBuf> {
        if matches!(format, Format::Cozytensors) && decode {
            return fail(Kind::Invalid, "decode requires the safetensors format");
        }
        let runtime =
            tokio::runtime::Handle::try_current().map_err(|error| crate::failure::Failure {
                kind: Kind::Unsupported,
                detail: format!("materialize requires a Tokio runtime: {error}"),
            })?;
        match fs::metadata(dir) {
            Ok(metadata) if !metadata.is_dir() => {
                return Err(super::io_failure(
                    dir.display(),
                    std::io::Error::from(std::io::ErrorKind::AlreadyExists),
                ));
            }
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                return Err(super::io_failure(dir.display(), error));
            }
            _ => {}
        }
        self.prepare_export().await?;
        let (checkpoint, dir) = (self.clone(), dir.to_path_buf());
        let worker = runtime.spawn_blocking(move || -> Result<PathBuf> {
            fs::create_dir_all(&dir).map_err(|error| super::io_failure(dir.display(), error))?;
            match format {
                Format::Safetensors => checkpoint.export_to(&dir, decode),
                Format::Cozytensors => checkpoint.export_cozytensors(&dir),
            }?;
            Ok(dir)
        });
        match worker.await {
            Ok(result) => result,
            Err(error) => fail(Kind::Io, format!("export worker failed: {error}")),
        }
    }

    async fn prepare_export(&self) -> Result<()> {
        let mut objects = self.wanted(&Selection::All)?;
        if let Some(tree) = &self.data.tree {
            objects.extend(
                self.data
                    .store
                    .tree(tree)?
                    .repo_files()
                    .map(|(_, object)| object.clone()),
            );
        }
        let objects = objects
            .into_iter()
            .map(|object| (object.sha256.clone(), object))
            .collect::<BTreeMap<_, _>>();
        self.fetch_list(objects.into_values().collect(), &Download::default())
            .await?;
        Ok(())
    }

    fn export_paths(&self) -> Result<BTreeMap<String, PathBuf>> {
        // Serialization follows the explicit export operation's async preparation.
        if let Some(missing) = self.missing(&Selection::All)?.first() {
            return fail(
                Kind::NotFound,
                format!(
                    "{} is not present; fetch it asynchronously first",
                    missing.id()
                ),
            );
        }
        let mut repo = BTreeMap::new();
        if let Some(tree) = &self.data.tree {
            for (path, object) in self.data.store.tree(tree)?.repo_files() {
                repo.insert(path.to_owned(), self.data.store.path(object)?);
            }
        } else if let Some(folder) = &self.data.local_repo {
            repo = folder.files.clone();
        }
        for path in repo.values() {
            File::open(path).map_err(|e| super::io_failure(path.display(), e))?;
        }
        Ok(repo)
    }

    pub(super) fn export_to(&self, dir: &Path, decode: bool) -> Result<Vec<String>> {
        let repo = self.export_paths()?;
        crate::export::safetensors(&self.data.raw, &repo, dir, decode)
    }

    /// Export selected tensor `keys` from `component` into a single canonical `.safetensors` file
    /// at `dest` (atomically replaced), verifying the written bytes with
    /// [`crate::tables::inspect_side_file_bytes`] before publishing.
    ///
    /// Requires the chunks spanning `keys` to already be resident locally (call
    /// [`Checkpoint::download`] with [`Selection::Tensors`] first).
    pub fn export_safetensors_selected(
        &self,
        component: &str,
        keys: &[String],
        dest: &Path,
        decode: bool,
    ) -> Result<crate::tables::SideFileSummary> {
        crate::export::safetensors_selected(&self.data.raw, component, keys, dest, decode)
    }

    pub(super) fn fetch_exact_blocking(&self, objects: &[ObjectRef]) -> Result<()> {
        let want = Download::default();
        blocking_fetch(self.data.remote.as_ref(), self.fetch_objects_exact(objects, &want)).map(drop)
    }

    pub(crate) async fn fetch_objects_exact(
        &self,
        objects: &[ObjectRef],
        want: &Download<'_>,
    ) -> Result<Fetched> {
        let mut allowed = self.wanted(&Selection::All)?;
        allowed.push(self.id().clone());
        allowed.extend(self.data.tree.iter().cloned());
        let mut allowed: std::collections::BTreeSet<_> = allowed.into_iter().collect();
        // Explicit context objects are independent of checkpoint-only All. A request for
        // the tree itself must also work when that metadata needs to be downloaded again.
        if objects.iter().any(|object| !allowed.contains(object)) {
            if let Some(tree) = &self.data.tree {
                allowed.extend(
                    self.data
                        .store
                        .tree(tree)?
                        .repo_files()
                        .map(|(_, object)| object.clone()),
                );
            }
        }
        let mut selected = BTreeMap::new();
        for object in objects {
            if !allowed.contains(object) {
                return fail(
                    Kind::Invalid,
                    format!("{} is not an exact object of this checkpoint", object.id()),
                );
            }
            selected.insert(object.sha256.clone(), object.clone());
        }
        self.fetch_list(selected.into_values().collect(), want)
            .await
    }

    /// # Safety
    /// Targets must satisfy the existing engine's exclusive destination/lifetime contract.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read_into_raw(
        &self,
        targets: &[Target<'_>],
        opts: &ReadOpts,
    ) -> Result<crate::io::ReadStats> {
        // SAFETY: the caller's contract is `read_into`'s own (above).
        Ok(unsafe { self.data.raw.read_into(targets, opts) }?)
    }

    /// # Safety
    /// Targets must satisfy the engine's exclusive destination/lifetime contract.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read_into_store_with(
        &self,
        targets: &[Target<'_>],
        opts: &ReadOpts,
        destination: Option<&dyn crate::io::FillDestination>,
    ) -> crate::store::Result<crate::io::ReadStats> {
        // SAFETY: the caller's contract is `read_into_with`'s own.
        unsafe { self.data.raw.read_into_with(targets, opts, destination) }
    }

    pub(super) fn export_cozytensors(&self, dir: &Path) -> Result<Vec<String>> {
        let repo = self.export_paths()?;
        let repo_objects = match &self.data.tree {
            Some(tree) => self
                .data
                .store
                .tree(tree)?
                .repo_files()
                .map(|(p, r)| (p.to_owned(), r.clone()))
                .collect(),
            None => BTreeMap::new(),
        };
        crate::export::cozytensors(
            &self.data.raw,
            &repo,
            &repo_objects,
            dir,
            &self.data.header_bytes,
        )
    }

    pub fn tree(&self) -> Option<&ObjectRef> {
        self.data.tree.as_ref()
    }

    /// Repository side-files attached to this checkpoint's commit [`format::Tree`].
    pub fn repo_files(&self) -> &BTreeMap<String, ObjectRef> {
        self.data.raw.repo_files()
    }

    /// Read a repository side-file (`path`, e.g. `"tables/index.json"`), fetching on demand for
    /// remote checkpoints.
    pub fn read_repo_file(&self, path: &str) -> Result<Vec<u8>> {
        self.data.read_or_fetch(
            || self.data.raw.read_repo_file(path),
            || Selection::RepoFiles {
                paths: vec![path.to_owned()],
            },
        )
    }

    /// Parse this checkpoint's `tables/index.json` (`cozy.tables/1`) if attached to the commit tree.
    pub fn table_index(&self) -> Result<Option<format::TableIndex>> {
        if !self.data.raw.repo_files().contains_key(format::TABLE_INDEX_PATH) {
            return Ok(None);
        }
        let bytes = self.read_repo_file(format::TABLE_INDEX_PATH)?;
        Ok(Some(format::TableIndex::parse(&bytes)?))
    }

    /// Inspect the header and selected full chunk/asset objects without fetching or
    /// changing data. Repository trees and files are outside its scope.
    pub fn verify(&self, selection: &Selection) -> Result<crate::VerificationReport> {
        let objects = super::selection::objects(&self.data.raw, selection)?;
        crate::verification::verify(&self.data.raw, objects)
    }

    /// The stored spans of the parts `regions` names (`component/key`, or `component/key#role`
    /// for one part), in header order: what placement copies.
    pub fn spans(&self, regions: &[Vec<String>]) -> Result<Vec<crate::io::Span>> {
        Ok(crate::io::view::plan(self.header(), regions)?.0)
    }

    /// The stored dtype and shape of the part `component/key#role` (`#value`: plain data).
    pub fn stored_part(&self, name: &str) -> Option<crate::io::StoredPart> {
        crate::io::view::part(self.header(), name)
    }

    /// This checkpoint's chunks as a read-engine source. A read fetches the chunks it needs
    /// and lacks on the process runtime, so call it from outside an async context.
    pub fn source(&self, direct_io: bool) -> crate::io::source::Source {
        crate::io::source::Source::checkpoint(&self.view(), direct_io, self.clone())
    }

    /// Locally available immutable parts only, with no remote fetch or credential callback.
    /// A native prefetch worker can keep this source without calling back into its frontend.
    pub fn local_source(&self, direct_io: bool) -> crate::io::source::Source {
        crate::io::source::Source::checkpoint(
            &crate::io::view::View::from(&self.data.raw), direct_io, self.clone(),
        )
    }

    fn view(&self) -> crate::io::view::View {
        let checkpoint = self.clone();
        crate::io::view::View::from(&self.data.raw).with_fetch(move |objects| {
            checkpoint.fetch_exact_blocking(objects)
        })
    }
}

/// A tensor as stored: a plain tensor's data, or an encoded tensor's logical dtype and shape,
/// encoding, and parts by role.
#[derive(Clone, Debug, PartialEq)]
pub enum Read {
    Plain(Vec<u8>),
    Encoded {
        dtype: format::Dtype,
        shape: Vec<u64>,
        encoding: format::Encoding,
        parts: BTreeMap<String, Vec<u8>>,
    },
}

/// What [`Component::read_into`] reads, as Python's `read_into` keywords.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReadInto<'a> {
    /// One stored part of an encoded tensor; `""` is a plain tensor's data.
    pub role: Option<&'a str>,
    /// An encoded tensor's logical bytes, through its scheme's decode.
    pub decode: bool,
    /// The first byte read.
    pub offset: u64,
}

/// One component of an open checkpoint: its tensors' bytes and its assets.
#[derive(Clone)]
pub struct Component {
    data: Arc<Data>,
    name: String,
}

impl fmt::Debug for Component {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Component")
            .field("name", &self.name)
            .field("checkpoint", self.data.raw.id())
            .finish()
    }
}

impl Component {
    fn metadata(&self) -> &format::Component {
        self.data
            .raw
            .component(&self.name)
            .expect("component validated against an immutable header")
    }

    pub(super) fn stored(&self) -> &Stored {
        &self.data.raw
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn cls(&self) -> &format::ClassRef {
        &self.metadata().class
    }
    pub fn config(&self) -> &format::Config {
        &self.metadata().config
    }
    /// The file name the config exports as: `config.json` unless the writer named another.
    pub fn config_file(&self) -> &str {
        self.metadata().config_name()
    }
    pub fn tensors(&self) -> &[format::Tensor] {
        &self.metadata().tensors
    }

    /// A tensor's stored bytes, as Python's `read(decode=False)`: a plain tensor's data, or an
    /// encoded tensor's parts by role with its encoding. For remote sources, missing bytes are fetched on demand.
    pub fn read(&self, key: &str) -> Result<Read> {
        let tensor = self.data.raw.tensor(&self.name, key)?;
        let part = |role: &str, length: u64| {
            let mut bytes = vec![0; length as usize];
            self.read_part(key, role, 0, &mut bytes).map(|()| bytes)
        };
        Ok(match &tensor.body {
            Body::Data(at) => Read::Plain(part("", at.length)?),
            Body::Encoded { encoding, parts } => Read::Encoded {
                dtype: tensor.dtype.clone(),
                shape: tensor.shape.clone(),
                encoding: encoding.clone(),
                parts: parts
                    .iter()
                    .map(|p| Ok((p.role.clone(), part(&p.role, p.at().length)?)))
                    .collect::<Result<_>>()?,
            },
        })
    }

    /// A tensor's logical bytes in its dtype, as Python's `read(decode=True)`: an encoded
    /// tensor goes through its scheme's reference decode.
    pub fn read_decoded(&self, key: &str) -> Result<Vec<u8>> {
        let tensor = self.data.raw.tensor(&self.name, key)?;
        let (encoding, parts) = match (self.read(key)?, &tensor.body) {
            (Read::Plain(bytes), _) => return Ok(bytes),
            (
                Read::Encoded {
                    encoding, parts, ..
                },
                Body::Encoded { parts: stored, .. },
            ) => (encoding, (parts, stored)),
            _ => unreachable!("a read follows the tensor's body"),
        };
        let (bytes, stored) = parts;
        let views = stored
            .iter()
            .map(|p| {
                let view = PartBytes { dtype: &p.dtype, shape: &p.shape, bytes: &bytes[&p.role] };
                (p.role.as_str(), view)
            })
            .collect();
        Ok(format::decode(&tensor.dtype, &tensor.shape, &encoding, &views)?)
    }

    /// `out.len()` bytes of `key` from `offset`, as Python's `read_into`: a plain tensor's data,
    /// one stored part (`role`), or with `decode` an encoded tensor's logical bytes. An encoded
    /// tensor with neither is `Invalid`, naming its roles. For remote sources, missing bytes are fetched on demand.
    pub fn read_into(&self, key: &str, out: &mut [u8], options: &ReadInto<'_>) -> Result<()> {
        let tensor = self.data.raw.tensor(&self.name, key)?;
        let role = match (options.role, &tensor.body) {
            (Some(_), _) if options.decode => {
                return fail(
                    Kind::Invalid,
                    "role and decode exclude each other: a role reads one stored part",
                );
            }
            (Some(role), _) => role,
            (None, Body::Data(_)) => "",
            (None, Body::Encoded { parts, .. }) if !options.decode => {
                let roles: Vec<_> = parts.iter().map(|p| p.role.as_str()).collect();
                let roles = roles.join(", ");
                let detail = format!("{key} is encoded: pass decode or a role ({roles})");
                return fail(Kind::Invalid, detail);
            }
            (None, Body::Encoded { .. }) => {
                let bytes = self.read_decoded(key)?;
                let start = usize::try_from(options.offset).unwrap_or(usize::MAX);
                let end = start.saturating_add(out.len());
                let Some(window) = bytes.get(start..end) else {
                    let (len, total) = (out.len(), bytes.len());
                    let detail = format!("{key}: {len} bytes from {start} of {total}");
                    return fail(Kind::Invalid, detail);
                };
                out.copy_from_slice(window);
                return Ok(());
            }
        };
        self.read_part(key, role, options.offset, out)
    }

    /// This safe borrow is held until the existing synchronous engine returns.
    #[allow(unsafe_code)]
    fn read_part(&self, key: &str, role: &str, offset: u64, buf: &mut [u8]) -> Result<()> {
        let target = Target {
            component: &self.name,
            key,
            role,
            offset,
            dst: Dst::Host {
                ptr: buf.as_mut_ptr(),
                len: buf.len(),
            },
        };
        let end = offset.checked_add(buf.len() as u64).ok_or_else(|| crate::Failure {
            kind: Kind::Invalid, detail: "tensor read range overflow".into(),
        })?;
        self.data.read_or_fetch(
            // SAFETY: the target borrows buf exclusively until both synchronous
            // attempts finish. Each read validates the entire range before I/O.
            || unsafe { self.data.raw.read_into(std::slice::from_ref(&target), &ReadOpts::default()) },
            || Selection::Part {
                component: self.name.clone(), key: key.to_owned(), role: Some(role.to_owned()),
                range: Some(offset..end),
            },
        ).map(drop)
    }

    pub fn assets(&self) -> &BTreeMap<String, ObjectRef> {
        &self.metadata().assets
    }

    pub fn asset(&self, name: &str) -> Result<Vec<u8>> {
        self.data.read_or_fetch(
            || self.data.raw.asset(&self.name, name),
            || Selection::Assets { component: self.name.clone(), names: Some(vec![name.to_owned()]) },
        )
    }
    /// Write config and support files, never weights, into `dir`; with `None`, into a folder
    /// the cache manages and evicts like its other entries. Download Selection::Assets first;
    /// this synchronous operation never downloads.
    pub fn export_files(&self, dir: Option<&Path>) -> Result<PathBuf> {
        let store = &self.data.store;
        if let Some(dir) = dir {
            return Ok(self.data.raw.export_component_files(&self.name, dir)?);
        }
        let identity = format!("{}:files:{}", self.data.raw.id().sha256, self.name);
        let name = crate::sha256::hex_digest(identity.as_bytes());
        store.used(&name, [])?;
        let dir = store.root().join("snapshots").join(name);
        self.data.raw.export_component_files(&self.name, &dir)?;
        store.maintain(0)?;
        Ok(dir)
    }
}

// A plain folder stores repository files outside chunks/ and its header. Keep paths
// until export, rather than admitting every payload during metadata-only Client::open.
fn local_repo_files(
    source: &LocalRepo,
    folder: &Path,
    out: &mut BTreeMap<String, PathBuf>,
) -> Result<()> {
    for entry in fs::read_dir(folder).map_err(|e| super::io_failure(folder.display(), e))? {
        let entry = entry.map_err(|e| super::io_failure(folder.display(), e))?;
        if folder == source.root && entry.file_name() == format::CHUNKS_DIR {
            continue;
        }
        let path = entry.path();
        let kind = entry
            .file_type()
            .map_err(|e| super::io_failure(path.display(), e))?;
        if kind.is_dir() {
            local_repo_files(source, &path, out)?;
        } else if kind.is_file() {
            let name = path
                .strip_prefix(&source.root)
                .expect("walk remains under its root")
                .iter()
                .map(|part| {
                    part.to_str().ok_or_else(|| crate::failure::Failure {
                        kind: Kind::Invalid,
                        detail: "repository paths must be UTF-8".into(),
                    })
                })
                .collect::<Result<Vec<_>>>()?
                .join("/");
            format::check_file(&name)?;
            if !format::is_header(&name) {
                out.insert(name, path);
            }
        }
    }
    Ok(())
}

fn local_header_bytes(raw: &Stored, path: &Path) -> Result<Vec<u8>> {
    if path.is_file() {
        let bytes = fs::read(path).map_err(|e| super::io_failure(path.display(), e))?;
        if &ObjectRef::of(&bytes) != raw.id() {
            return fail(Kind::Integrity, "header changed during open");
        }
        return Ok(bytes);
    }
    for name in crate::store::folder_files(path, "")? {
        if !format::is_header(&name) { continue };
        let bytes = fs::read(path.join(&name)).map_err(|e| super::io_failure(&name, e))?;
        if &ObjectRef::of(&bytes) == raw.id() { return Ok(bytes); }
    }
    fail(Kind::Integrity, "the header changed during open")
}

#[cfg(test)]
mod blocking_tests {
    use super::*;
    use tokio::runtime::Handle;

    #[test]
    fn sync_miss_uses_an_independent_driver_inside_the_tensorfs_runtime() {
        let driver = crate::raw::runtime().unwrap();
        let caller = driver.handle().id();
        let actual = driver.block_on(async {
            blocking_fetch(None, async {
                let id = Handle::current().id();
                // Check the driver first so a regression cannot wedge the test.
                assert_ne!(id, caller);
                Ok(tokio::spawn(async { Handle::current().id() }).await.unwrap())
            })
        }).unwrap();
        assert_ne!(actual, caller);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn local_set_can_drive_a_synchronous_fetch_without_nested_block_on() {
        let caller = Handle::current().id();
        let id = tokio::task::LocalSet::new().run_until(async {
            blocking_fetch(None, async { Ok(Handle::current().id()) })
        }).await.unwrap();
        assert_ne!(id, caller);
    }

    #[tokio::test]
    async fn current_thread_network_miss_requires_async_ensure_but_resident_reads_work() {
        let dir = tempfile::tempdir().unwrap();
        let config = super::super::Config {
            cache_dir: dir.path().into(),
            endpoint: "https://example.invalid".into(),
            mirror: None,
            ca_der: None,
            token: None,
        };
        let client = super::super::Client::new(config).unwrap();
        let (header, weights, token) = crate::store::file::tests::fixture();
        let ck = client.view(&header.to_cbor().unwrap(), &[token.clone()], &super::super::Open::default()).unwrap();
        let model = ck.component("model").unwrap();
        assert_eq!(model.asset("tokenizer.json").unwrap(), token);
        let error = model.read_decoded("weight").unwrap_err();
        assert_eq!(error.kind, Kind::Unsupported);
        assert!(error.detail.contains("ensure"));
        // A non-offline network endpoint with a configured mirror can still hit the network on a
        // mirror miss, so CurrentThread must refuse synchronous misses there too.
        let empty_mirror = dir.path().join("empty-mirror");
        fs::create_dir_all(&empty_mirror).unwrap();
        let mirrored_client = super::super::Client::new(super::super::Config {
            cache_dir: dir.path().join("mirrored-cache"),
            endpoint: "https://example.invalid".into(),
            mirror: Some(empty_mirror),
            ca_der: None,
            token: None,
        })
        .unwrap();
        let mirrored_ck = mirrored_client
            .view(&header.to_cbor().unwrap(), &[token.clone()], &super::super::Open::default())
            .unwrap();
        let mirrored_err = mirrored_ck
            .component("model")
            .unwrap()
            .read_decoded("weight")
            .unwrap_err();
        assert_eq!(mirrored_err.kind, Kind::Unsupported);
        assert!(mirrored_err.detail.contains("ensure"));
        client.store.put_bytes(&weights).unwrap();
        assert_eq!(model.read_decoded("weight").unwrap(), weights);
    }

    #[test]
    fn read_or_fetch_pins_healed_objects_against_concurrent_gc() {
        let dir = tempfile::tempdir().unwrap();
        let (header, weights, token) = crate::store::file::tests::fixture();
        let origin_dir = dir.path().join("origin");
        let origin = Store::open(&origin_dir).unwrap();
        origin.put_bytes(&weights).unwrap();
        origin.put_bytes(&token).unwrap();

        let client = super::super::Client::new(super::super::Config {
            cache_dir: dir.path().join("cache"),
            endpoint: origin_dir.to_string_lossy().into_owned(),
            mirror: None,
            ca_der: None,
            token: None,
        })
        .unwrap();
        let ck = client
            .view(&header.to_cbor().unwrap(), &[], &super::super::Open::default())
            .unwrap();
        let token_ref = ObjectRef::of(&token);
        let old = std::time::Duration::from_secs(7200);

        let mut attempts = 0usize;
        let store = client.store.clone();
        let bytes = ck
            .data
            .read_or_fetch(
                || {
                    attempts += 1;
                    if attempts == 2 {
                        // Simulate aggressive GC firing between blocking_fetch returning and
                        // read() opening the freshly healed blob.
                        let blob_path = store.path(&token_ref).unwrap();
                        let ts = std::time::SystemTime::now().checked_sub(old).unwrap();
                        platform::durable::set_times(
                            &blob_path,
                            std::fs::FileTimes::new().set_modified(ts),
                        )
                        .unwrap();
                        let gc_store = store.clone();
                        std::thread::spawn(move || {
                            gc_store
                                .collect_garbage(u64::MAX, std::time::Duration::ZERO)
                                .unwrap()
                        })
                        .join()
                        .unwrap();
                    }
                    ck.data.raw.asset("model", "tokenizer.json")
                },
                || Selection::Assets {
                    component: "model".into(),
                    names: Some(vec!["tokenizer.json".into()]),
                },
            )
            .expect("read_or_fetch must keep healed objects pinned until read() completes");
        assert_eq!(attempts, 2);
        assert_eq!(bytes, token);
        assert!(client.store.holds(&token_ref));

        // Once read_or_fetch returns (dropping its Hold) and the checkpoint itself drops
        // (releasing its open-handle Hold), GC can reclaim the unpinned blob.
        drop(ck);
        let ts = std::time::SystemTime::now().checked_sub(old).unwrap();
        platform::durable::set_times(
            &client.store.path(&token_ref).unwrap(),
            std::fs::FileTimes::new().set_modified(ts),
        )
        .unwrap();
        let after = client
            .store
            .collect_garbage(u64::MAX, std::time::Duration::ZERO)
            .unwrap();
        assert!(after.objects >= 1);
        assert!(!client.store.holds(&token_ref));
    }
}
