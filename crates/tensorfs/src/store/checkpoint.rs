//! Reading a checkpoint: one cozytensors, its header and the chunks and assets it cites, from a
//! store or a plain folder. Bytes come from the chunks by offset; an encoded tensor's logical
//! bytes come through the reference decode.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use platform::durable;

use super::retention::{self, Hold};
use super::{fail, invalid, BorrowedObjects, Error, Result, Store};
use crate::format::{
    self, decode, is_header, Body, Component, Header, Location, ObjectRef,
    PartBytes, Pipeline, Tensor, Tree, CHUNKS_DIR,
};
use crate::io::{Copy, Dst, ReadOpts, Src};

type ChunkIndex = Arc<BTreeMap<String, (u64, usize)>>;

/// One cozytensors: its parsed header, and where its chunks and assets are read. Opening one
/// reads the header and nothing more; a chunk is found when it is read, so some may be absent
/// (a pull of some components, a thin folder). While open, it holds what it reads from a store.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    objects: Objects,
    id: ObjectRef,
    header: Arc<Header>,
    /// Each chunk's index and length by digest, built once for every read source of this open.
    chunk_index: Arc<OnceLock<ChunkIndex>>,
    #[cfg_attr(not(feature = "net"), allow(dead_code))]
    header_file: Option<PathBuf>,
    _hold: Option<Arc<Hold>>,
}

#[derive(Clone, Debug)]
enum Objects {
    Store(Store),
    /// A plain folder's `chunks/<sha256>`, else the cache.
    Folder { dir: PathBuf, cache: Option<Store> },
    /// A header that lives only in memory ([`Store::view`]): its own small objects, by digest,
    /// here; everything else from the store.
    Memory { store: Store, own: Arc<BTreeMap<String, Arc<[u8]>>> },
    /// Private metadata/own bytes live in `store`; authorized public bytes are borrowed read-only.
    Borrowed { store: Store, source: BorrowedObjects },
}

impl Store {
    /// The cozytensors whose header is `header`.
    pub fn checkpoint(&self, header: &ObjectRef) -> Result<Checkpoint> {
        let fence = retention::acquire(self)?;
        let parsed = Header::from_cbor(&self.read(header)?)?;
        let ck = Checkpoint::opened(Objects::Store(self.clone()), header.clone(), parsed, None)?;
        drop(fence);
        self.used(&header.sha256, ck.closure())?;
        self.maintain(0)?;
        Ok(ck)
    }

    /// The cozytensors whose header blob has digest `sha256` (strictly 64 lowercase hex chars).
    /// Resolves through the store's GC-trash-aware blob reader instead of manual path joins.
    pub fn checkpoint_by_digest(&self, sha256: &str) -> Result<Checkpoint> {
        let path = self.blob(sha256)?;
        let fence = retention::acquire(self)?;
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
        let header = ObjectRef { sha256: sha256.to_owned(), length: bytes.len() as u64 };
        let parsed = Header::from_cbor(&bytes)?;
        let ck = Checkpoint::opened(Objects::Store(self.clone()), header.clone(), parsed, None)?;
        drop(fence);
        self.used(&header.sha256, ck.closure())?;
        self.maintain(0)?;
        Ok(ck)
    }

    /// A header kept only in memory: `header` (cozytensors CBOR) and the objects it cites that
    /// no store holds (`own`, a view's graph), over the chunks and assets of this store, held
    /// while open. A live retention hold is written in this store; header/own bytes stay in memory.
    pub fn view(&self, header: &[u8], own: &[Vec<u8>]) -> Result<Checkpoint> {
        let parsed = Header::from_cbor(header)?;
        let own: BTreeMap<String, Arc<[u8]>> = own.iter().map(|b| (ObjectRef::of(b).sha256, Arc::from(b.as_slice()))).collect();
        let objects = Objects::Memory { store: self.clone(), own: Arc::new(own) };
        let _fence = retention::acquire(self)?;
        Checkpoint::opened(objects, ObjectRef::of(header), parsed, None)
    }

    /// A derived view owned by this store, with only explicitly borrowed public source bytes.
    /// Header, own objects and retention metadata are written here, never in the source store.
    pub fn view_from(&self, header: &[u8], own: &[Vec<u8>], borrowed: BorrowedObjects) -> Result<Checkpoint> {
        let parsed = Header::from_cbor(header)?;
        let _fence = retention::acquire(self)?;
        for bytes in own { self.put(bytes.as_slice(), None)?; }
        for object in parsed.objects() {
            if !self.holds(object) && !borrowed.holds(object) {
                return Err(Error::Absent(object.sha256.clone()));
            }
        }
        let id = self.put(header, None)?;
        Checkpoint::opened(Objects::Borrowed { store: self.clone(), source: borrowed }, id, parsed, None)
    }

    /// The tree document `tree`.
    pub fn tree(&self, tree: &ObjectRef) -> Result<Tree> {
        Ok(Tree::from_json(&self.read(tree)?)?)
    }

    /// The cozytensors of commit `tree`.
    pub fn at_checkpoint(&self, tree: &ObjectRef) -> Result<Checkpoint> {
        let fence = retention::acquire(self)?;
        let parsed = self.tree(tree)?;
        let header = parsed.header()?.1;
        let ck = Checkpoint::opened(Objects::Store(self.clone()), header.clone(), Header::from_cbor(&self.read(header)?)?, None)?;
        let files = std::iter::once(tree).chain(parsed.files.values());
        if let Some(hold) = &ck._hold {
            hold.extend(files.clone().map(|o| o.sha256.clone()))?;
        }
        drop(fence);
        self.used(&tree.sha256, files.chain(ck.closure()))?;
        self.maintain(0)?;
        Ok(ck)
    }
}

impl Checkpoint {
    /// Holds the header and what it cites in the store it reads, and the snapshot folder it is in.
    fn opened(objects: Objects, id: ObjectRef, header: Header, header_file: Option<PathBuf>) -> Result<Self> {
        let hold = match &objects {
            Objects::Store(store) | Objects::Folder { cache: Some(store), .. } | Objects::Memory { store, .. }
                | Objects::Borrowed { store, .. } => {
                let mut held: Vec<String> = std::iter::once(&id).chain(header.objects()).map(|o| o.sha256.clone()).collect();
                if let Objects::Folder { dir, .. } = &objects {
                    let real = platform::durable::canonical(dir).ok();
                    let snapshot = real.as_deref().and_then(|r| r.strip_prefix(store.root().join("snapshots")).ok());
                    held.extend(snapshot.and_then(|p| p.iter().next()?.to_str().map(str::to_owned)));
                }
                Some(Hold::new(store, held)?)
            }
            Objects::Folder { cache: None, .. } => None,
        };
        Ok(Self {
            objects,
            id,
            header: Arc::new(header),
            chunk_index: Arc::default(),
            header_file,
            _hold: hold,
        })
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
        let _fence = cache.map(retention::acquire).transpose()?;
        if dir.is_file() {
            let parent = dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let (id, parsed) = read_thin_header(dir)?;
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
            Objects::Borrowed { .. } => return self.object(object),
        };
        if let Some(store) = store {
            let path = store.path(object)?;
            // Preserve a moving GC object's readable copy, but never mask EACCES,
            // ELOOP or another I/O failure by trying a different physical copy.
            for path in [&path, &store.trash(&object.sha256), &path] {
                if let Some(file) = verification_open(path)? {
                    file.lock_shared().map_err(fail("lock", path))?;
                    return Ok(file);
                }
            }
        }
        Err(Error::Absent(object.sha256.clone()))
    }

    /// Export only a component's config and support files to `dir`, each replaced atomically.
    /// Missing assets refuse before any directory is created; this never downloads weights.
    /// The caller classifies `dir` for the cache.
    pub fn export_component_files(&self, name: &str, dir: &Path) -> Result<PathBuf> {
        let component = self.component(name)?;
        for object in component.assets.values() {
            if !self.holds(object)? {
                return Err(Error::Absent(object.sha256.clone()));
            }
        }
        let config = crate::format::config_json(&component.config);
        let files = std::iter::once((component.config_name(), Ok(config)))
            .chain(component.assets.keys().map(|n| (n.as_str(), self.asset(&component.name, n))));
        for (name, bytes) in files {
            let path = dir.join(name);
            let parent = path.parent().unwrap_or(dir);
            fs::create_dir_all(parent).map_err(fail("create", parent))?;
            durable::replace(&path, &bytes?, 0o644).map_err(|e| fail("write", &path)(e.into()))?;
        }
        Ok(dir.to_path_buf())
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// The header, shared rather than copied.
    pub(crate) fn shared_header(&self) -> Arc<Header> {
        self.header.clone()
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

    /// Chunk `i`'s file (`i` indexes `Header::chunks`).
    pub fn chunk(&self, i: usize) -> Result<File> {
        match self.header.chunks.get(i) {
            Some(chunk) => self.object(chunk),
            None => Err(format::Error::Invalid(format!("no chunk {i}")).into()),
        }
    }

    /// Where chunk `i` is read: the folder's copy when it has one, else the store's.
    pub fn chunk_path(&self, i: usize) -> PathBuf {
        let sha256 = &self.header.chunks[i].sha256;
        match &self.objects {
            Objects::Store(store) | Objects::Memory { store, .. } => store.object_path(sha256),
            Objects::Borrowed { store, source } => {
                let object = &self.header.chunks[i];
                if store.holds(object) { store.object_path(sha256) }
                else { source.path(object).unwrap_or_else(|| store.object_path(sha256)) }
            },
            Objects::Folder { dir, cache } => {
                let own = dir.join(CHUNKS_DIR).join(sha256);
                match (own.exists(), cache) {
                    (false, Some(cache)) => cache.object_path(sha256),
                    _ => own,
                }
            }
        }
    }

    /// Any object of its closure (a chunk, an asset), opened to read.
    pub fn object(&self, object: &ObjectRef) -> Result<File> {
        match &self.objects {
            Objects::Store(store) => store.file(object),
            Objects::Borrowed { store, source } => {
                if store.holds(object) { store.file(object) } else { source.file(object) }
            },
            Objects::Memory { store, own } => match own.get(&object.sha256) {
                Some(bytes) => frozen(store, bytes),
                None => store.file(object),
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

    /// True when `object` can be read here.
    pub fn holds(&self, object: &ObjectRef) -> Result<bool> {
        match &self.objects {
            Objects::Store(store) => store.reuse(object),
            Objects::Borrowed { store, source } => Ok(store.holds(object) || source.holds(object)),
            Objects::Memory { store, own } => Ok(own.contains_key(&object.sha256) || store.reuse(object)?),
            Objects::Folder { dir, cache } => Ok(folder_file(dir, object)?.is_some()
                || cache.as_ref().map(|c| c.reuse(object)).transpose()?.unwrap_or(false)),
        }
    }

    /// Asset `name` of `component`.
    pub fn asset(&self, component: &str, name: &str) -> Result<Vec<u8>> {
        let Some(object) = self.component(component)?.assets.get(name) else {
            return Err(format::Error::Invalid(format!("{component} has no asset {name:?}")).into());
        };
        if let Objects::Memory { own, .. } = &self.objects {
            if let Some(bytes) = own.get(&object.sha256) {
                return Ok(bytes.to_vec());
            }
        }
        let mut bytes = Vec::with_capacity(object.length as usize);
        (self.object(object)?.read_to_end(&mut bytes)).map_err(fail("read", name))?;
        Ok(bytes)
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

    /// Reads multiple `(location, buffer)` host targets in one batched engine call:
    /// each referenced chunk file is opened once, spans are sorted in chunk/offset order
    /// and coalesced so `MERGE_GAP` and `O_DIRECT` work across targets.
    pub fn read_targets_host(&self, targets: &mut [(&Location, &mut [u8])]) -> Result<()> {
        self.read_targets_host_with(targets, &ReadOpts::default()).map(drop)
    }

    /// Like [`Checkpoint::read_targets_host`], with explicit [`ReadOpts`].
    pub fn read_targets_host_with(
        &self,
        targets: &mut [(&Location, &mut [u8])],
        opts: &ReadOpts,
    ) -> Result<crate::io::ReadStats> {
        if targets.is_empty() {
            return Ok(crate::io::ReadStats::default());
        }
        let mut spans: Vec<(usize, u64, Dst)> = Vec::with_capacity(targets.len());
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
                spans.push((s.chunk, s.start, Dst::host(head)));
                rest = tail;
            }
        }
        if spans.is_empty() {
            return Ok(crate::io::ReadStats::default());
        }
        spans.sort_by_key(|&(chunk, start, _)| (chunk, start));
        let mut files = BTreeMap::new();
        for &(chunk, ..) in &spans {
            if let std::collections::btree_map::Entry::Vacant(e) = files.entry(chunk) {
                e.insert(self.chunk(chunk)?);
            }
        }
        let copies: Vec<Copy> = spans
            .iter()
            .map(|&(chunk, offset, dst)| Copy { src: Src::File(&files[&chunk], offset), dst })
            .collect();
        // SAFETY: every destination comes from a distinct disjoint `&mut [u8]` slice in `targets`,
        // borrowed exclusively for the duration of this synchronous read. Do NOT run
        // `io::coalesce` here: callers pass arbitrary separate allocations whose addresses might
        // happen to be adjacent, and coalescing them into one slice would be UB. `io::host::fill`
        // already merges neighbouring file reads via `MERGE_GAP` while writing each destination
        // slice separately.
        #[allow(unsafe_code)]
        unsafe { crate::io::read(&copies, opts) }.map_err(|e| {
            fail("read", self.chunk_path(spans[e.copy].0))(e.source)
        })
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

    /// A tensor's logical bytes, in its dtype: encoded parts go through the reference decode.
    pub fn read(&self, component: &str, key: &str) -> Result<Vec<u8>> {
        let tensor = self.tensor(component, key)?;
        let raw = |at: &Location| {
            let mut buf = vec![0; at.length as usize];
            self.bytes_into(at, &mut buf).map(|()| buf)
        };
        match &tensor.body {
            Body::Data(at) => raw(at),
            Body::Encoded { encoding, parts } => {
                let bytes = parts
                    .iter()
                    .map(|p| raw(&p.at()))
                    .collect::<Result<Vec<_>>>()?;
                let views: BTreeMap<&str, PartBytes> = parts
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
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = store.root().join("tmp").join(format!(".tensorfs-view-{}-{n}", std::process::id()));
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

/// The chunks the tensors of `components` (every component when `None`) live in, then their
/// assets; each once.
pub fn wanted(header: &Header, components: Option<&[String]>) -> Result<Vec<ObjectRef>> {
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
    for a in assets {
        if !out.contains(&a) {
            out.push(a);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn checkpoint_by_digest_validates_hex_and_recovers_from_gc_trash() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();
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
        drop(ck);

        // Move header blob into `tmp/gc/<sha256>` to simulate an in-flight GC sweep:
        // `checkpoint_by_digest` must still recover via `open_blob` trash lookup.
        let blob_path = store.path(&header_ref).unwrap();
        let trash_dir = store.root().join("tmp").join("gc");
        fs::create_dir_all(&trash_dir).unwrap();
        let trash_path = trash_dir.join(&header_ref.sha256);
        fs::rename(&blob_path, &trash_path).unwrap();

        let recovered = store.checkpoint_by_digest(&header_ref.sha256).unwrap();
        assert_eq!(recovered.id(), &header_ref);
        assert_eq!(recovered.read("model", "weight").unwrap(), weights);
    }

    #[test]
    fn read_targets_host_batches_multiple_locations_and_spans() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path()).unwrap();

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
}
