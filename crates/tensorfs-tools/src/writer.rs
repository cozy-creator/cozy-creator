//! The writer: one cozytensors out, component by component, into the store or an upload.
//!
//! - `component(name, class, config, config_file)` declares a component and hands back its
//!   [`ComponentWriter`]: `put` tensors, `copy_as` them from another checkpoint, add `asset`s.
//!   The header is sealed at `commit`.
//! - Parts stream into the writer's spool; `commit` packs them into block-scoped `<= 64 MiB`
//!   aligned slabs by the chunk rule (`format::layout`), never mixing different numbered
//!   transformer blocks in the same chunk and keeping `>= 16 MiB` block tensors packed with their
//!   block instead of breaking them out into standalone chunks.
//! - `copy_as` takes a tensor from any checkpoint and lays it out under the same block-scoped
//!   chunk rule.
//! - With a base, every base component, tensor and asset not written again carries over.
//! - Order is data: components in the base's order, then in order of declaration; tensors in
//!   the order the producer `put`s or copies them (a base's keep the base's order, ones written
//!   again keep their place), or as `set_order` says. Nothing is sorted.
//! - `Source::Reuse` and `reuse_asset` reference objects already stored elsewhere (another
//!   store, an origin): never read or copied, and not required here.
//! - A keyed writer journals finished tensors and assets and, reopened after a crash, skips them
//!   (`has`); the producer declares its components again. Its fence is `flock` on an O_CLOEXEC
//!   descriptor: a forked child holds it only until it execs, and a second opener waits.
//! - The writer holds every object it refers to until it commits or ends.
//! - An uploading writer hands each object to its [`Upload`] as it seals it and, at commit, the
//!   header with its repo files.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use platform::durable::FileId;
use serde::{Deserialize, Serialize};

use crate::err;
use crate::format::layout::{self, GRID};
use crate::format::{
    self, segment, Body, ClassRef, Component, Config, Dtype, Encoding, Header, Metadata,
    ObjectRef, Part, Pipeline, Tensor, Tree, Value, CONFIG_FILE,
};
use crate::store::retention::Hold;
use crate::store::{fail, is_name, Admission, Checkpoint, Error, Result, Store};

const SPOOL: &str = "spool";
const JOURNAL: &str = "journal";
const LOCK: &str = "lock";
/// Keyless writers' directories; no key starts with a dot.
const ANONYMOUS: &str = ".anon-";
/// Flush the crash-recovery journal after this many spooled/written bytes accumulate.
const JOURNAL_FLUSH_BYTES: u64 = 16 << 20;
/// Padding between packed parts, which never reaches an alignment unit.
const ZEROS: [u8; layout::ALIGN as usize] = [0; layout::ALIGN as usize];

/// What `put` writes: a plain tensor's bytes, or an encoded tensor's parts.
pub enum Data<'a> {
    Plain(Source<'a>),
    Encoded {
        encoding: Encoding,
        parts: Vec<PartData<'a>>,
    },
}

/// One part of an encoded tensor for `put`: its role, stored dtype and shape, and its bytes.
pub struct PartData<'a> {
    pub role: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub data: Source<'a>,
}

/// A temporary part file in the writer's directory, removed on drop.
pub struct Scratch {
    file: Option<File>,
    path: PathBuf,
}
impl Scratch {
    fn file(&mut self) -> &mut File {
        self.file.as_mut().expect("live temporary part")
    }
}
impl Read for Scratch {
    /// At its end, it fails if the disk refused any of it: that was read as it was before, once it had left memory.
    fn read(&mut self, into: &mut [u8]) -> io::Result<usize> {
        let file = self.file();
        let read = file.read(into)?;
        if read == 0 && !into.is_empty() {
            // Emptied first, so that nothing is written for the flush.
            file.set_len(0)?;
            file.sync_data()?;
        }
        Ok(read)
    }
}
impl Write for Scratch {
    fn write(&mut self, from: &[u8]) -> io::Result<usize> {
        self.file().write(from)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl Seek for Scratch {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.file().seek(to)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        drop(self.file.take()); // Windows must close the file before unlinking it.
        let _ = fs::remove_file(&self.path);
    }
}

/// A part's bytes.
pub enum Source<'a> {
    Read(&'a mut dyn Read),
    /// A part of 16 MiB or more already stored as objects on the 64 MiB grid from its first byte:
    /// referenced by digest, never read or copied, and not required here.
    Reuse(Vec<ObjectRef>),
}

/// A finished tensor; one journal line. A plain tensor is one part with role `""`; an encoded
/// tensor's parts are in the producer's order.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Entry {
    component: String,
    /// Keep placement metadata with the tensor through replacement and resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    group_id: Option<u32>,
    key: String,
    dtype: Dtype,
    shape: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    encoding: Option<Encoding>,
    parts: Vec<(String, Stored)>,
}

type Name = (String, String);

impl Entry {
    fn name(&self) -> Name {
        (self.component.clone(), self.key.clone())
    }
    fn stored(&self) -> impl Iterator<Item = &Stored> {
        self.parts.iter().map(|(_, s)| s)
    }
}

/// Tensors in the order they were recorded, with an index by name. Writing a tensor again
/// keeps its place.
#[derive(Default)]
struct Tensors {
    list: Vec<Entry>,
    index: HashMap<Name, usize>,
}

impl Tensors {
    fn insert(&mut self, e: Entry) {
        match self.index.get(&e.name()) {
            Some(&i) => self.list[i] = e,
            None => {
                self.index.insert(e.name(), self.list.len());
                self.list.push(e);
            }
        }
    }
    fn get(&self, name: &Name) -> Option<&Entry> {
        self.index.get(name).map(|&i| &self.list[i])
    }
    fn retain(&mut self, keep: impl FnMut(&Entry) -> bool) {
        self.list.retain(keep);
        self.index = (self.list.iter().enumerate())
            .map(|(i, e)| (e.name(), i))
            .collect();
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Stored {
    dtype: Dtype,
    shape: Vec<u64>,
    length: u64,
    at: At,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum At {
    /// Its own objects, split on the grid.
    Grid(Vec<ObjectRef>),
    /// At this offset of the spool.
    Spool(u64),
    /// Objects on the grid that need not be here (`Source::Reuse`).
    Reused(Vec<ObjectRef>),
}

/// A conversion bound to a writer: its identity, and the tensors it selected. A journal without
/// `quantize` still replays its lines.
struct Conversion {
    identity: String,
    normalization: bool,
    keys: BTreeSet<Name>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Line {
    Quantization {
        identity: String,
        /// Independent BF16 normalization shares this journal and tensor transaction.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        normalization: bool,
        /// Reserve the full selection, including not-yet-written tensors, across operations.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selected: Option<Vec<Name>>,
    },
    Tensor(Entry),
    Asset {
        component: String,
        name: String,
        object: ObjectRef,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        reused: bool,
    },
}

/// A component's declaration: what the header says of it besides tensors and assets.
#[derive(Clone, Debug, Default)]
struct Spec {
    name: String,
    class: ClassRef,
    config: Config,
    config_file: Option<String>,
    /// Open, namespaced `cozytensors/2` architecture tag (required when `format_version == V2`).
    arch: Option<String>,
    /// Explicit `GroupKind` overrides for `group_id`s in `cozytensors/2`.
    group_kinds: BTreeMap<u32, format::GroupKind>,
}

/// Where a writer's objects go beyond its store: each one as it seals (or is found already held),
/// then at commit the header's bytes with the repo files. `tensorfs`'s streaming upload is one.
pub trait Upload: Send + Sync + fmt::Debug {
    /// `object`, now held by `store`.
    fn sealed(&self, store: &Store, object: &ObjectRef) -> err::Result<()>;
    /// The committed header and the repo files; answers the tree the destination now holds.
    fn commit(&self, header: Vec<u8>, repo: &BTreeMap<String, ObjectRef>) -> err::Result<Tree>;
}

/// Run on the header's metadata and components just before a commit makes the header.
pub(crate) type BeforeCommit = Box<dyn Fn(&mut Metadata, &[Component]) + Send + Sync>;

/// Where the objects and the header go.
#[derive(Clone, Debug)]
enum Dest {
    Store(Store),
    /// Objects handed to `upload` as they seal; at commit, the header with the repo files.
    Upload {
        store: Store,
        upload: Arc<dyn Upload>,
    },
}

/// One cozytensors being written into a store or an upload; sealed at `commit`.
pub struct Writer {
    dest: Dest,
    dir: PathBuf,
    key: Option<String>,
    /// Held until commit or abandon.
    fence: Option<File>,
    hold: Option<Arc<Hold>>,
    base: Option<Checkpoint>,
    pipeline: Option<Pipeline>,
    /// Components declared, in order.
    specs: Vec<Spec>,
    /// `set_order`: (component, key) → rank; and components by their first ranked tensor.
    order: HashMap<Name, usize>,
    components_ranked: bool,
    metadata: Metadata,
    tensors: Tensors,
    /// The conversions bound to this writer, each with the tensors it selected.
    conversions: Vec<Conversion>,
    /// (component, asset name) → (object, given by `reuse_asset`).
    assets: BTreeMap<Name, (ObjectRef, bool)>,
    /// Model files given to `repo_file` (README, LICENSE).
    repo: BTreeMap<String, ObjectRef>,
    /// Target header format version (`V1` = `cozytensors/1`, `V2` = `cozytensors/2`).
    format_version: format::HeaderVersion,
    spool: File,
    spool_len: u64,
    /// Set once an ephemeral commit starts hole-punching consumed spool ranges; poisons retry.
    spool_reclaimed: bool,
    journal: Option<File>,
    /// Journal lines whose bytes are not yet durable.
    pending: Vec<u8>,
    unflushed: u64,
    buffer: Vec<u8>,
    committed: Option<ObjectRef>,
    published: Option<ObjectRef>,
    before_commit: Option<BeforeCommit>,
}

/// One component of a [`Writer`]: borrowed from it by [`Writer::component`] or [`Writer::get`].
pub struct ComponentWriter<'w> {
    w: &'w mut Writer,
    name: String,
    group_id: Option<u32>,
}

impl Writer {
    /// A writer of a new cozytensors in `store`, starting from `base` when given. With `key`,
    /// it resumes what an interrupted writer of that key journaled, and waits while one holds it.
    /// The committed header is cached like any other use.
    pub fn open(store: &Store, base: Option<&Checkpoint>, key: Option<&str>) -> Result<Writer> {
        let writers = store.root().join("tmp").join("writers");
        let name = match key {
            Some(key) if is_name(key, 200) => key.to_owned(),
            Some(key) => return Err(bad(format!("{key:?} is not a writer key"))),
            None => {
                sweep_anonymous(&writers)?;
                static NEXT: AtomicU64 = AtomicU64::new(0);
                let n = NEXT.fetch_add(1, Ordering::Relaxed);
                format!("{ANONYMOUS}{}-{n}", std::process::id())
            }
        };
        Writer::open_dest(Dest::Store(store.clone()), writers.join(name), key, base)
    }

    fn open_dest(dest: Dest, dir: PathBuf, key: Option<&str>, base: Option<&Checkpoint>) -> Result<Writer> {
        let fence = fence(&dir)?;
        let guard_store = dest.store().cloned();
        let _acquisition = guard_store.as_ref().map(Store::gc_read);
        let spool = open(&dir.join(SPOOL), key.is_none(), false)?;
        let journal = key.map(|_| open(&dir.join(JOURNAL), false, true)).transpose()?;
        let objects: Vec<String> = base.map_or_else(Vec::new, |b| std::iter::once(b.id()).chain(b.header().objects()).map(|o| o.sha256.clone()).collect());
        let hold = dest.store().map(|store| Hold::new(store, objects)).transpose()?;
        let mut writer = Writer {
            dest,
            dir,
            key: key.map(str::to_owned),
            fence: Some(fence),
            hold,
            base: base.cloned(),
            pipeline: None,
            specs: Vec::new(),
            order: HashMap::new(),
            components_ranked: false,
            metadata: Metadata::new(),
            tensors: Tensors::default(),
            conversions: Vec::new(),
            assets: BTreeMap::new(),
            repo: BTreeMap::new(),
            format_version: base.map_or(format::HeaderVersion::V1, |b| b.header().version()),
            spool,
            spool_len: 0,
            spool_reclaimed: false,
            journal,
            pending: Vec::new(),
            unflushed: 0,
            buffer: vec![0; 1 << 20],
            committed: None,
            published: None,
            before_commit: None,
        };
        if writer.journal.is_some() {
            writer.resume()?;
        }
        writer.retain_referenced()?;
        Ok(writer)
    }

    /// What `model_index.json` held: the pipeline's class and config.
    pub fn pipeline(&mut self, class: ClassRef, config: Config) {
        unversioned("the pipeline", &class);
        self.pipeline = Some(Pipeline { class, config });
    }

    /// A conversion's immutable selection owns its part of the resume journal: entries without
    /// its binding are never mistaken for its completed work.
    pub fn bind_quantization(&mut self, identity: &str, selected: &[(String, String)]) -> Result<()> {
        self.bind_conversion(identity, selected, false)
    }

    pub fn bind_normalization(&mut self, identity: &str, selected: &[(String, String)]) -> Result<()> {
        self.bind_conversion(identity, selected, true)
    }

    /// Several conversions may share one writer (a recipe encodes each component in its own call):
    /// each owns the tensors it selected, and a resumed one adopts only its own.
    fn bind_conversion(&mut self, identity: &str, selected: &[(String, String)], normalization: bool) -> Result<()> {
        if self.conversions.iter().any(|c| c.identity == identity && c.normalization == normalization) {
            return Ok(());
        }
        if let Some((component, key)) = selected.iter().find(|name| self.conversions.iter().any(|c| c.keys.contains(*name))) {
            return Err(bad(format!("{component}/{key} is selected by another conversion of this writer")));
        }
        if selected.iter().any(|(component, key)| self.has(component, key)) {
            return Err(bad("selected tensor was written without this quantization identity"));
        }
        self.record(Line::Quantization { identity: identity.into(), normalization, selected: Some(selected.to_vec()) }, 0)?;
        self.flush()
    }

    /// A temporary part belongs to this fenced writer's work directory. A crash
    /// leaves it to the existing writer sweep; ordinary cleanup removes it below.
    pub fn scratch(&self) -> Result<Scratch> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = self.dir.join(format!("quantize-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
                Ok(file) => return Ok(Scratch { file: Some(file), path }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(fail("create quantization part", path)(error)),
            }
        }
    }

    /// Declares component `name` (again: its class and config change, its tensors stay) and
    /// hands it back. `config_file` names the source file; None preserves a known filename.
    pub fn component(
        &mut self,
        name: &str,
        class: ClassRef,
        config: Config,
        config_file: Option<&str>,
    ) -> Result<ComponentWriter<'_>> {
        if !segment(name) {
            return Err(bad(format!("component name {name:?} is not one plain path segment")));
        }
        class.check(name)?;
        unversioned(name, &class);
        let config_file = match config_file {
            Some(file) => (file != CONFIG_FILE).then(|| file.to_owned()),
            None => match self.specs.iter().find(|spec| spec.name == name) {
                Some(spec) => spec.config_file.clone(),
                None => self.base.as_ref()
                    .and_then(|base| base.components().iter().find(|component| component.name == name))
                    .and_then(|component| component.config_file.clone()),
            },
        };
        match self.specs.iter_mut().find(|s| s.name == name) {
            Some(s) => {
                s.class = class;
                s.config = config;
                s.config_file = config_file;
            }
            None => self.specs.push(Spec {
                name: name.to_owned(),
                class,
                config,
                config_file,
                arch: None,
                group_kinds: BTreeMap::new(),
            }),
        }
        Ok(self.get(name))
    }

    /// Select the header format major version written by [`Writer::commit`] (`V1` = `cozytensors/1`,
    /// `V2` = `cozytensors/2` execution-ready 256B-aligned contiguous group slabs).
    pub fn set_format_version(&mut self, version: format::HeaderVersion) {
        self.format_version = version;
    }

    /// Declare the open, namespaced `cozytensors/2` architecture tag for `component` (e.g.
    /// `"cozy.minimax_h3.dit/1"` or `"alice/my_dit/1"`).
    pub fn set_component_arch(&mut self, component: &str, arch: impl Into<String>) -> Result<()> {
        if !segment(component) {
            return Err(bad(format!(
                "component name {component:?} is not one plain path segment"
            )));
        }
        let arch = arch.into();
        if !format::is_valid_arch(&arch) {
            return Err(bad(format!(
                "component {component:?}: invalid cozytensors/2 arch {arch:?}"
            )));
        }
        match self.specs.iter_mut().find(|s| s.name == component) {
            Some(s) => s.arch = Some(arch),
            None => self.specs.push(Spec {
                name: component.to_owned(),
                arch: Some(arch),
                ..Spec::default()
            }),
        }
        Ok(())
    }

    /// Record the [`format::GroupKind`] for `(component, group_id)` in `cozytensors/2`.
    pub fn set_group_kind(
        &mut self,
        component: &str,
        group_id: u32,
        kind: format::GroupKind,
    ) -> Result<()> {
        if !segment(component) {
            return Err(bad(format!(
                "component name {component:?} is not one plain path segment"
            )));
        }
        if !kind.matches_group_id(group_id) {
            return Err(bad(format!(
                "component {component:?}: group {group_id} does not match kind {kind:?}"
            )));
        }
        match self.specs.iter_mut().find(|s| s.name == component) {
            Some(s) => {
                s.group_kinds.insert(group_id, kind);
            }
            None => {
                let mut group_kinds = BTreeMap::new();
                group_kinds.insert(group_id, kind);
                self.specs.push(Spec {
                    name: component.to_owned(),
                    group_kinds,
                    ..Spec::default()
                });
            }
        }
        Ok(())
    }

    /// Component `name`, declared or not: a new one has an unknown class and an empty config
    /// until [`Writer::component`] gives them (or a base has them).
    pub fn get(&mut self, name: &str) -> ComponentWriter<'_> {
        ComponentWriter {
            w: self,
            name: name.to_owned(),
            group_id: None,
        }
    }

    /// A header metadata field; it overrides the base's.
    pub fn set_metadata(&mut self, key: &str, value: Value) {
        self.metadata.insert(key.to_owned(), value);
    }

    /// Written (or journaled by an interrupted writer of this key); base tensors don't count.
    pub fn has(&self, component: &str, key: &str) -> bool {
        self.tensors.index.contains_key(&(component.to_owned(), key.to_owned()))
    }

    /// Its objects go to `upload` as they seal, and its header to it at commit (with the repo
    /// files). The local checkpoint commits first and remains available when the upload fails.
    pub fn uploading(&mut self, upload: Arc<dyn Upload>) {
        if let Dest::Store(store) = &self.dest {
            self.dest = Dest::Upload { store: store.clone(), upload };
        }
    }

    /// `hook` runs on the header's metadata and components just before commit makes the header.
    pub fn before_commit(&mut self, hook: impl Fn(&mut Metadata, &[Component]) + Send + Sync + 'static) {
        self.before_commit = Some(Box::new(hook));
    }

    /// The header, once committed.
    pub fn committed(&self) -> Option<&ObjectRef> {
        self.committed.as_ref()
    }

    /// This writer's exact tree, once its endpoint's conditional repo update succeeded.
    pub fn published(&self) -> Option<&ObjectRef> {
        self.published.as_ref()
    }

    /// A repo file (README, LICENSE): never inside the cozytensors. Into the store it is an
    /// object listed by [`Writer::repo_files`] and kept with the header.
    pub fn repo_file(&mut self, path: &str, bytes: &[u8]) -> Result<()> {
        self.live()?;
        format::check_file(path)?;
        if format::is_header(path) {
            return Err(bad(format!("{path:?} names a header, not a repo file")));
        }
        // Use `Dest::put_bytes` for both Store and Upload so `store.admit(None)` (`maintain(0)`)
        // runs strictly BEFORE the shared GC fence is acquired in `Admit::finish` (TV-1).
        let object = self.dest.put_bytes(&self.dir, bytes, self.hold.as_ref())?;
        self.repo.insert(path.to_owned(), object);
        self.retain_referenced()
    }

    /// The repo files given to [`Writer::repo_file`].
    pub fn repo_files(&self) -> &BTreeMap<String, ObjectRef> {
        &self.repo
    }

    /// Lays out the chunks in header order and writes the header: into the store, a use of it
    /// with the repo files. The journal and spool go; the writer is spent.
    pub fn commit(&mut self) -> Result<ObjectRef> {
        self.commit_with(&|_, _| {})
    }

    /// [`Writer::commit`], telling `progress(done, total)` the spooled bytes packed into chunks so
    /// far: packing a model of many small tensors copies most of its bytes.
    pub fn commit_with(&mut self, progress: &dyn Fn(u64, u64)) -> Result<ObjectRef> {
        self.live()?;
        if self.format_version == format::HeaderVersion::V2 {
            return self.commit_v2_with(progress);
        }
        let base = self.base.take();
        let built = self.assemble(base.as_ref());
        self.base = base;
        let (specs, grouped, assets) = built?;
        self.present()?;

        let list: Vec<(&Entry, &str, &Stored)> = (grouped.iter())
            .flatten()
            .flat_map(|e| e.parts.iter().map(move |(role, s)| (e, role.as_str(), s)))
            .collect();
        let items: Vec<layout::Item> = (list.iter())
            .map(|(e, _, s)| layout::Item {
                component: &e.component,
                key: &e.key,
                length: s.length,
                standalone: matches!(s.at, At::Grid(_) | At::Reused(_)),
                group_id: e.group_id,
            })
            .collect();
        let plan = layout::plan(&items);

        struct ChunkSlice {
            dst_offset: u64,
            spool_offset: u64,
            length: u64,
            item: usize,
        }

        let mut chunks: Vec<Option<ObjectRef>> = vec![None; plan.chunks.len()];
        let mut packs: BTreeMap<usize, Vec<ChunkSlice>> = BTreeMap::new();
        for (i, (_, _, s)) in list.iter().enumerate() {
            match &s.at {
                At::Grid(objects) | At::Reused(objects) => {
                    for (j, object) in objects.iter().enumerate() {
                        chunks[plan.places[i].chunk as usize + j] = Some(object.clone());
                    }
                }
                At::Spool(spool_base) if s.length > 0 => {
                    let place = plan.places[i];
                    let mut chunk_idx = place.chunk as usize;
                    let mut dst_offset = place.offset;
                    let mut spool_offset = *spool_base;
                    let mut left = place.length;
                    while left > 0 {
                        let room = plan.chunks[chunk_idx] - dst_offset;
                        let take = left.min(room);
                        packs.entry(chunk_idx).or_default().push(ChunkSlice {
                            dst_offset,
                            spool_offset,
                            length: take,
                            item: i,
                        });
                        left -= take;
                        spool_offset += take;
                        chunk_idx += 1;
                        dst_offset = 0;
                    }
                }
                At::Spool(_) => {}
            }
        }
        let total: u64 = packs
            .values()
            .flatten()
            .map(|slice| slice.length)
            .sum();
        let mut packed = 0;
        progress(packed, total);
        if self.key.is_none() {
            // Drop any speculative EOF preallocation (e.g. XFS delayed allocation) before packing.
            let _ = self.spool.set_len(self.spool_len);
        }
        for (chunk, mut slices) in packs {
            slices.sort_by_key(|s| s.dst_offset);
            let mut admit = self.dest.admit(self.hold.as_ref())?;
            let mut end = 0;
            for slice in &slices {
                write_zeros(&mut admit, slice.dst_offset - end, &self.dir)?;
                let mut spool = &self.spool;
                spool
                    .seek(SeekFrom::Start(slice.spool_offset))
                    .map_err(fail("seek", self.dir.join(SPOOL)))?;
                let what = format!("{}/{}", list[slice.item].0.component, list[slice.item].0.key);
                pour(&mut spool, &mut admit, slice.length, &mut self.buffer, &what)?;
                end = slice.dst_offset + slice.length;
                packed += slice.length;
            }
            let object = admit.finish()?;
            debug_assert_eq!(object.length, plan.chunks[chunk]);
            chunks[chunk] = Some(object);
            if self.key.is_none() {
                for slice in &slices {
                    self.spool_reclaimed = true;
                    punch_consumed_spool_range(&self.spool, slice.spool_offset, slice.length);
                }
            }
            progress(packed, total);
        }

        let mut places = plan.places.iter();
        let components: Vec<Component> = (specs.into_iter().zip(&grouped).zip(assets))
            .map(|((spec, entries), assets)| Component {
                tensors: (entries.iter())
                    .map(|e| tensor(e, &mut places))
                    .collect(),
                name: spec.name,
                class: spec.class,
                config: spec.config,
                assets,
                config_file: spec.config_file,
            })
            .collect();
        let chunks = (chunks.into_iter())
            .map(|c| c.expect("every chunk is laid"))
            .collect();
        let mut metadata = (self.base.as_ref()).map_or_else(Metadata::new, |b| b.header().metadata.clone());
        // What wrote the base did not write this one.
        metadata.remove(crate::format::Provenance::KEY);
        metadata.extend(self.metadata.clone());
        if let Some(hook) = &self.before_commit {
            hook(&mut metadata, &components);
        }
        let pipeline = self.pipeline.clone().or_else(|| self.base.as_ref()?.pipeline().cloned());
        let mut header = Header::new(chunks, pipeline, components, metadata)?;
        // Header indexes are positional. Rebind by name after the final order is known.
        for entry in grouped.iter().flatten() {
            if entry.group_id.is_some() {
                header.set_tensor_group_id(&entry.component, &entry.key, entry.group_id)?;
            }
        }
        self.finalize_header(header)
    }

    /// Seal a `cozytensors/2` checkpoint with mandatory `arch`, explicit `group_id` + `GroupMeta`,
    /// 256B intra-slab alignment, 4 KiB group/chunk boundaries, and pre-zeroed 512-element GGML
    /// row tails baked into the chunk slabs.
    fn commit_v2_with(&mut self, progress: &dyn Fn(u64, u64)) -> Result<ObjectRef> {
        let base = self.base.take();
        let built = self.assemble(base.as_ref());
        self.base = base;
        let (mut specs, mut grouped, assets) = built?;
        self.present()?;

        for (spec, entries) in specs.iter_mut().zip(grouped.iter_mut()) {
            match spec.arch.as_deref() {
                Some(arch) if format::is_valid_arch(arch) => {}
                Some(arch) => {
                    return Err(bad(format!(
                        "component {:?}: invalid cozytensors/2 arch {arch:?}",
                        spec.name
                    )));
                }
                None => {
                    return Err(bad(format!(
                        "component {:?}: cozytensors/2 requires an explicit open namespaced arch",
                        spec.name
                    )));
                }
            }
            for entry in entries.iter_mut() {
                let (gid, kind) = match entry.group_id {
                    Some(gid) => {
                        let kind = spec
                            .group_kinds
                            .get(&gid)
                            .copied()
                            .unwrap_or_else(|| layout::group_kind_for_id(gid));
                        (gid, kind)
                    }
                    None => layout::default_group_for_key(&entry.key),
                };
                entry.group_id = Some(gid);
                spec.group_kinds.entry(gid).or_insert(kind);
            }
        }

        let list: Vec<(&Entry, &str, &Stored)> = grouped
            .iter()
            .flatten()
            .flat_map(|e| e.parts.iter().map(move |(role, s)| (e, role.as_str(), s)))
            .collect();
        for (entry, _, stored) in &list {
            if matches!(stored.at, At::Grid(_) | At::Reused(_)) {
                return Err(bad(format!(
                    "{}/{}: cozytensors/2 requires contiguous 256B group slab packing; Source::Reuse is not supported",
                    entry.component, entry.key
                )));
            }
        }

        let items: Vec<layout::ItemV2> = list
            .iter()
            .map(|(e, role, s)| layout::ItemV2 {
                component: &e.component,
                group_id: e.group_id.expect("every v2 entry has a group_id"),
                length: s.length,
                zeroed_tail_bytes: ggml_part_zeroed_tail(e, role),
            })
            .collect();
        let plan = layout::plan_v2(&items);

        struct ChunkSlice {
            dst_offset: u64,
            spool_offset: u64,
            length: u64,
            item: usize,
        }

        let mut packs: BTreeMap<usize, Vec<ChunkSlice>> = BTreeMap::new();
        for (i, (_, _, s)) in list.iter().enumerate() {
            if let At::Spool(spool_base) = &s.at {
                if s.length > 0 {
                    let place = plan.places[i];
                    let mut chunk_idx = place.chunk as usize;
                    let mut dst_offset = place.offset;
                    let mut spool_offset = *spool_base;
                    let mut left = place.length;
                    while left > 0 {
                        let room = plan.chunks[chunk_idx] - dst_offset;
                        let take = left.min(room);
                        packs.entry(chunk_idx).or_default().push(ChunkSlice {
                            dst_offset,
                            spool_offset,
                            length: take,
                            item: i,
                        });
                        left -= take;
                        spool_offset += take;
                        chunk_idx += 1;
                        dst_offset = 0;
                    }
                }
            }
        }

        let total: u64 = packs.values().flatten().map(|slice| slice.length).sum();
        let mut packed = 0u64;
        progress(packed, total);
        if self.key.is_none() {
            // Drop any speculative EOF preallocation (e.g. XFS delayed allocation) before packing.
            let _ = self.spool.set_len(self.spool_len);
        }

        let mut chunks: Vec<ObjectRef> = Vec::with_capacity(plan.chunks.len());
        for (chunk, &chunk_len) in plan.chunks.iter().enumerate() {
            let mut slices = packs.remove(&chunk).unwrap_or_default();
            slices.sort_by_key(|s| s.dst_offset);
            let mut admit = self.dest.admit(self.hold.as_ref())?;
            let mut end = 0u64;
            for slice in &slices {
                write_zeros(&mut admit, slice.dst_offset - end, &self.dir)?;
                let mut spool = &self.spool;
                spool
                    .seek(SeekFrom::Start(slice.spool_offset))
                    .map_err(fail("seek", self.dir.join(SPOOL)))?;
                let what = format!("{}/{}", list[slice.item].0.component, list[slice.item].0.key);
                pour(&mut spool, &mut admit, slice.length, &mut self.buffer, &what)?;
                end = slice.dst_offset + slice.length;
                packed += slice.length;
            }
            if end < chunk_len {
                write_zeros(&mut admit, chunk_len - end, &self.dir)?;
            }
            let object = admit.finish()?;
            debug_assert_eq!(object.length, chunk_len);
            chunks.push(object);
            if self.key.is_none() {
                for slice in &slices {
                    self.spool_reclaimed = true;
                    punch_consumed_spool_range(&self.spool, slice.spool_offset, slice.length);
                }
            }
            progress(packed, total);
        }

        let mut places = plan.places.iter();
        let mut components_plain: Vec<Component> = Vec::with_capacity(specs.len());
        let mut component_meta: Vec<(String, BTreeMap<u32, format::GroupMeta>, Vec<u32>)> =
            Vec::with_capacity(specs.len());

        for ((spec, entries), comp_assets) in specs.into_iter().zip(&grouped).zip(assets) {
            let Spec {
                name,
                class,
                config,
                config_file,
                arch,
                group_kinds,
            } = spec;
            let arch = arch.expect("validated above");
            let mut groups: BTreeMap<u32, format::GroupMeta> = BTreeMap::new();
            let mut tensor_groups: Vec<u32> = Vec::with_capacity(entries.len());
            let tensors: Vec<Tensor> = entries
                .iter()
                .map(|e| {
                    let gid = e.group_id.expect("every v2 entry has group_id");
                    tensor_groups.push(gid);
                    if !groups.contains_key(&gid) {
                        let kind = group_kinds
                            .get(&gid)
                            .copied()
                            .unwrap_or_else(|| layout::group_kind_for_id(gid));
                        let aligned_bytes = plan
                            .group_aligned_bytes
                            .get(&(name.clone(), gid))
                            .copied()
                            .unwrap_or(0);
                        groups.insert(gid, format::GroupMeta { kind, aligned_bytes });
                    }
                    tensor(e, &mut places)
                })
                .collect();
            components_plain.push(Component {
                name,
                class,
                config,
                tensors,
                assets: comp_assets,
                config_file,
            });
            component_meta.push((arch, groups, tensor_groups));
        }

        let mut metadata = (self.base.as_ref())
            .map_or_else(Metadata::new, |b| b.header().metadata.clone());
        // Retire legacy metadata["native_quantization"] and base provenance.
        metadata.remove("native_quantization");
        metadata.remove(crate::format::Provenance::KEY);
        metadata.extend(self.metadata.clone());
        if let Some(hook) = &self.before_commit {
            hook(&mut metadata, &components_plain);
        }
        let v2_components: Vec<format::ComponentV2> = components_plain
            .into_iter()
            .zip(component_meta)
            .map(|(component, (arch, groups, tensor_groups))| format::ComponentV2 {
                component,
                arch,
                groups,
                tensor_groups,
            })
            .collect();
        let pipeline = self
            .pipeline
            .clone()
            .or_else(|| self.base.as_ref()?.pipeline().cloned());
        let header = Header::new_v2(chunks, pipeline, v2_components, metadata)?;
        self.finalize_header(header)
    }

    fn finalize_header(&mut self, mut header: Header) -> Result<ObjectRef> {
        // The chunks were named by what the spool gave back. What the disk refused of it was read as it was before, once it had
        // left memory, and only this says so. One that was punched as it was read has next to nothing left to flush.
        if self.key.is_none() || self.dest.flushes() {
            self.sync_spool()?;
        }
        header.forget_paths();
        if let Dest::Upload { store, upload } = &self.dest {
            for object in header.objects() {
                if store.reuse(object)? {
                    upload.sealed(store, object).map_err(sent)?;
                }
            }
        }
        let objects: Vec<ObjectRef> = header.objects().cloned().collect();
        let header = header.to_cbor()?;
        let id = match &self.dest {
            Dest::Store(store) => {
                let id = self.admit_header(store, &header)?;
                store.used(
                    &id.sha256,
                    std::iter::once(&id).chain(&objects).chain(self.repo.values()),
                )?;
                id
            }
            Dest::Upload { store, upload } => {
                let id = self.admit_header(store, &header)?;
                store.used(
                    &id.sha256,
                    std::iter::once(&id).chain(&objects).chain(self.repo.values()),
                )?;
                self.committed = Some(id.clone());
                let tree = upload.commit(header, &self.repo).map_err(sent)?;
                // The commit's tree is held here too: the checkpoint names it.
                self.published = Some(store.put_tree(&tree)?);
                id
            }
        };
        self.close();
        self.committed = Some(id.clone());
        Ok(id)
    }

    // The local header must join the same native hold before publication can fail. Use the
    // retained local admission path; an Upload's header goes to it later, at its commit.
    fn admit_header(&self, store: &Store, header: &[u8]) -> Result<ObjectRef> {
        let mut admit = Admit::Store(store.admit(None)?, self.hold.clone());
        admit.write_all(header).map_err(fail("write", &self.dir))?;
        admit.finish()
    }

    /// Ends the writer without a header: its journal and spool go.
    pub fn abandon(mut self) {
        self.close();
    }

    /// The components in header order, each with its tensors in order and its assets.
    #[allow(clippy::type_complexity)]
    fn assemble(
        &mut self,
        base: Option<&Checkpoint>,
    ) -> Result<(Vec<Spec>, Vec<Vec<Entry>>, Vec<BTreeMap<String, ObjectRef>>)> {
        let mut specs: Vec<Spec> = Vec::new();
        let mut grouped: Vec<Vec<Entry>> = Vec::new();
        let mut assets: Vec<BTreeMap<String, ObjectRef>> = Vec::new();
        if let Some(base) = base {
            for c in base.components() {
                let mut entries = Vec::new();
                for t in &c.tensors {
                    match self.tensors.get(&(c.name.clone(), t.key.clone())) {
                        Some(e) => entries.push(e.clone()),
                        None => entries.push(self.adopt(&c.name, &t.key, base)?),
                    }
                }
                for object in c.assets.values() {
                    self.dest.copy_in(&self.dir, base, object, self.hold.as_ref())?;
                }
                specs.push(Spec {
                    name: c.name.clone(),
                    class: c.class.clone(),
                    config: c.config.clone(),
                    config_file: c.config_file.clone(),
                    arch: base.header().component_arch(&c.name).map(str::to_owned),
                    group_kinds: base
                        .header()
                        .component_groups(&c.name)
                        .map(|g| g.iter().map(|(&id, m)| (id, m.kind)).collect())
                        .unwrap_or_default(),
                });
                grouped.push(entries);
                assets.push(c.assets.clone());
            }
        }
        let named = |specs: &[Spec], name: &str| specs.iter().position(|s| s.name == name);
        for spec in &self.specs {
            match named(&specs, &spec.name) {
                Some(i) => {
                    let prev_arch = specs[i].arch.clone();
                    let mut merged_kinds = specs[i].group_kinds.clone();
                    merged_kinds.extend(spec.group_kinds.iter().map(|(&k, &v)| (k, v)));
                    specs[i] = Spec {
                        arch: spec.arch.clone().or(prev_arch),
                        group_kinds: merged_kinds,
                        ..spec.clone()
                    };
                }
                None => {
                    specs.push(spec.clone());
                    grouped.push(Vec::new());
                    assets.push(BTreeMap::new());
                }
            }
        }
        let recorded = (self.tensors.list.iter().map(|e| &e.component))
            .chain(self.assets.keys().map(|(c, _)| c));
        for component in recorded {
            if named(&specs, component).is_none() {
                specs.push(Spec {
                    name: component.clone(),
                    ..Spec::default()
                });
                grouped.push(Vec::new());
                assets.push(BTreeMap::new());
            }
        }
        for e in &self.tensors.list {
            let i = named(&specs, &e.component).expect("every component is listed");
            if !grouped[i].iter().any(|g| g.key == e.key) {
                grouped[i].push(e.clone());
            }
        }
        for ((component, name), (object, _)) in &self.assets {
            let i = named(&specs, component).expect("every component is listed");
            assets[i].insert(name.clone(), object.clone());
        }
        if !self.order.is_empty() {
            let rank = |e: &Entry| self.order.get(&e.name()).copied().unwrap_or(usize::MAX);
            for entries in &mut grouped {
                entries.sort_by_key(rank);
            }
            if self.components_ranked {
                let first = |entries: &Vec<Entry>| entries.iter().map(rank).min().unwrap_or(usize::MAX);
                let mut all: Vec<_> = (specs.into_iter().zip(grouped).zip(assets)).collect();
                all.sort_by_key(|((_, entries), _)| first(entries));
                let ((s, g), a) = all.into_iter().unzip();
                (specs, grouped, assets) = (s, g, a);
            }
        }
        Ok((specs, grouped, assets))
    }

    fn live(&mut self) -> Result<()> {
        if self.fence.is_none() {
            return Err(bad("the writer has ended"));
        }
        if self.spool_reclaimed {
            return Err(bad(
                "ephemeral writer spool was reclaimed during an interrupted commit",
            ));
        }
        Ok(())
    }

    fn ready(&mut self, component: &str, key: &str) -> Result<()> {
        if !segment(component) || key.is_empty() {
            return Err(bad(format!("{component:?}/{key:?} cannot name a tensor")));
        }
        self.live()
    }

    fn retain_referenced(&self) -> Result<()> {
        if let Some(hold) = &self.hold { hold.extend(self.referenced().into_iter().map(|o| o.sha256))?; }
        Ok(())
    }

    fn referenced(&self) -> Vec<ObjectRef> {
        let mut out: Vec<ObjectRef> = self.assets.values().map(|(o, _)| o.clone()).collect();
        out.extend(self.repo.values().cloned());
        for e in &self.tensors.list {
            out.extend(e.stored().flat_map(|p| p.at.objects()));
        }
        if let Some(base) = &self.base {
            out.push(base.id().clone());
            out.extend(base.header().objects().cloned());
        }
        out
    }

    /// Every object this writer's own tensors and assets use is here; a tensor or asset whose
    /// objects are gone is forgotten, to be put again.
    fn present(&mut self) -> Result<()> {
        let mut gone = None;
        'find: for e in &self.tensors.list {
            let here = e.stored().filter(|p| !matches!(p.at, At::Reused(_)));
            for object in here.flat_map(|p| p.at.objects()) {
                if !self.dest.has(&object)? {
                    gone = Some((e.name(), object));
                    break 'find;
                }
            }
        }
        if let Some((name, object)) = gone {
            self.tensors.retain(|e| e.name() != name);
            return Err(Error::Absent(object.sha256));
        }
        for (name, (object, reused)) in self.assets.clone() {
            if !reused && !self.dest.has(&object)? {
                self.assets.remove(&name);
                return Err(Error::Absent(object.sha256));
            }
        }
        Ok(())
    }

    /// The base objects `commit` carries over: the chunks of every base tensor not written
    /// again, and the base's assets. A lazily opened base holds only what was read, so the
    /// session fetches the absent ones before it commits.
    pub fn carried(&self) -> Result<Vec<ObjectRef>> {
        let Some(base) = &self.base else { return Ok(Vec::new()) };
        let header = base.header();
        let mut out = Vec::new();
        for c in base.components() {
            for t in &c.tensors {
                if self.tensors.get(&(c.name.clone(), t.key.clone())).is_none() {
                    for (_, at) in base.tensor(&c.name, &t.key)?.locations() {
                        out.extend(header.spans(&at).iter().map(|s| header.chunks[s.chunk].clone()));
                    }
                }
            }
            out.extend(c.assets.values().cloned());
        }
        Ok(out)
    }

    /// `from`'s tensor as an entry of this writer: streams each part into the spool so `commit`
    /// packs every block into contiguous block-scoped `<= 64 MiB` aligned slabs.
    fn adopt(&mut self, component: &str, key: &str, from: &Checkpoint) -> Result<Entry> {
        let tensor = from.tensor(component, key)?;
        let (header, what) = (from.header(), format!("{component}/{key}"));
        let parts: Vec<(&str, &Dtype, &[u64], format::Location)> = match &tensor.body {
            Body::Data(at) => vec![("", &tensor.dtype, &tensor.shape, *at)],
            Body::Encoded { parts, .. } => (parts.iter())
                .map(|p| (p.role.as_str(), &p.dtype, p.shape.as_slice(), p.at()))
                .collect(),
        };
        let mut stored = Vec::new();
        for (role, dtype, shape, at) in parts {
            let ranges: Vec<(ObjectRef, u64, u64)> = (header.spans(&at).iter())
                .map(|s| (header.chunks[s.chunk].clone(), s.start, s.length))
                .collect();
            let mut src = Ranges::new(from, &ranges);
            let place = At::Spool(self.spool_in(&mut src, at.length, &what)?);
            let part = Stored {
                dtype: dtype.clone(),
                shape: shape.to_vec(),
                length: at.length,
                at: place,
            };
            stored.push((role.to_owned(), part));
        }
        Ok(Entry {
            component: component.to_owned(),
            group_id: header.tensor_group_id(component, key),
            key: key.to_owned(),
            dtype: tensor.dtype.clone(),
            shape: tensor.shape.clone(),
            encoding: match &tensor.body {
                Body::Encoded { encoding, .. } => Some(encoding.clone()),
                Body::Data(_) => None,
            },
            parts: stored,
        })
    }

    /// `length` bytes of `data` at the spool's end: their offset.
    fn spool_in(&mut self, data: &mut dyn Read, length: u64, what: &str) -> Result<u64> {
        let offset = self.spool_len;
        let path = self.dir.join(SPOOL);
        self.spool
            .seek(SeekFrom::Start(offset))
            .map_err(fail("seek", &path))?;
        pour(data, &mut self.spool, length, &mut self.buffer, what)?;
        self.spool_len += length;
        Ok(offset)
    }

    fn write_part(&mut self, what: &str, dtype: Dtype, shape: Vec<u64>, data: Source) -> Result<Stored> {
        let data = match data {
            Source::Read(data) => data,
            Source::Reuse(objects) => return reused(what, dtype, shape, objects),
        };
        // A dtype this build does not know is sized by its bytes.
        let owned: Vec<u8>;
        let mut slice: &[u8];
        let (length, data): (u64, &mut dyn Read) = match dtype.byte_len(&shape) {
            Some(length) => (length, data),
            None if dtype.bits().is_none() => {
                let mut all = Vec::new();
                data.read_to_end(&mut all).map_err(fail("read", &self.dir))?;
                owned = all;
                slice = &owned;
                (owned.len() as u64, &mut slice)
            }
            None => {
                return Err(bad(format!(
                    "{what}: {dtype} {shape:?} overflows or is not whole bytes"
                )))
            }
        };
        let at = At::Spool(self.spool_in(data, length, what)?);
        let more = loop {
            match data.read(&mut [0]) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                read => break read.map_err(fail("read", &self.dir))?,
            }
        };
        if more > 0 {
            return Err(bad(format!("{what}: more than its {length} bytes")));
        }
        Ok(Stored {
            dtype,
            shape,
            length,
            at,
        })
    }

    fn record(&mut self, line: Line, bytes: u64) -> Result<()> {
        let guard_store = self.dest.store().cloned();
        let _acquisition = guard_store.as_ref().map(Store::gc_read);
        if self.journal.is_some() {
            serde_json::to_writer(&mut self.pending, &line).expect("a journal line serializes");
            self.pending.push(b'\n');
            self.unflushed += bytes;
        }
        self.apply(line);
        self.retain_referenced()?;
        if self.unflushed >= JOURNAL_FLUSH_BYTES {
            self.flush()?;
        }
        Ok(())
    }

    fn apply(&mut self, line: Line) {
        match line {
            Line::Quantization { identity, normalization, selected } => {
                let keys = selected.unwrap_or_default().into_iter().collect();
                self.conversions.push(Conversion { identity, normalization, keys });
            },
            Line::Tensor(e) => self.tensors.insert(e),
            Line::Asset {
                component,
                name,
                object,
                reused,
            } => drop(self.assets.insert((component, name), (object, reused))),
        }
    }

    /// Appends the pending journal lines once the bytes they name are durable: the journal
    /// never names a part a crash could lose.
    fn flush(&mut self) -> Result<()> {
        if self.journal.is_none() || self.pending.is_empty() {
            return Ok(());
        }
        let durable = self.dest.flushes();
        if durable {
            self.sync_spool()?;
        }
        let path = self.dir.join(JOURNAL);
        let journal = self.journal.as_mut().expect("a keyed writer journals");
        journal
            .write_all(&self.pending)
            .and_then(|()| if durable { journal.sync_data() } else { Ok(()) })
            .map_err(fail("write", path))?;
        self.pending.clear();
        self.unflushed = 0;
        Ok(())
    }

    /// After a failure nothing of the spool is used or resumed: the next flush would succeed and vouch for these bytes too.
    fn sync_spool(&mut self) -> Result<()> {
        if let Err(error) = self.spool.sync_data() {
            self.close();
            return Err(fail("sync", self.dir.join(SPOOL))(error));
        }
        Ok(())
    }

    /// Takes back what the journal holds: complete lines whose bytes are still here.
    fn resume(&mut self) -> Result<()> {
        let path = self.dir.join(JOURNAL);
        let journal = self.journal.as_mut().expect("a keyed writer journals");
        let mut bytes = Vec::new();
        journal
            .seek(SeekFrom::Start(0))
            .and_then(|_| journal.read_to_end(&mut bytes))
            .map_err(fail("read", &path))?;
        let mut good = 0;
        let mut lines = Vec::new();
        for line in bytes.split_inclusive(|b| *b == b'\n') {
            match serde_json::from_slice::<Line>(line) {
                Ok(parsed) if line.ends_with(b"\n") => lines.push(parsed),
                _ => break,
            }
            good += line.len();
        }
        if good < bytes.len() {
            journal
                .set_len(good as u64)
                .map_err(fail("truncate", &path))?;
        }
        for line in lines {
            self.apply(line);
        }
        let spooled = (self.spool.metadata())
            .map_err(fail("stat", self.dir.join(SPOOL)))?
            .len();
        let mut end = 0;
        let mut lost = Vec::new();
        for e in &self.tensors.list {
            let mut ok = true;
            for p in e.stored() {
                match &p.at {
                    At::Spool(offset) => ok &= offset + p.length <= spooled,
                    At::Reused(_) => {}
                    At::Grid(objects) => {
                        for object in objects {
                            ok &= self.dest.has(object)?;
                        }
                    }
                }
            }
            match ok {
                true => end = e.stored().fold(end, |end, p| end.max(p.spool_end())),
                false => lost.push(e.name()),
            }
        }
        self.tensors.retain(|e| !lost.contains(&e.name()));
        for (name, (object, reused)) in self.assets.clone() {
            if !reused && !self.dest.has(&object)? {
                self.assets.remove(&name);
            }
        }
        self.spool
            .set_len(end)
            .map_err(fail("truncate", self.dir.join(SPOOL)))?;
        self.spool_len = end;
        Ok(())
    }

    /// Removes the journal and spool and lets the fence go.
    fn close(&mut self) {
        for name in [SPOOL, JOURNAL, LOCK] {
            let _ = fs::remove_file(self.dir.join(name));
        }
        let _ = fs::remove_dir(&self.dir);
        self.fence = None;
        self.hold = None;
        self.base = None;
    }
}

impl Drop for Writer {
    /// A keyed writer flushes its resume state; an anonymous workdir is reaped by maintenance.
    fn drop(&mut self) {
        if self.fence.is_none() {
            return;
        }
        match self.key {
            Some(_) => drop(self.flush()),
            None => {
                // Do not perform filesystem cleanup from a final owner (possibly under a GIL).
                // sweep_anonymous/sweep_writers already reclaim unlocked workdirs.
                self.fence = None;
                self.hold = None;
                self.base = None;
            },
        }
    }
}

impl ComponentWriter<'_> {
    /// Set the open, namespaced `cozytensors/2` architecture tag on this component.
    pub fn set_arch(&mut self, arch: impl Into<String>) -> Result<()> {
        self.w.set_component_arch(&self.name, arch)
    }

    /// Assign a component-local packing group AND its `cozytensors/2` [`format::GroupKind`] to
    /// all tensors written through this handle.
    pub fn with_group(mut self, id: u32, kind: format::GroupKind) -> Result<Self> {
        self.w.set_group_kind(&self.name, id, kind)?;
        self.group_id = Some(id);
        Ok(self)
    }

    /// Assign a component-local packing group to all tensors written through this
    /// handle. Reopening the component starts a fresh handle. None preserves the
    /// destination's existing group or, for a new copy, the source group.
    pub fn with_group_id(mut self, id: impl Into<Option<u32>>) -> Self {
        self.group_id = id.into();
        self
    }

    fn destination_group(&self, key: &str) -> Option<u32> {
        self.group_id
            .or_else(|| self.w.tensors.get(&(self.name.clone(), key.to_owned()))?.group_id)
            .or_else(|| self.w.base.as_ref()?.header().tensor_group_id(&self.name, key))
    }

    /// Writes a tensor, replacing one written before under the same key.
    pub fn put(&mut self, key: &str, dtype: &Dtype, shape: &[u64], data: Data) -> Result<()> {
        let group_id = self.destination_group(key);
        let (w, component) = (&mut *self.w, self.name.as_str());
        w.ready(component, key)?;
        let (encoding, inputs) = match data {
            Data::Plain(data) => {
                let part = PartData {
                    role: String::new(),
                    dtype: dtype.clone(),
                    shape: shape.to_vec(),
                    data,
                };
                (None, vec![part])
            }
            Data::Encoded { encoding, parts } => {
                let mut roles: Vec<&str> = parts.iter().map(|p| p.role.as_str()).collect();
                roles.sort_unstable();
                roles.dedup();
                if encoding.scheme.is_empty()
                    || parts.is_empty()
                    || roles.len() != parts.len()
                    || roles.contains(&"")
                {
                    return Err(bad(format!(
                        "{component}/{key}: an encoding needs a scheme and distinct, named parts"
                    )));
                }
                (Some(encoding), parts)
            }
        };
        let mut parts = Vec::new();
        let mut written = 0;
        for p in inputs {
            let what = match p.role.as_str() {
                "" => format!("{component}/{key}"),
                role => format!("{component}/{key} part {role}"),
            };
            let stored = w.write_part(&what, p.dtype, p.shape, p.data)?;
            written += stored.length;
            parts.push((p.role, stored));
        }
        let entry = Entry {
            group_id,
            component: component.to_owned(),
            key: key.to_owned(),
            dtype: dtype.clone(),
            shape: shape.to_vec(),
            encoding,
            parts,
        };
        w.record(Line::Tensor(entry), written)
    }

    /// Takes `from_component/from_key` from `from` as `key`.
    pub fn copy_as(&mut self, key: &str, from: &Checkpoint, from_component: &str, from_key: &str) -> Result<()> {
        self.w.ready(&self.name, key)?;
        let mut entry = self.w.adopt(from_component, from_key, from)?;
        entry.group_id = self.destination_group(key).or(entry.group_id);
        (entry.component, entry.key) = (self.name.clone(), key.to_owned());
        let length = entry.stored().map(|p| p.length).sum();
        self.w.record(Line::Tensor(entry), length)
    }

    /// Run data in the component's folder (`tokenizer.json`, `vocab.json`), by its path there.
    pub fn asset(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        self.w.live()?;
        asset_name(&self.name, name)?;
        let object = self.w.dest.put_bytes(&self.w.dir, bytes, self.w.hold.as_ref())?;
        self.add_asset(name, object, false, bytes.len() as u64)
    }

    fn add_asset(&mut self, name: &str, object: ObjectRef, reused: bool, bytes: u64) -> Result<()> {
        let line = Line::Asset {
            component: self.name.clone(),
            name: name.to_owned(),
            object,
            reused,
        };
        self.w.record(line, bytes)
    }

    /// The component's tensor order when the producer's calls are not it: these keys first, in
    /// this order, then the rest in recorded order.
    pub fn set_order(&mut self, keys: &[&str]) {
        let order = &mut self.w.order;
        order.retain(|(c, _), _| *c != self.name);
        for (i, k) in keys.iter().enumerate() {
            order.insert((self.name.clone(), (*k).to_owned()), i);
        }
    }
}

fn tensor<'a>(e: &Entry, places: &mut impl Iterator<Item = &'a format::Location>) -> Tensor {
    let mut at = (e.parts.iter()).map(|(role, s)| (role, s, *places.next().expect("a place per part")));
    let body = match &e.encoding {
        None => Body::Data(at.next().expect("a plain tensor has its data").2),
        Some(encoding) => Body::Encoded {
            encoding: encoding.clone(),
            parts: at
                .map(|(role, s, at)| Part {
                    role: role.clone(),
                    dtype: s.dtype.clone(),
                    shape: s.shape.clone(),
                    chunk: at.chunk,
                    offset: at.offset,
                    length: at.length,
                })
                .collect(),
        },
    };
    Tensor {
        key: e.key.clone(),
        dtype: e.dtype.clone(),
        shape: e.shape.clone(),
        body,
    }
}

impl Stored {
    fn spool_end(&self) -> u64 {
        match self.at {
            At::Spool(offset) => offset + self.length,
            _ => 0,
        }
    }
}

impl At {
    fn objects(&self) -> Vec<ObjectRef> {
        match self {
            At::Grid(objects) | At::Reused(objects) => objects.clone(),
            At::Spool(_) => vec![],
        }
    }
}

impl Dest {
    fn store(&self) -> Option<&Store> {
        match self {
            Dest::Store(store) => Some(store),
            Dest::Upload { store, .. } => Some(store),
        }
    }

    fn flushes(&self) -> bool {
        match self {
            Dest::Store(store) => store.flushes(),
            Dest::Upload { store, .. } => store.flushes(),
        }
    }

    /// True when `object` is here, then young for GC.
    fn has(&self, object: &ObjectRef) -> Result<bool> {
        match self {
            Dest::Store(store) => store.reuse(object),
            Dest::Upload { store, upload } => {
                let held = store.reuse(object)?;
                if held {
                    upload.sealed(store, object).map_err(sent)?;
                }
                Ok(held)
            }
        }
    }

    fn admit(&self, hold: Option<&Arc<Hold>>) -> Result<Admit> {
        match self {
            Dest::Store(store) => Ok(Admit::Store(store.admit(None)?, hold.cloned())),
            Dest::Upload { store, upload } => Ok(Admit::Upload(store.clone(), Arc::clone(upload), store.admit(None)?, hold.cloned())),
        }
    }

    fn put_bytes(&self, work: &Path, bytes: &[u8], hold: Option<&Arc<Hold>>) -> Result<ObjectRef> {
        let mut admit = self.admit(hold)?;
        admit.write_all(bytes).map_err(fail("write", work))?;
        admit.finish()
    }

    /// Copies `object` from `from` unless it is here already.
    fn copy_in(&self, work: &Path, from: &Checkpoint, object: &ObjectRef, hold: Option<&Arc<Hold>>) -> Result<()> {
        let acquisition = self.store().map(Store::gc_read);
        if self.has(object)? {
            if let Some(hold) = hold { hold.extend([object.sha256.clone()])?; }
            return Ok(());
        }
        drop(acquisition);
        let mut src = from.object(object)?;
        let mut admit = self.admit(hold)?;
        io::copy(&mut src, &mut admit).map_err(fail("copy", work))?;
        let got = admit.finish()?;
        if got != *object {
            return Err(Error::Mismatch {
                expected: object.clone(),
                got: format!("{} ({} bytes)", got.sha256, got.length),
            });
        }
        Ok(())
    }
}

/// Bytes on their way to becoming an object of the destination.
enum Admit {
    Store(Admission, Option<Arc<Hold>>),
    Upload(Store, Arc<dyn Upload>, Admission, Option<Arc<Hold>>),
}

/// A send that failed, as the writer's error.
fn sent(refusal: err::Refusal) -> Error {
    Error::Io { op: "send", path: PathBuf::from("the endpoint"), source: io::Error::other(refusal) }
}

impl Admit {
    fn finish(self) -> Result<ObjectRef> {
        match self {
            Admit::Store(admission, hold) => {
                let _acquisition = hold.as_ref().map(|hold| hold.gc_read());
                let object = admission.finish()?;
                if let Some(hold) = &hold { hold.extend([object.sha256.clone()])?; }
                Ok(object)
            },
            Admit::Upload(store, upload, admission, hold) => {
                let acquisition = hold.as_ref().map(|hold| hold.gc_read());
                let object = admission.finish()?;
                if let Some(hold) = &hold { hold.extend([object.sha256.clone()])?; }
                drop(acquisition);
                upload.sealed(&store, &object).map_err(sent)?;
                Ok(object)
            }
        }
    }
}

impl Write for Admit {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        match self {
            Admit::Store(admission, _) => admission.write(bytes),
            Admit::Upload(_, _, admission, _) => admission.write(bytes),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Reads ranges of a checkpoint's objects, in order.
struct Ranges<'a> {
    from: &'a Checkpoint,
    ranges: &'a [(ObjectRef, u64, u64)],
    next: usize,
    current: Option<io::Take<File>>,
}

impl<'a> Ranges<'a> {
    fn new(from: &'a Checkpoint, ranges: &'a [(ObjectRef, u64, u64)]) -> Ranges<'a> {
        Ranges {
            from,
            ranges,
            next: 0,
            current: None,
        }
    }
}

impl Read for Ranges<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            if let Some(current) = &mut self.current {
                match current.read(buf)? {
                    0 => self.current = None,
                    n => return Ok(n),
                }
            }
            let Some((object, offset, length)) = self.ranges.get(self.next) else {
                return Ok(0);
            };
            self.next += 1;
            let mut file = self.from.object(object).map_err(io::Error::other)?;
            file.seek(SeekFrom::Start(*offset))?;
            self.current = Some(file.take(*length));
        }
    }
}

/// A [`Source::Reuse`] part: whole objects on the grid that add up to its bytes.
fn reused(what: &str, dtype: Dtype, shape: Vec<u64>, objects: Vec<ObjectRef>) -> Result<Stored> {
    let length: u64 = objects.iter().map(|o| o.length).sum();
    let last = objects.len().saturating_sub(1);
    let on_grid = !objects.is_empty()
        && (objects.iter().enumerate())
            .all(|(i, o)| o.length > 0 && o.length <= GRID && (i == last || o.length == GRID));
    let sized = match dtype.byte_len(&shape) {
        Some(n) => n == length,
        None => dtype.bits().is_none(),
    };
    if !on_grid || !sized {
        return Err(bad(format!(
            "{what}: {} objects of {length} bytes are not a {dtype} {shape:?} part on the grid",
            objects.len()
        )));
    }
    Ok(Stored {
        dtype,
        shape,
        length,
        at: At::Reused(objects),
    })
}

/// Write `count` zero bytes to `dst` in bounded slices without allocating.
fn write_zeros(dst: &mut dyn Write, mut count: u64, dir: &Path) -> Result<()> {
    while count > 0 {
        let take = count.min(ZEROS.len() as u64) as usize;
        dst.write_all(&ZEROS[..take]).map_err(fail("write", dir))?;
        count -= take as u64;
    }
    Ok(())
}

/// Required pre-zeroed 512-element row tail bytes for a GGML `blocks` part (0 for all other parts).
fn ggml_part_zeroed_tail(entry: &Entry, role: &str) -> u64 {
    if role != "blocks" {
        return 0;
    }
    let Some(enc) = entry.encoding.as_ref() else {
        return 0;
    };
    let Some(quant) = crate::GgmlQuant::from_scheme(&enc.scheme) else {
        return 0;
    };
    let Some(&row_elements) = entry.shape.last() else {
        return 0;
    };
    quant.row_tail_bytes(row_elements).unwrap_or(0)
}

/// Moves exactly `n` bytes.
fn pour(src: &mut dyn Read, dst: &mut dyn Write, mut n: u64, buf: &mut [u8], what: &str) -> Result<()> {
    let total = n;
    while n > 0 {
        let want = n.min(buf.len() as u64) as usize;
        let got = match src.read(&mut buf[..want]) {
            Ok(0) => {
                let got = total - n;
                return Err(bad(format!("{what}: {got} of its {total} bytes")));
            }
            Ok(got) => got,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(bad(format!("{what}: reading: {e}"))),
        };
        dst.write_all(&buf[..got]).map_err(fail("write", what))?;
        n -= got as u64;
    }
    Ok(())
}

fn asset_name(component: &str, name: &str) -> Result<()> {
    if !segment(component) || !name.split('/').all(segment) {
        return Err(bad(format!("{component:?}/{name:?} cannot name an asset")));
    }
    Ok(())
}

/// A known library without a version leaves the class's state_dict contract open: warned, kept.
fn unversioned(what: &str, class: &ClassRef) {
    if !class.is_unknown() && class.version.is_empty() {
        let (library, name) = (&class.library, &class.name);
        tracing::warn!("{what}: class {library} {name} records no {library} version");
    }
}

fn bad(detail: impl Into<String>) -> Error {
    format::Error::Invalid(detail.into()).into()
}

fn open(path: &Path, truncate: bool, append: bool) -> Result<File> {
    OpenOptions::new()
        .read(true)
        .write(!append)
        .append(append)
        .create(true)
        .truncate(truncate)
        .open(path)
        .map_err(fail("open", path))
}

/// The writer's fence: `flock` on `<dir>/lock`, waiting while another holds it. A finished
/// writer removes its directory, so the fence counts only while its path still names the file.
fn fence(dir: &Path) -> Result<File> {
    let path = dir.join(LOCK);
    loop {
        fs::create_dir_all(dir).map_err(fail("create", dir))?;
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(fail("open", &path)(e)),
        };
        file.lock().map_err(fail("lock", &path))?;
        let held = FileId::of(&file).map_err(|e| fail("stat", &path)(e.into()))?;
        match FileId::at(&path).map_err(io::Error::from) {
            Ok(named) if named == held => return Ok(file),
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(fail("stat", &path)(e)),
        }
    }
}

/// Removes keyless writers' directories whose writer is gone (its fence is free).
fn sweep_anonymous(writers: &Path) -> Result<()> {
    let entries = match fs::read_dir(writers) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(fail("list", writers)(e)),
    };
    for entry in entries.flatten() {
        if !entry.file_name().to_string_lossy().starts_with(ANONYMOUS) {
            continue;
        }
        let dir = entry.path();
        let gone = match File::open(dir.join(LOCK)) {
            Ok(lock) => lock.try_lock().is_ok(),
            Err(e) => e.kind() == io::ErrorKind::NotFound,
        };
        if gone {
            let _ = fs::remove_dir_all(&dir);
        }
    }
    Ok(())
}

/// Best-effort reclamation of consumed spool blocks during a non-resumable commit.
///
/// Only strictly interior 4 KiB-aligned blocks (`[ceil_4k(offset) .. floor_4k(offset + length))`)
/// are punched so adjacent unconsumed slices sharing a boundary block are never touched. Drops peak
/// disk usage during `Writer::commit` / `commit_v2` on large checkpoints (e.g. 190 GB models) from
/// `2x` (`spool + blobs`) to `1x` (`blobs`), keeping `tfs migrate-v2` within `2x` total disk.
#[cfg(target_os = "linux")]
fn punch_consumed_spool_range(spool: &File, offset: u64, length: u64) {
    const BLOCK: u64 = 4096;
    let Some(end) = offset.checked_add(length) else {
        return;
    };
    let Some(start_aligned) = offset.checked_add(BLOCK - 1).map(|v| v & !(BLOCK - 1)) else {
        return;
    };
    let end_aligned = end & !(BLOCK - 1);
    if end_aligned <= start_aligned {
        return;
    }
    let _ = rustix::fs::fallocate(
        spool,
        rustix::fs::FallocateFlags::PUNCH_HOLE | rustix::fs::FallocateFlags::KEEP_SIZE,
        start_aligned,
        end_aligned - start_aligned,
    );
}

#[cfg(not(target_os = "linux"))]
fn punch_consumed_spool_range(_spool: &File, _offset: u64, _length: u64) {}

#[cfg(test)]
mod group_tests;

#[cfg(test)]
mod spool_reclaim_tests {
    use super::*;
    use crate::format::{ClassRef, Config, Dtype, GroupKind};
    use crate::store::StoreWriter;

    #[cfg(target_os = "linux")]
    #[test]
    fn punch_consumed_spool_range_preserves_boundary_bytes_and_reclaims_blocks() {
        use std::os::unix::fs::MetadataExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spool.bin");
        let mut file = open(&path, true, false).unwrap();

        // 1 MiB file filled with deterministic non-zero sentinel bytes.
        let total = 1024 * 1024usize;
        let prefix_len = 4096 - 17;
        let punched_len = 512 * 1024 + 30;
        let mut data = vec![0xA5u8; total];
        for (i, b) in data.iter_mut().enumerate() {
            *b = ((i % 251) + 1) as u8;
        }
        file.write_all(&data).unwrap();
        file.sync_data().unwrap();
        let blocks_before = file.metadata().unwrap().blocks();

        punch_consumed_spool_range(&file, prefix_len as u64, punched_len as u64);

        let mut after = Vec::new();
        file.seek(SeekFrom::Start(0)).unwrap();
        file.read_to_end(&mut after).unwrap();
        assert_eq!(after.len(), total);

        // Strictly interior 4 KiB-aligned range [4096 .. 4096 + 512*1024) was punched (reads as 0).
        let start_aligned = 4096usize;
        let end_aligned = (prefix_len + punched_len) & !4095;
        assert!(end_aligned > start_aligned);
        // Every byte outside the strictly interior aligned range MUST be 100% intact.
        assert_eq!(&after[..start_aligned], &data[..start_aligned]);
        assert_eq!(&after[end_aligned..], &data[end_aligned..]);
        assert!(after[start_aligned..end_aligned].iter().all(|&b| b == 0));

        let blocks_after = file.metadata().unwrap().blocks();
        assert!(
            blocks_after < blocks_before,
            "expected blocks_after ({blocks_after}) < blocks_before ({blocks_before})"
        );
    }

    #[derive(Debug)]
    struct FaultyUpload {
        fail_sealed_on: usize,
        fail_commit_once: std::sync::atomic::AtomicBool,
        sealed_calls: std::sync::atomic::AtomicUsize,
    }

    impl FaultyUpload {
        fn fail_chunk(call: usize) -> Arc<Self> {
            Arc::new(Self {
                fail_sealed_on: call,
                fail_commit_once: std::sync::atomic::AtomicBool::new(false),
                sealed_calls: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn fail_commit_once() -> Arc<Self> {
            Arc::new(Self {
                fail_sealed_on: 0,
                fail_commit_once: std::sync::atomic::AtomicBool::new(true),
                sealed_calls: std::sync::atomic::AtomicUsize::new(0),
            })
        }
    }

    impl Upload for FaultyUpload {
        fn sealed(&self, _store: &Store, _object: &ObjectRef) -> err::Result<()> {
            let call = self.sealed_calls.fetch_add(1, Ordering::SeqCst) + 1;
            if self.fail_sealed_on != 0 && call == self.fail_sealed_on {
                return err::refuse(err::Code::TRANSFER_FAILED, "injected chunk upload failure");
            }
            Ok(())
        }

        fn commit(
            &self,
            header: Vec<u8>,
            repo: &BTreeMap<String, ObjectRef>,
        ) -> err::Result<Tree> {
            if self.fail_commit_once.swap(false, Ordering::SeqCst) {
                return err::refuse(err::Code::TRANSFER_FAILED, "injected commit upload failure");
            }
            let header_ref = ObjectRef {
                sha256: crate::sha256::hex_digest(&header),
                length: header.len() as u64,
            };
            Tree::of("", header_ref, repo).map_err(|e| err::Refusal {
                code: err::Code::IO_FAILED,
                detail: e.to_string(),
            })
        }
    }

    fn open_test_store(dir: &Path) -> (StoreWriter, Store) {
        let mut handle = StoreWriter::open_exclusive(dir).unwrap();
        handle
            .complete_reconciliation(&Default::default(), &Default::default())
            .unwrap();
        let store = handle.store().clone();
        (handle, store)
    }

    fn non_zero_bytes(len: usize, seed: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (((i.wrapping_mul(seed).wrapping_add(seed)) % 251) + 1) as u8)
            .collect()
    }

    fn write_two_chunk_model(
        w: &mut Writer,
        version: format::HeaderVersion,
        a_bytes: &[u8],
        b_bytes: &[u8],
    ) {
        w.set_format_version(version);
        w.component(
            "model",
            ClassRef::new("cozy", "1", "Test"),
            Config::new(),
            None,
        )
        .unwrap();
        if version == format::HeaderVersion::V2 {
            w.set_component_arch("model", "cozy.test/1").unwrap();
        }
        w.get("model")
            .with_group(1, GroupKind::StreamedBlock { index: 0 })
            .unwrap()
            .put(
                "blk.0.w",
                &Dtype::U8,
                &[a_bytes.len() as u64],
                Data::Plain(Source::Read(&mut &a_bytes[..])),
            )
            .unwrap();
        w.get("model")
            .with_group(2, GroupKind::StreamedBlock { index: 1 })
            .unwrap()
            .put(
                "blk.1.w",
                &Dtype::U8,
                &[b_bytes.len() as u64],
                Data::Plain(Source::Read(&mut &b_bytes[..])),
            )
            .unwrap();
    }

    #[test]
    fn ephemeral_mid_commit_failure_poisons_retry() {
        let dir = tempfile::tempdir().unwrap();
        let (_handle, store) = open_test_store(dir.path());
        // 32 KiB per tensor (well over 4 KiB) so Linux PUNCH_HOLE zeroes interior spool blocks.
        let a_bytes = non_zero_bytes(32 * 1024, 3);
        let b_bytes = non_zero_bytes(32 * 1024, 7);

        // 1. Mid-chunk failure on chunk 2 poisons retry in both V1 and V2.
        for version in [format::HeaderVersion::V1, format::HeaderVersion::V2] {
            let mut w = Writer::open(&store, None, None).unwrap();
            let upload = FaultyUpload::fail_chunk(2);
            w.uploading(Arc::clone(&upload) as Arc<dyn Upload>);
            write_two_chunk_model(&mut w, version, &a_bytes, &b_bytes);

            assert!(w.commit().is_err(), "{version:?}: chunk 2 upload must fail");
            assert_eq!(upload.sealed_calls.load(Ordering::SeqCst), 2);
            assert!(w.spool_reclaimed);
            assert!(w.committed().is_none());
            assert!(w.fence.is_some());
            assert!(w.hold.is_some());

            let retry = w.commit();
            let err = retry.expect_err("retrying poisoned ephemeral writer must fail");
            assert!(
                err.to_string()
                    .contains("ephemeral writer spool was reclaimed during an interrupted commit"),
                "unexpected retry error: {err}"
            );
            assert_eq!(
                upload.sealed_calls.load(Ordering::SeqCst),
                2,
                "poisoned retry must not repack or upload zeroed chunks"
            );
        }

        // 2. Failure during upload.commit keeps fence/hold and raw.committed() intact while poisoning retry.
        let mut w = Writer::open(&store, None, None).unwrap();
        w.uploading(FaultyUpload::fail_commit_once());
        write_two_chunk_model(&mut w, format::HeaderVersion::V2, &a_bytes, &b_bytes);

        assert!(w.commit().is_err(), "upload.commit failure must propagate");
        assert!(w.spool_reclaimed);
        assert!(w.fence.is_some());
        assert!(w.hold.is_some());
        let local_header = w
            .committed()
            .cloned()
            .expect("local checkpoint remains inspectable via committed() on upload.commit error");
        let ck = store.checkpoint(&local_header).unwrap();
        assert_eq!(ck.read("model", "blk.0.w").unwrap(), a_bytes);
        assert_eq!(ck.read("model", "blk.1.w").unwrap(), b_bytes);

        let retry = w.commit();
        let err = retry.expect_err("retrying after upload.commit failure must fail");
        assert!(
            err.to_string()
                .contains("ephemeral writer spool was reclaimed during an interrupted commit"),
            "unexpected retry error: {err}"
        );
    }

    /// `/dev/zero` gives back what was put and can't be flushed, as after a write that the disk refused.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_spool_the_disk_refused_becomes_no_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let (_handle, store) = open_test_store(dir.path());
        let zeros = vec![0; 32 * 1024];
        for version in [format::HeaderVersion::V1, format::HeaderVersion::V2] {
            let mut w = Writer::open(&store, None, None).unwrap();
            write_two_chunk_model(&mut w, version, &zeros, &zeros);
            w.spool = File::open("/dev/zero").unwrap();
            let refused = w.commit().expect_err("the disk refused the spool").to_string();
            assert!(refused.starts_with("sync "), "{refused}");
            assert!(w.committed().is_none() && !w.dir.exists());
        }
    }

    #[test]
    fn resumable_mid_commit_failure_preserves_spool_and_commits_exact_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let (_handle, store) = open_test_store(dir.path());
        let a_bytes = non_zero_bytes(32 * 1024, 5);
        let b_bytes = non_zero_bytes(32 * 1024, 11);
        let mut expected_spool = Vec::with_capacity(a_bytes.len() + b_bytes.len());
        expected_spool.extend_from_slice(&a_bytes);
        expected_spool.extend_from_slice(&b_bytes);

        // 1. Same-writer retry after chunk 2 failure preserves spool and commits exact bytes (V1 & V2).
        for (idx, version) in [format::HeaderVersion::V1, format::HeaderVersion::V2]
            .into_iter()
            .enumerate()
        {
            let key = format!("resumable-retry-{idx}");
            let mut w = Writer::open(&store, None, Some(&key)).unwrap();
            let upload = FaultyUpload::fail_chunk(2);
            w.uploading(Arc::clone(&upload) as Arc<dyn Upload>);
            write_two_chunk_model(&mut w, version, &a_bytes, &b_bytes);

            assert!(w.commit().is_err(), "{version:?}: chunk 2 upload must fail");
            assert_eq!(upload.sealed_calls.load(Ordering::SeqCst), 2);
            assert!(!w.spool_reclaimed);

            let mut spool_bytes = Vec::new();
            w.spool.seek(SeekFrom::Start(0)).unwrap();
            w.spool.read_to_end(&mut spool_bytes).unwrap();
            assert_eq!(
                spool_bytes, expected_spool,
                "{version:?}: resumable spool must remain 100% unpunched"
            );

            let header_ref = w.commit().unwrap();
            let ck = store.checkpoint(&header_ref).unwrap();
            assert_eq!(ck.read("model", "blk.0.w").unwrap(), a_bytes);
            assert_eq!(ck.read("model", "blk.1.w").unwrap(), b_bytes);
        }

        // 2. Drop + reopen by key after chunk 2 failure resumes cleanly with intact spool bytes.
        let key = "resumable-reopen-v2";
        {
            let mut w = Writer::open(&store, None, Some(key)).unwrap();
            let upload = FaultyUpload::fail_chunk(2);
            w.uploading(Arc::clone(&upload) as Arc<dyn Upload>);
            write_two_chunk_model(&mut w, format::HeaderVersion::V2, &a_bytes, &b_bytes);
            assert!(w.commit().is_err());
            assert_eq!(upload.sealed_calls.load(Ordering::SeqCst), 2);
            assert!(!w.spool_reclaimed);
        }
        let mut resumed = Writer::open(&store, None, Some(key)).unwrap();
        assert!(resumed.has("model", "blk.0.w"));
        assert!(resumed.has("model", "blk.1.w"));
        resumed.set_format_version(format::HeaderVersion::V2);
        resumed
            .component(
                "model",
                ClassRef::new("cozy", "1", "Test"),
                Config::new(),
                None,
            )
            .unwrap();
        resumed.set_component_arch("model", "cozy.test/1").unwrap();
        resumed
            .set_group_kind("model", 1, GroupKind::StreamedBlock { index: 0 })
            .unwrap();
        resumed
            .set_group_kind("model", 2, GroupKind::StreamedBlock { index: 1 })
            .unwrap();
        let header_ref = resumed.commit().unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();
        assert!(ck.header().is_v2());
        assert_eq!(ck.read("model", "blk.0.w").unwrap(), a_bytes);
        assert_eq!(ck.read("model", "blk.1.w").unwrap(), b_bytes);
    }

    #[test]
    fn ephemeral_commit_v2_preserves_exact_bytes_across_unaligned_spool_slices() {
        let dir = tempfile::tempdir().unwrap();
        let mut handle = StoreWriter::open_exclusive(dir.path()).unwrap();
        handle
            .complete_reconciliation(&Default::default(), &Default::default())
            .unwrap();
        let store = handle.store().clone();

        // Write tensors with unaligned sizes sharing spool 4 KiB blocks and out-of-order groups so
        // earlier-spooled and later-spooled tensors pack into different chunks.
        let mut w = Writer::open(&store, None, None).unwrap();
        w.set_format_version(format::HeaderVersion::V2);
        let a_bytes: Vec<u8> = (0..10002).map(|i| (i % 251) as u8).collect(); // unaligned, group 2
        let b_bytes: Vec<u8> = (0..20004).map(|i| ((i * 7) % 251) as u8).collect(); // unaligned, group 1
        let c_bytes: Vec<u8> = (0..15006).map(|i| ((i * 13) % 251) as u8).collect(); // unaligned, group 0
        w.component(
            "model",
            ClassRef::new("cozy", "1", "Test"),
            Config::new(),
            None,
        )
        .unwrap();
        w.set_component_arch("model", "cozy.test/1").unwrap();
        w.get("model")
            .with_group(2, GroupKind::StreamedBlock { index: 1 })
            .unwrap()
            .put(
                "blk.1.w",
                &Dtype::BF16,
                &[5001],
                Data::Plain(Source::Read(&mut &a_bytes[..])),
            )
            .unwrap();
        w.get("model")
            .with_group(1, GroupKind::StreamedBlock { index: 0 })
            .unwrap()
            .put(
                "blk.0.w",
                &Dtype::BF16,
                &[10002],
                Data::Plain(Source::Read(&mut &b_bytes[..])),
            )
            .unwrap();
        w.get("model")
            .with_group(0, GroupKind::PinnedShared)
            .unwrap()
            .put(
                "shared.w",
                &Dtype::BF16,
                &[7503],
                Data::Plain(Source::Read(&mut &c_bytes[..])),
            )
            .unwrap();
        let header_ref = w.commit().unwrap();
        let ck = store.checkpoint(&header_ref).unwrap();
        assert!(ck.header().is_v2());
        assert_eq!(ck.read("model", "blk.1.w").unwrap(), a_bytes);
        assert_eq!(ck.read("model", "blk.0.w").unwrap(), b_bytes);
        assert_eq!(ck.read("model", "shared.w").unwrap(), c_bytes);
    }
}
