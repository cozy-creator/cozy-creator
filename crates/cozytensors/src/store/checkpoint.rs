//! Read-only checkpoint reader over a CAS [`ReadOnlyStore`], plain folder, or portable
//! `.cozytensors` file.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{fail, file as file_layout, folder, invalid, Error, ReadOnlyStore, Result};
use crate::direct::read_file_exact_at;
use crate::format::{
    self, is_header, Body, Component, Header, Location, ObjectRef, Pipeline, TableIndex, Tensor,
    Value as FormatValue, CHUNKS_DIR, TABLE_INDEX_PATH,
};
use crate::sha256::{hex as sha256_hex, Sha256};

/// What to fetch or check: everything, some components, filtered tensors of a component,
/// repository side-files, explicit tensors, one part's range, or assets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Selection {
    #[default]
    All,
    /// Legacy names. Includes automatically inferred companion components.
    Components(Vec<String>),
    /// All and only these declared components, including explicit tokenizers and processors.
    ExactComponents(Vec<String>),
    /// Only the header. No payload is required.
    MetadataOnly,
    /// Select a component's tensors via optional include patterns and exclude patterns
    /// (matched by [`crate::format::tensor_key_matches_pattern`]), plus optional assets.
    ComponentFilter {
        component: String,
        include: Option<Vec<String>>,
        exclude: Vec<String>,
        include_assets: bool,
    },
    /// Select specific repository side-files from the commit [`crate::format::Tree`] (e.g.
    /// `tables/index.json` and precomputed side-file tables).
    RepoFiles { paths: Vec<String> },
    Tensors {
        component: String,
        keys: Vec<String>,
    },
    Part {
        component: String,
        key: String,
        role: Option<String>,
        range: Option<Range<u64>>,
    },
    Assets {
        component: String,
        names: Option<Vec<String>>,
    },
}

/// Where a read-only [`Checkpoint`] resolves chunk and asset bytes.
#[derive(Clone, Debug)]
enum Backing {
    Store(ReadOnlyStore),
    Folder {
        dir: PathBuf,
        cache: Option<ReadOnlyStore>,
    },
    PortableFile {
        path: PathBuf,
        /// Maps `sha256 -> (file_offset, length)` inside the portable `.cozytensors` file.
        offsets: Arc<BTreeMap<String, (u64, u64)>>,
    },
}

/// Read-only handle to an opened `cozytensors/1` checkpoint.
///
/// Zero writes, zero GC holds, zero network I/O.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    backing: Backing,
    id: ObjectRef,
    header: Arc<Header>,
    repo_files: Arc<BTreeMap<String, ObjectRef>>,
}

impl Checkpoint {
    pub(crate) fn from_store(
        store: ReadOnlyStore,
        id: ObjectRef,
        header: Header,
        repo_files: BTreeMap<String, ObjectRef>,
    ) -> Self {
        Self {
            backing: Backing::Store(store),
            id,
            header: Arc::new(header),
            repo_files: Arc::new(repo_files),
        }
    }

    /// Open a plain checkpoint folder (`model.cozytensors` + `chunks/<sha256>`), optionally
    /// falling back to `cache` for thin folders.
    pub fn open_folder(dir: &Path, cache: Option<ReadOnlyStore>) -> Result<Self> {
        let mut headers: Vec<String> = folder::files(dir, "")?
            .into_iter()
            .filter(|p| is_header(p))
            .collect();
        headers.sort();
        let header_rel = match headers.as_slice() {
            [one] => one,
            [] => return Err(invalid(dir, "folder holds no .cozytensors header")),
            _ => return Err(invalid(dir, "folder holds multiple .cozytensors headers")),
        };
        let header_path = dir.join(header_rel);
        let (file, bytes, parsed) = file_layout::header(&header_path)?;
        let file_len = file.metadata().map_err(fail("stat", &header_path))?.len();
        if file_len > bytes.len() as u64 {
            return Err(invalid(
                &header_path,
                format!(
                    "complete portable .cozytensors file ({file_len} bytes, {} byte header) \
                     has embedded payload; open it with Checkpoint::open_file",
                    bytes.len()
                ),
            ));
        }
        Ok(Self {
            backing: Backing::Folder {
                dir: dir.to_path_buf(),
                cache,
            },
            id: ObjectRef::of(&bytes),
            header: Arc::new(parsed),
            repo_files: Arc::new(BTreeMap::new()),
        })
    }

    /// Open a complete portable `.cozytensors` file (spec §11) directly read-only without copying
    /// it into a store.
    pub fn open_file(path: &Path) -> Result<Self> {
        let (file, bytes, parsed) = file_layout::header(path)?;
        let actual_len = file.metadata().map_err(fail("stat", path))?.len();
        let (entries, expected_len) = file_layout::layout(&parsed, bytes.len() as u64)?;
        if actual_len != expected_len {
            return Err(invalid(
                path,
                format!(
                    "complete portable checkpoint needs {expected_len} bytes, has {actual_len}"
                ),
            ));
        }
        let mut offsets = BTreeMap::new();
        for (start, obj) in entries {
            offsets.entry(obj.sha256).or_insert((start, obj.length));
        }
        Ok(Self {
            backing: Backing::PortableFile {
                path: path.to_path_buf(),
                offsets: Arc::new(offsets),
            },
            id: ObjectRef::of(&bytes),
            header: Arc::new(parsed),
            repo_files: Arc::new(BTreeMap::new()),
        })
    }

    pub fn id(&self) -> &ObjectRef {
        &self.id
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn pipeline(&self) -> Option<&Pipeline> {
        self.header.pipeline()
    }

    pub fn components(&self) -> &[Component] {
        self.header.components()
    }

    pub fn component(&self, name: &str) -> Result<&Component> {
        self.header
            .component(name)
            .ok_or_else(|| format::Error::Invalid(format!("no component {name:?}")).into())
    }

    pub fn tensor(&self, component: &str, key: &str) -> Result<&Tensor> {
        self.header
            .tensor(component, key)
            .ok_or_else(|| format::Error::Invalid(format!("no tensor {component}/{key}")).into())
    }

    pub fn repo_files(&self) -> &BTreeMap<String, ObjectRef> {
        &self.repo_files
    }

    /// Strictly validate every tensor in this checkpoint against [`crate::ExecLayout::validate_header`].
    ///
    /// Loudly refuses non-canonical wire encodings (such as ComfyUI NVFP4 `high_first` /
    /// `cublas_128x4` or reciprocal `divide`) on open before binding to GPU kernels (`tfs-315`, `tfs-316`).
    pub fn validate_canonical(&self) -> Result<()> {
        crate::ExecLayout::validate_header(&self.header)?;
        Ok(())
    }

    /// Resolve the on-disk path of chunk `index` (for `Store` and `Folder` backings).
    /// Returns [`Error::Invalid`] for embedded portable files where chunks share one file.
    pub fn chunk_path(&self, index: usize) -> Result<PathBuf> {
        let obj = self
            .header
            .chunks
            .get(index)
            .ok_or_else(|| format::Error::Invalid(format!("no chunk {index}")))?;
        match &self.backing {
            Backing::Store(store) => store.object_path(obj),
            Backing::Folder { dir, cache } => {
                let own = dir.join(CHUNKS_DIR).join(&obj.sha256);
                if own.exists() {
                    let len = std::fs::metadata(&own).map_err(fail("stat", &own))?.len();
                    if len != obj.length {
                        return Err(Error::Mismatch {
                            expected: obj.clone(),
                            got: format!("{len} bytes at {}", own.display()),
                        });
                    }
                    Ok(own)
                } else if let Some(store) = cache {
                    store.object_path(obj)
                } else {
                    Err(Error::Absent(obj.sha256.clone()))
                }
            }
            Backing::PortableFile { path, .. } => Err(invalid(
                path,
                "portable .cozytensors file embeds chunks at offsets; read via bytes_into/read_targets_host",
            )),
        }
    }

    /// Open chunk `index` and return `(file, base_offset_in_file)`.
    fn open_chunk_with_base(&self, index: usize) -> Result<(File, u64, PathBuf)> {
        let obj = self
            .header
            .chunks
            .get(index)
            .ok_or_else(|| format::Error::Invalid(format!("no chunk {index}")))?;
        self.open_object_with_base(obj)
    }

    fn open_object_with_base(&self, object: &ObjectRef) -> Result<(File, u64, PathBuf)> {
        match &self.backing {
            Backing::Store(store) => {
                let path = store.blob_path(&object.sha256)?;
                let file = store.open_object(object)?;
                Ok((file, 0, path))
            }
            Backing::Folder { dir, cache } => {
                let own = dir.join(CHUNKS_DIR).join(&object.sha256);
                match File::open(&own) {
                    Ok(file) => {
                        let len = file.metadata().map_err(fail("stat", &own))?.len();
                        if len != object.length {
                            return Err(Error::Mismatch {
                                expected: object.clone(),
                                got: format!("{len} bytes at {}", own.display()),
                            });
                        }
                        Ok((file, 0, own))
                    }
                    Err(err) if err.kind() == io::ErrorKind::NotFound => match cache {
                        Some(store) => {
                            let path = store.blob_path(&object.sha256)?;
                            let file = store.open_object(object)?;
                            Ok((file, 0, path))
                        }
                        None => Err(Error::Absent(object.sha256.clone())),
                    },
                    Err(err) => Err(fail("open", &own)(err)),
                }
            }
            Backing::PortableFile { path, offsets } => {
                let &(start, len) = offsets
                    .get(&object.sha256)
                    .ok_or_else(|| Error::Absent(object.sha256.clone()))?;
                if len != object.length {
                    return Err(Error::Mismatch {
                        expected: object.clone(),
                        got: format!("{len} bytes in {}", path.display()),
                    });
                }
                let file = File::open(path).map_err(fail("open", path))?;
                Ok((file, start, path.clone()))
            }
        }
    }

    /// Read a component asset's full bytes.
    pub fn asset(&self, component: &str, name: &str) -> Result<Vec<u8>> {
        let Some(object) = self.component(component)?.assets.get(name) else {
            return Err(format::Error::Invalid(format!("{component} has no asset {name:?}")).into());
        };
        self.read_object_bytes(object)
    }

    /// Read a commit repository side-file (e.g. `tables/index.json`).
    pub fn read_repo_file(&self, path: &str) -> Result<Vec<u8>> {
        let Some(object) = self.repo_files.get(path) else {
            return Err(Error::Absent(format!("repo file {path:?}")));
        };
        match self.read_object_bytes(object) {
            Ok(bytes) => Ok(bytes),
            Err(Error::Absent(sha)) => {
                if let Backing::Folder { dir, .. } = &self.backing {
                    let direct = dir.join(path);
                    if let Ok(mut file) = File::open(&direct) {
                        let len = file.metadata().map_err(fail("stat", &direct))?.len();
                        if len == object.length {
                            let mut bytes = Vec::with_capacity(object.length as usize);
                            file.read_to_end(&mut bytes).map_err(fail("read", path))?;
                            return Ok(bytes);
                        }
                    }
                }
                Err(Error::Absent(sha))
            }
            Err(other) => Err(other),
        }
    }

    /// Parse `tables/index.json` (`cozy.tables/1`) if attached to this checkpoint's commit tree.
    pub fn table_index(&self) -> Result<Option<TableIndex>> {
        if !self.repo_files.contains_key(TABLE_INDEX_PATH) {
            return Ok(None);
        }
        let bytes = self.read_repo_file(TABLE_INDEX_PATH)?;
        Ok(Some(TableIndex::parse(&bytes)?))
    }

    fn read_object_bytes(&self, object: &ObjectRef) -> Result<Vec<u8>> {
        let (file, base, path) = self.open_object_with_base(object)?;
        let len = usize::try_from(object.length)
            .map_err(|_| invalid(&path, "object exceeds platform address space"))?;
        let mut buf = vec![0u8; len];
        read_file_exact_at(&file, &mut buf, base).map_err(fail("read", &path))?;
        Ok(buf)
    }

    /// Read stored bytes at `at` into `buf`.
    pub fn bytes_into(&self, at: &Location, buf: &mut [u8]) -> Result<()> {
        self.read_targets_host(&mut [(at, buf)])
    }

    /// Read multiple `(location, buffer)` host targets in offset-sorted chunk order using safe
    /// positioned `pread` (`FileExt::read_exact_at`), opening each referenced chunk once.
    pub fn read_targets_host(&self, targets: &mut [(&Location, &mut [u8])]) -> Result<()> {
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
        let mut files: BTreeMap<usize, (File, u64, PathBuf)> = BTreeMap::new();
        for (chunk, start, dst) in spans {
            let entry = match files.entry(chunk) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(self.open_chunk_with_base(chunk)?)
                }
            };
            let (file, base, path) = entry;
            let file_off = base
                .checked_add(start)
                .ok_or_else(|| invalid(path.clone(), "chunk offset overflows"))?;
            read_file_exact_at(file, dst, file_off).map_err(fail("read", path.clone()))?;
        }
        Ok(())
    }

    /// Deterministic SHA-256 fingerprint over the sorted weighted tensors of `component`.
    pub fn component_weights_fingerprint(&self, component: &str) -> Result<String> {
        component_weights_fingerprint_header(&self.header, component)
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
}

/// Compute a deterministic SHA-256 fingerprint over the sorted weighted tensors of `component`
/// in `header` ONLY — strictly excluding tokenizer/processor/chat-template assets,
/// `component.config`, `component.class`, and checkpoint header metadata.
pub fn component_weights_fingerprint_header(header: &Header, component: &str) -> Result<String> {
    fn feed_str(h: &mut Sha256, s: &str) {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }

    fn feed_shape(h: &mut Sha256, shape: &[u64]) {
        h.update(&(shape.len() as u64).to_le_bytes());
        for &d in shape {
            h.update(&d.to_le_bytes());
        }
    }

    fn feed_value(h: &mut Sha256, val: &FormatValue) {
        match val {
            FormatValue::Bool(b) => {
                h.update(b"B");
                h.update(&[u8::from(*b)]);
            }
            FormatValue::Int(i) => {
                h.update(b"I");
                h.update(&i.to_le_bytes());
            }
            FormatValue::Str(s) => {
                h.update(b"S");
                feed_str(h, s);
            }
            FormatValue::List(items) => {
                h.update(b"L");
                h.update(&(items.len() as u64).to_le_bytes());
                for item in items {
                    feed_value(h, item);
                }
            }
            FormatValue::Map(map) => {
                h.update(b"M");
                h.update(&(map.len() as u64).to_le_bytes());
                for (k, v) in map {
                    feed_str(h, k);
                    feed_value(h, v);
                }
            }
        }
    }

    fn feed_location(h: &mut Sha256, header: &Header, loc: &Location) -> Result<()> {
        let spans = header.spans(loc);
        h.update(&(spans.len() as u64).to_le_bytes());
        for span in spans {
            let chunk = header
                .chunks
                .get(span.chunk)
                .ok_or_else(|| format::Error::Invalid(format!("no chunk {}", span.chunk)))?;
            feed_str(h, &chunk.sha256);
            h.update(&span.start.to_le_bytes());
            h.update(&span.length.to_le_bytes());
        }
        Ok(())
    }

    let comp = header
        .component(component)
        .ok_or_else(|| format::Error::Invalid(format!("no component {component:?}")))?;
    if comp.tensors.is_empty() {
        return Err(format::Error::Invalid(format!(
            "component {component:?} has no weight tensors"
        ))
        .into());
    }
    let mut tensors: Vec<&Tensor> = comp.tensors.iter().collect();
    tensors.sort_by(|a, b| a.key.cmp(&b.key));

    let mut h = Sha256::new();
    h.update(b"tensorfs-component-weights-v1\0");
    h.update(&(tensors.len() as u64).to_le_bytes());
    for t in tensors {
        feed_str(&mut h, &t.key);
        feed_str(&mut h, t.dtype.name());
        feed_shape(&mut h, &t.shape);
        match &t.body {
            Body::Data(loc) => {
                h.update(b"D");
                feed_location(&mut h, header, loc)?;
            }
            Body::Encoded { encoding, parts } => {
                h.update(b"E");
                feed_str(&mut h, &encoding.scheme);
                h.update(&(encoding.params.len() as u64).to_le_bytes());
                for (k, v) in &encoding.params {
                    feed_str(&mut h, k);
                    feed_value(&mut h, v);
                }
                let mut sorted_parts: Vec<_> = parts.iter().collect();
                sorted_parts.sort_by(|a, b| a.role.cmp(&b.role));
                h.update(&(sorted_parts.len() as u64).to_le_bytes());
                for p in sorted_parts {
                    feed_str(&mut h, &p.role);
                    feed_str(&mut h, p.dtype.name());
                    feed_shape(&mut h, &p.shape);
                    feed_location(&mut h, header, &p.at())?;
                }
            }
        }
    }
    Ok(sha256_hex(&h.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ClassRef, Config, Dtype, Metadata, Tree, HEADER_PATH};
    use crate::store::STORE_FORMAT_STR;

    fn write_blob(root: &Path, bytes: &[u8]) -> ObjectRef {
        let obj = ObjectRef::of(bytes);
        let path = root
            .join("blobs")
            .join(&obj.sha256[..2])
            .join(&obj.sha256[2..4])
            .join(&obj.sha256);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
        obj
    }

    #[test]
    fn readonly_store_opens_and_reads_checkpoint_and_portable_file() {
        let dir = tempfile::tempdir().unwrap();
        let store_root = dir.path().join("store");
        std::fs::create_dir_all(&store_root).unwrap();
        std::fs::write(store_root.join("format"), format!("{STORE_FORMAT_STR}\n")).unwrap();

        let mut chunk0 = vec![0u8; 8192];
        for (i, b) in chunk0[..16].iter_mut().enumerate() {
            *b = (i as u8).wrapping_add(10);
        }
        for (i, b) in chunk0[4096..4112].iter_mut().enumerate() {
            *b = (i as u8).wrapping_add(50);
        }
        let chunk_ref = write_blob(&store_root, &chunk0);
        let tok_bytes = b"{\"vocab\": 42}".to_vec();
        let tok_ref = write_blob(&store_root, &tok_bytes);

        let comp = Component {
            name: "model".into(),
            class: ClassRef::new("cozy", "1", "Toy"),
            config: Config::new(),
            tensors: vec![
                Tensor {
                    key: "a.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![4],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 0,
                        length: 16,
                    }),
                },
                Tensor {
                    key: "b.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![4],
                    body: Body::Data(Location {
                        chunk: 0,
                        offset: 4096,
                        length: 16,
                    }),
                },
            ],
            assets: BTreeMap::from([("tokenizer.json".into(), tok_ref.clone())]),
            config_file: None,
        };
        let header = Header::new(vec![chunk_ref.clone()], None, vec![comp], Metadata::new()).unwrap();
        let header_bytes = header.to_cbor().unwrap();
        let header_ref = write_blob(&store_root, &header_bytes);
        let tree = Tree::of("bf16", header_ref.clone(), &BTreeMap::new()).unwrap();
        let tree_ref = write_blob(&store_root, &tree.to_json().unwrap());

        let ro = ReadOnlyStore::open(&store_root).unwrap();
        let ck = ro.at_checkpoint(&tree_ref).unwrap();
        assert_eq!(ck.id(), &header_ref);
        assert_eq!(ck.asset("model", "tokenizer.json").unwrap(), tok_bytes);

        let loc_a = Location { chunk: 0, offset: 0, length: 16 };
        let loc_b = Location { chunk: 0, offset: 4096, length: 16 };
        let mut buf_a = [0u8; 16];
        let mut buf_b = [0u8; 16];
        ck.read_targets_host(&mut [(&loc_b, &mut buf_b), (&loc_a, &mut buf_a)])
            .unwrap();
        assert_eq!(&buf_a, &chunk0[..16]);
        assert_eq!(&buf_b, &chunk0[4096..4112]);

        // Build a complete portable `.cozytensors` file and open it read-only too.
        let portable_path = dir.path().join("portable.cozytensors");
        let (entries, total_len) = file_layout::layout(&header, header_bytes.len() as u64).unwrap();
        let mut portable = vec![0u8; total_len as usize];
        portable[..header_bytes.len()].copy_from_slice(&header_bytes);
        for (start, obj) in entries {
            let data = if obj == chunk_ref {
                &chunk0
            } else {
                &tok_bytes
            };
            portable[start as usize..start as usize + data.len()].copy_from_slice(data);
        }
        std::fs::write(&portable_path, &portable).unwrap();

        let pck = Checkpoint::open_file(&portable_path).unwrap();
        assert_eq!(pck.asset("model", "tokenizer.json").unwrap(), tok_bytes);
        let mut pbuf = [0u8; 16];
        pck.bytes_into(&loc_b, &mut pbuf).unwrap();
        assert_eq!(&pbuf, &chunk0[4096..4112]);

        // Also test plain folder open.
        let folder_dir = dir.path().join("plain_folder");
        std::fs::create_dir_all(folder_dir.join(CHUNKS_DIR)).unwrap();
        std::fs::write(folder_dir.join(HEADER_PATH), &header_bytes).unwrap();
        std::fs::write(folder_dir.join(CHUNKS_DIR).join(&chunk_ref.sha256), &chunk0).unwrap();
        let fck = Checkpoint::open_folder(&folder_dir, Some(ro)).unwrap();
        let mut fbuf = [0u8; 16];
        fck.bytes_into(&loc_a, &mut fbuf).unwrap();
        assert_eq!(&fbuf, &chunk0[..16]);
        assert_eq!(fck.asset("model", "tokenizer.json").unwrap(), tok_bytes);
    }
}
