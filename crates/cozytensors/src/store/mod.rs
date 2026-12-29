//! Read-only CAS store, and opening the checkpoints in it (`tfs-315`).
//!
//! Zero writes, zero GC, zero locks, zero HTTP, zero async runtime.
//! Reads `<root>/{format, blobs/<aa>/<bb>/<sha256>, refs/<org>/<name>.json}` as well as plain
//! checkpoint folders and complete portable `.cozytensors` files.

pub mod checkpoint;
pub mod file;
pub mod folder;
pub mod records;

pub use checkpoint::{component_weights_fingerprint_header, OpenedCheckpoint, Selection};

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::err::{Code, Refusal};
use crate::format::{self, is_digest, Header, ObjectRef, Tree};

/// On-disk store format version number (`tensorfs.store/1`).
pub const STORE_FORMAT: u32 = 1;

/// On-disk store `format` file contents.
pub const STORE_FORMAT_STR: &str = "tensorfs.store/1";

/// Upper bound on CBOR headers and JSON tree/ref documents read into memory (256 MiB).
pub const MAX_DOCUMENT: u64 = 256 << 20;

/// Why a read-only store operation failed.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{op} {}: {source}", path.display())]
    Io {
        op: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("TensorFS object {0} is absent (not downloaded locally)")]
    Absent(String),
    #[error("expected {} ({} bytes), got {got}", expected.sha256, expected.length)]
    Mismatch { expected: ObjectRef, got: String },
    #[error("{}: {why}", path.display())]
    Invalid { path: PathBuf, why: String },
    /// A document or tensor breaks `cozytensors/1`.
    #[error(transparent)]
    Format(#[from] format::Error),
}

impl Error {
    /// Convert to a typed [`Refusal`].
    pub fn refusal(self) -> Refusal {
        let code = match &self {
            Error::Io { source, .. } if source.kind() == io::ErrorKind::WouldBlock => {
                Code::STORE_BUSY
            }
            Error::Io { source, .. } => crate::err::io_code(source),
            Error::Absent(_) => Code::OBJECT_ABSENT,
            Error::Mismatch { .. } => Code::OBJECT_ID_MISMATCH,
            Error::Invalid { .. } => Code::UNKNOWN_FORMAT,
            Error::Format(format::Error::UnknownScheme(_)) => Code::UNKNOWN_ENCODING,
            Error::Format(format::Error::Decode(_) | format::Error::Encode(_)) => {
                Code::ENCODING_MISMATCH
            }
            Error::Format(format::Error::Format { .. }) => Code::UNKNOWN_FORMAT,
            Error::Format(format::Error::Invalid(_)) => Code::TENSOR_SCHEMA_MISMATCH,
        };
        Refusal {
            code,
            detail: self.to_string(),
        }
    }
}

/// A result that fails with a read-only store [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn fail(op: &'static str, path: impl Into<PathBuf>) -> impl FnOnce(io::Error) -> Error {
    let path = path.into();
    move |source| Error::Io { op, path, source }
}

pub(crate) fn invalid(path: impl Into<PathBuf>, why: impl ToString) -> Error {
    Error::Invalid {
        path: path.into(),
        why: why.to_string(),
    }
}

/// What is at a blob's path: the one answer, for every reader, to whether a stored object is here. A store's own file was hashed as it
/// came in. A link into a folder of models that others keep (`tensorfs`' `Store::link`) was made once its file had been hashed, and
/// carries that file's time of change: where the file is gone, or was changed since, the object is absent.
pub fn stat_blob(path: &Path) -> io::Result<fs::Metadata> {
    let here = fs::symlink_metadata(path)?;
    if !here.is_symlink() {
        return Ok(here);
    }
    let file = fs::metadata(path)?;
    match file.is_file() && file.modified()? == here.modified()? {
        true => Ok(file),
        false => Err(io::ErrorKind::NotFound.into()),
    }
}

/// Opens the file at a blob's path, where `stat_blob` finds one.
pub fn open_blob(path: &Path) -> io::Result<File> {
    stat_blob(path)?;
    File::open(path)
}

/// Read-only handle to a local TensorFS CAS store (`tensorfs.store/1`).
///
/// Never creates directories, never acquires write locks, never mutates refs or GC metadata.
#[derive(Clone, Debug)]
pub struct ReadOnlyStore {
    root: PathBuf,
}

impl ReadOnlyStore {
    /// Open an existing store root read-only, verifying its `format` marker is `tensorfs.store/1`
    /// (JSON `{"format":"tensorfs.store/1"}` or bare `"tensorfs.store/1"`).
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        let format_path = root.join("format");
        let text = fs::read_to_string(&format_path).map_err(fail("read", &format_path))?;
        let trimmed = text.trim();
        let found = if trimmed.starts_with('{') {
            #[derive(serde::Deserialize)]
            struct Record {
                format: String,
            }
            serde_json::from_str::<Record>(trimmed)
                .map(|r| r.format)
                .map_err(|e| invalid(&format_path, format!("invalid format record: {e}")))?
        } else {
            trimmed.to_owned()
        };
        let same_major = found
            .strip_prefix(STORE_FORMAT_STR)
            .is_some_and(|rest| {
                rest.is_empty()
                    || rest
                        .strip_prefix('.')
                        .is_some_and(|m| !m.is_empty() && m.bytes().all(|c| c.is_ascii_digit()))
            });
        if !same_major {
            return Err(invalid(
                &format_path,
                format!("store format {found:?} is not {STORE_FORMAT_STR:?}"),
            ));
        }
        Ok(Self { root })
    }

    /// Root directory of this store.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Validated path to a blob by 64-char lowercase hex digest (`blobs/<aa>/<bb>/<sha256>`).
    pub fn blob_path(&self, sha256: &str) -> Result<PathBuf> {
        if !is_digest(sha256) {
            return Err(format::Error::Invalid(format!(
                "sha256 {sha256:?} is not 64 lowercase hex digits"
            ))
            .into());
        }
        Ok(self
            .root
            .join("blobs")
            .join(&sha256[..2])
            .join(&sha256[2..4])
            .join(sha256))
    }

    /// Path to an [`ObjectRef`]'s blob file, checking that it exists and matches `object.length`.
    pub fn object_path(&self, object: &ObjectRef) -> Result<PathBuf> {
        let path = self.blob_path(&object.sha256)?;
        let meta = match stat_blob(&path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Err(Error::Absent(object.sha256.clone()));
            }
            Err(err) => return Err(fail("stat", &path)(err)),
        };
        if meta.len() != object.length {
            return Err(Error::Mismatch {
                expected: object.clone(),
                got: format!("{} bytes at {}", meta.len(), path.display()),
            });
        }
        Ok(path)
    }

    /// Open a blob by digest read-only.
    pub fn open_blob(&self, sha256: &str) -> Result<File> {
        let path = self.blob_path(sha256)?;
        match open_blob(&path) {
            Ok(file) => Ok(file),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                Err(Error::Absent(sha256.to_owned()))
            }
            Err(err) => Err(fail("open", &path)(err)),
        }
    }

    /// Open an [`ObjectRef`] read-only and verify its byte length matches `object.length`.
    pub fn open_object(&self, object: &ObjectRef) -> Result<File> {
        let path = self.blob_path(&object.sha256)?;
        let file = match open_blob(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Err(Error::Absent(object.sha256.clone()));
            }
            Err(err) => return Err(fail("open", &path)(err)),
        };
        let len = file.metadata().map_err(fail("stat", &path))?.len();
        if len != object.length {
            return Err(Error::Mismatch {
                expected: object.clone(),
                got: format!("{len} bytes at {}", path.display()),
            });
        }
        Ok(file)
    }

    /// True when `object` exists in `blobs/` with matching length.
    pub fn has_object(&self, object: &ObjectRef) -> Result<bool> {
        match self.object_path(object) {
            Ok(_) => Ok(true),
            Err(Error::Absent(_)) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Read an entire small document object (capped at [`MAX_DOCUMENT`]).
    pub fn read_document(&self, object: &ObjectRef) -> Result<Vec<u8>> {
        if object.length > MAX_DOCUMENT {
            return Err(invalid(
                self.blob_path(&object.sha256)?,
                format!("document exceeds {MAX_DOCUMENT} bytes"),
            ));
        }
        let mut file = self.open_object(object)?;
        let mut bytes = Vec::with_capacity(object.length as usize);
        file.read_to_end(&mut bytes)
            .map_err(fail("read", &object.sha256))?;
        Ok(bytes)
    }

    /// Parse a commit [`Tree`] document by [`ObjectRef`].
    pub fn tree(&self, tree: &ObjectRef) -> Result<Tree> {
        Ok(Tree::from_json(&self.read_document(tree)?)?)
    }

    /// Open the checkpoint whose `.cozytensors` header is `header`, with any encoding in it.
    ///
    /// For readers of more schemes than Strassen's closed set (`ggml.*` block types, `mxfp4`,
    /// `gptq.*`, `awq.*`, `bnb.*`), which check each tensor as they load it.
    pub fn checkpoint_unvalidated(&self, header: &ObjectRef) -> Result<OpenedCheckpoint> {
        let parsed = Header::from_cbor(&self.read_document(header)?)?;
        Ok(OpenedCheckpoint::new(header.clone(), parsed, Default::default()))
    }

    /// Open the checkpoint whose `.cozytensors` header is `header`; an encoding that Strassen
    /// doesn't load is refused ([`OpenedCheckpoint::canonical`]).
    pub fn checkpoint(&self, header: &ObjectRef) -> Result<OpenedCheckpoint> {
        self.checkpoint_unvalidated(header)?.canonical()
    }

    /// Open the checkpoint of the commit `tree`, with any encoding in it.
    pub fn at_checkpoint_unvalidated(&self, tree: &ObjectRef) -> Result<OpenedCheckpoint> {
        let parsed_tree = self.tree(tree)?;
        let (_, header) = parsed_tree.header()?;
        let parsed = Header::from_cbor(&self.read_document(header)?)?;
        let repo_files = parsed_tree
            .repo_files()
            .map(|(p, r)| (p.to_owned(), r.clone()))
            .collect();
        Ok(OpenedCheckpoint::new(header.clone(), parsed, repo_files))
    }

    /// Open the checkpoint of the commit `tree`; an encoding that Strassen doesn't load is refused.
    pub fn at_checkpoint(&self, tree: &ObjectRef) -> Result<OpenedCheckpoint> {
        self.at_checkpoint_unvalidated(tree)?.canonical()
    }

    /// Open a checkpoint by the digest of its commit tree (JSON) or its header (CBOR), with any
    /// encoding in it.
    pub fn checkpoint_by_digest_unvalidated(&self, sha256: &str) -> Result<OpenedCheckpoint> {
        let path = self.blob_path(sha256)?;
        let mut file = self.open_blob(sha256)?;
        let length = file.metadata().map_err(fail("stat", &path))?.len();
        if length > MAX_DOCUMENT {
            return Err(invalid(
                &path,
                format!("checkpoint header exceeds {MAX_DOCUMENT} bytes"),
            ));
        }
        let mut bytes = Vec::with_capacity(length as usize);
        file.read_to_end(&mut bytes).map_err(fail("read", &path))?;
        drop(file);
        let object = ObjectRef::new(sha256, bytes.len() as u64)?;
        if bytes.first() == Some(&b'{') && Tree::from_json(&bytes).is_ok() {
            return self.at_checkpoint_unvalidated(&object);
        }
        Ok(OpenedCheckpoint::new(object, Header::from_cbor(&bytes)?, Default::default()))
    }

    /// Open a checkpoint by the digest of its commit tree (JSON) or its header (CBOR); an encoding
    /// that Strassen doesn't load is refused.
    pub fn checkpoint_by_digest(&self, sha256: &str) -> Result<OpenedCheckpoint> {
        self.checkpoint_by_digest_unvalidated(sha256)?.canonical()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::format::{Body, ClassRef, Component, Config, Dtype, Encoding, Metadata, Part, Tensor, Value};

    fn write_blob(root: &Path, bytes: &[u8]) -> ObjectRef {
        let object = ObjectRef::of(bytes);
        let path = root.join("blobs").join(&object.sha256[..2]).join(&object.sha256[2..4]).join(&object.sha256);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
        object
    }

    #[test]
    fn every_way_to_open_refuses_an_encoding_outside_the_closed_set_unless_asked_not_to() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("format"), format!("{STORE_FORMAT_STR}\n")).unwrap();
        let chunk = write_blob(dir.path(), &[0u8; 4096]);
        let tokenizer = write_blob(dir.path(), b"{\"vocab\": 42}");
        let header = Header::new(
            vec![chunk],
            None,
            vec![Component {
                name: "model".into(),
                class: ClassRef::new("transformers", "4", "LlamaForCausalLM"),
                config: Config::new(),
                tensors: vec![Tensor {
                    key: "q3.weight".into(),
                    dtype: Dtype::F32,
                    shape: vec![2, 256],
                    body: Body::Encoded {
                        encoding: Encoding {
                            scheme: "ggml.q3_k".into(),
                            params: BTreeMap::from([("block_size".into(), Value::Int(256))]),
                        },
                        parts: vec![Part { role: "blocks".into(), dtype: Dtype::U8, shape: vec![2, 1, 110], chunk: 0, offset: 0, length: 220 }],
                    },
                }],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap()
        .to_cbor()
        .unwrap();
        let object = write_blob(dir.path(), &header);
        let tree = Tree::of("q3_k", object.clone(), &BTreeMap::from([("tokenizer.json".into(), tokenizer.clone())])).unwrap();
        let tree = write_blob(dir.path(), &tree.to_json().unwrap());

        let store = ReadOnlyStore::open(dir.path()).unwrap();
        for refused in [
            store.checkpoint(&object),
            store.at_checkpoint(&tree),
            store.checkpoint_by_digest(&object.sha256),
            store.checkpoint_by_digest(&tree.sha256),
            OpenedCheckpoint::of(&header).unwrap().canonical(),
        ] {
            assert!(refused.unwrap_err().to_string().contains("ggml.q3_k"));
        }
        for (opened, files) in [
            (store.checkpoint_unvalidated(&object), 0),
            (store.at_checkpoint_unvalidated(&tree), 1),
            (store.checkpoint_by_digest_unvalidated(&object.sha256), 0),
            (store.checkpoint_by_digest_unvalidated(&tree.sha256), 1),
            (OpenedCheckpoint::of(&header), 0),
        ] {
            let opened = opened.unwrap();
            assert_eq!(opened.id, object);
            assert_eq!(opened.header.components()[0].name, "model");
            assert_eq!(opened.repo_files.len(), files);
        }
    }
}
