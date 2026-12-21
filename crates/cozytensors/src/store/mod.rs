//! Read-only CAS store and checkpoint reader (`tfs-315`).
//!
//! Zero writes, zero GC, zero locks, zero HTTP, zero async runtime.
//! Reads `<root>/{format, blobs/<aa>/<bb>/<sha256>, refs/<org>/<name>.json}` as well as plain
//! checkpoint folders and complete portable `.cozytensors` files.

pub mod checkpoint;
pub mod file;
pub mod folder;
pub mod records;

pub use checkpoint::{
    component_weights_fingerprint_header, Checkpoint, ObjectFetcher, Selection,
};

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::err::{Code, Refusal};
use crate::format::{self, is_digest, Header, Model, ObjectRef, Tree};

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
            Error::Io { .. } => Code::IO_FAILED,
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
        let meta = match fs::metadata(&path) {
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
        match File::open(&path) {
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
        let file = match File::open(&path) {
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

    /// Read a model ref (`org/name`) from `refs/` without touching or locking disk.
    pub fn get_ref(&self, name: &str) -> Result<Option<Model>> {
        records::read_ref_in(&self.root, name)
    }

    /// List all valid model ref names under `refs/`.
    pub fn list_refs(&self) -> Result<Vec<String>> {
        records::list_refs_in(&self.root)
    }

    /// Parse a commit [`Tree`] document by [`ObjectRef`].
    pub fn tree(&self, tree: &ObjectRef) -> Result<Tree> {
        Ok(Tree::from_json(&self.read_document(tree)?)?)
    }

    /// Open a read-only [`Checkpoint`] by its `.cozytensors` header [`ObjectRef`] without
    /// enforcing Strassen's closed [`crate::ExecLayout::validate_header`] allowlist.
    ///
    /// Intended for consumers with broader scheme support (such as `cozy-llm`, which handles all
    /// `ggml.*` block types and decodable schemes like `mxfp4`, `mxfp8`, `gptq.*`, `awq.*`, and
    /// `bnb.*` and validates per-tensor on load). Strassen weight loaders MUST continue using
    /// [`Self::checkpoint`] / [`Self::open_canonical_checkpoint`].
    pub fn checkpoint_unvalidated(&self, header: &ObjectRef) -> Result<Checkpoint> {
        let parsed = Header::from_cbor(&self.read_document(header)?)?;
        Ok(Checkpoint::from_store(
            self.clone(),
            header.clone(),
            parsed,
            Default::default(),
        ))
    }

    /// Open a read-only [`Checkpoint`] by its `.cozytensors` header [`ObjectRef`], enforcing
    /// canonical [`crate::ExecLayout::validate_header`] fail-closed before returning (`tfs-315`).
    pub fn checkpoint(&self, header: &ObjectRef) -> Result<Checkpoint> {
        let ck = self.checkpoint_unvalidated(header)?;
        ck.validate_canonical()?;
        Ok(ck)
    }

    /// Open a read-only [`Checkpoint`] by header [`ObjectRef`] and strictly enforce
    /// [`crate::ExecLayout::validate_header`] before returning (`tfs-315`, `tfs-316`).
    pub fn open_canonical_checkpoint(&self, header: &ObjectRef) -> Result<Checkpoint> {
        self.checkpoint(header)
    }

    /// Open a read-only [`Checkpoint`] from a commit [`Tree`] [`ObjectRef`] without enforcing
    /// Strassen's closed [`crate::ExecLayout::validate_header`] allowlist (for `cozy-llm` and
    /// other broader-scheme consumers).
    pub fn at_checkpoint_unvalidated(&self, tree: &ObjectRef) -> Result<Checkpoint> {
        let parsed_tree = self.tree(tree)?;
        let (_, header_ref) = parsed_tree.header()?;
        let parsed_header = Header::from_cbor(&self.read_document(header_ref)?)?;
        let repo_files = parsed_tree
            .repo_files()
            .map(|(p, r)| (p.to_owned(), r.clone()))
            .collect();
        Ok(Checkpoint::from_store(
            self.clone(),
            header_ref.clone(),
            parsed_header,
            repo_files,
        ))
    }

    /// Open a read-only [`Checkpoint`] from a commit [`Tree`] [`ObjectRef`], enforcing
    /// canonical [`crate::ExecLayout::validate_header`] fail-closed before returning (`tfs-315`).
    pub fn at_checkpoint(&self, tree: &ObjectRef) -> Result<Checkpoint> {
        let ck = self.at_checkpoint_unvalidated(tree)?;
        ck.validate_canonical()?;
        Ok(ck)
    }

    /// Open a read-only [`Checkpoint`] by 64-hex-char digest (auto-detecting commit tree JSON
    /// vs CBOR `.cozytensors` header) without enforcing Strassen's closed
    /// [`crate::ExecLayout::validate_header`] allowlist (for `cozy-llm` and other broader-scheme
    /// consumers).
    pub fn checkpoint_by_digest_unvalidated(&self, sha256: &str) -> Result<Checkpoint> {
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
        if bytes.first() == Some(&b'{') && Tree::from_json(&bytes).is_ok() {
            let tree_ref = ObjectRef::new(sha256, bytes.len() as u64)?;
            return self.at_checkpoint_unvalidated(&tree_ref);
        }
        let header_ref = ObjectRef::new(sha256, bytes.len() as u64)?;
        let parsed = Header::from_cbor(&bytes)?;
        Ok(Checkpoint::from_store(
            self.clone(),
            header_ref,
            parsed,
            Default::default(),
        ))
    }

    /// Open a read-only [`Checkpoint`] by 64-hex-char digest (auto-detecting commit tree JSON
    /// vs CBOR `.cozytensors` header), enforcing [`crate::ExecLayout::validate_header`] (`tfs-315`).
    pub fn checkpoint_by_digest(&self, sha256: &str) -> Result<Checkpoint> {
        let ck = self.checkpoint_by_digest_unvalidated(sha256)?;
        ck.validate_canonical()?;
        Ok(ck)
    }

    /// Open a read-only in-memory checkpoint view (`header` CBOR + caller-owned small objects
    /// `own`) backed by this store without writing any files or locks and without enforcing
    /// Strassen's closed [`crate::ExecLayout::validate_header`] allowlist (for `cozy-llm`).
    pub fn view_unvalidated(&self, header: &[u8], own: &[Vec<u8>]) -> Result<Checkpoint> {
        let parsed = Header::from_cbor(header)?;
        let own_map: std::collections::BTreeMap<String, std::sync::Arc<[u8]>> = own
            .iter()
            .map(|b| (ObjectRef::of(b).sha256, std::sync::Arc::from(b.as_slice())))
            .collect();
        Ok(Checkpoint::from_memory(
            self.clone(),
            ObjectRef::of(header),
            parsed,
            own_map,
        ))
    }

    /// Open a read-only in-memory checkpoint view (`header` CBOR + caller-owned small objects
    /// `own`) backed by this store without writing any files or locks (`tfs-315`).
    pub fn view(&self, header: &[u8], own: &[Vec<u8>]) -> Result<Checkpoint> {
        let ck = self.view_unvalidated(header, own)?;
        ck.validate_canonical()?;
        Ok(ck)
    }
}
