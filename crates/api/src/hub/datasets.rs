//! TensorHub Datasets client types, `cozy.dataset.tree/1` codec & validation, local dataset CAS,
//! hardlink/copy materializer, and parallel push/pull helpers matching `tensorhub#1701` 1:1.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest as _, Sha256};
use tokio::sync::Semaphore;

use crate::hub::{Client, Error};

/// Canonical format tag for immutable dataset file trees stored in `dataset_cas`.
pub const DATASET_TREE_FORMAT: &str = "cozy.dataset.tree/1";

/// Maximum UTF-8 byte length of a relative path inside `cozy.dataset.tree/1` (matches `datasetdoc`).
const MAX_DATASET_PATH_BYTES: usize = 1024;

/// Default parallel transfer concurrency for dataset blob upload/download.
pub const DEFAULT_CONCURRENCY: usize = 8;

/// Maximum `have` digests sent in a single `POST /v1/datasets/grants` request (~2.4 MiB JSON,
/// safely under TensorHub's 4 MiB grant request body cap).
pub const MAX_GRANT_HAVE_DIGESTS: usize = 32_000;

fn null_is_empty<'de, D: Deserializer<'de>, T: Default + Deserialize<'de>>(
    d: D,
) -> Result<T, D::Error> {
    Option::<T>::deserialize(d).map(Option::unwrap_or_default)
}

/// Validates a 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Strips an optional `sha256:` prefix and normalizes a 64-hex digest to lowercase.
pub fn normalize_sha256(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    if !is_hex64(&hex_part) {
        return Err(format!("{raw:?} is not a 64-character SHA-256 hex digest"));
    }
    Ok(hex_part)
}

/// Strictly validates a clean relative dataset file path (1:1 with `tensorhub` `datasetdoc.ValidPath`).
///
/// Rejects empty paths, paths > 1024 bytes, leading/trailing/consecutive `/`, `.` or `..`
/// segments, backslashes, NUL bytes, ASCII control chars, and Windows drive prefixes (`C:`).
pub fn validate_dataset_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err("dataset file path must not be empty".into());
    }
    if path.len() > MAX_DATASET_PATH_BYTES {
        return Err(format!("dataset file path exceeds {MAX_DATASET_PATH_BYTES} bytes"));
    }
    if path.starts_with('/') || path.ends_with('/') {
        return Err(format!("dataset file path {path:?} must be relative without leading/trailing '/'"));
    }
    if path.contains('\\') || path.contains('\0') {
        return Err(format!("dataset file path {path:?} contains invalid separator or NUL"));
    }
    if path.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!("dataset file path {path:?} contains ASCII control characters"));
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return Err(format!("dataset file path {path:?} must not use a drive prefix"));
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!("dataset file path {path:?} contains illegal segment {seg:?}"));
        }
    }
    Ok(())
}

/// Matches a relative file path against TensorHub `paths` filters (1:1 with `grants.go:matchesPaths`).
///
/// A filter ending in `/` matches a directory prefix; otherwise it matches an exact file path.
pub fn matches_path_filters(file_path: &str, filters: &[String]) -> bool {
    if filters.is_empty() {
        return true;
    }
    for f in filters {
        if f.ends_with('/') {
            if file_path.starts_with(f.as_str()) {
                return true;
            }
        } else if file_path == f.as_str() {
            return true;
        }
    }
    false
}

/// Validates a path filter for `POST /v1/datasets/grants` (1:1 with `grants.go:validPathFilter`).
pub fn validate_path_filter(filter: &str) -> Result<(), String> {
    if filter.is_empty() {
        return Err("path filter must not be empty".into());
    }
    if let Some(prefix) = filter.strip_suffix('/') {
        validate_dataset_path(prefix)
    } else {
        validate_dataset_path(filter)
    }
}

/// Best-effort IANA media type inferred from a dataset file's extension.
pub fn guess_media_type(path: &str) -> Option<&'static str> {
    let ext = Path::new(path).extension()?.to_str()?.to_ascii_lowercase();
    Some(match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        "svg" => "image/svg+xml",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "mp3" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "json" => "application/json",
        "jsonl" | "ndjson" => "application/x-ndjson",
        "parquet" => "application/vnd.apache.parquet",
        "csv" => "text/csv",
        "tsv" => "text/tab-separated-values",
        "txt" => "text/plain",
        "md" => "text/markdown",
        "yaml" | "yml" => "application/yaml",
        "toml" => "application/toml",
        "tar" => "application/x-tar",
        "gz" => "application/gzip",
        "zip" => "application/zip",
        "safetensors" | "bin" | "pt" | "npy" | "npz" => "application/octet-stream",
        _ => return None,
    })
}

/// One file entry inside a `cozy.dataset.tree/1` snapshot document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetTreeFile {
    pub sha256: String,
    pub length: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
}

/// Optional upstream provenance recorded on a `cozy.dataset.tree/1` snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetSource {
    pub uri: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
}

/// Immutable dataset snapshot tree (`cozy.dataset.tree/1`) stored as a CAS blob in `dataset_cas`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetTree {
    pub format: String,
    pub files: BTreeMap<String, DatasetTreeFile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<DatasetSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splits: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
}

impl DatasetTree {
    /// Constructs a new `cozy.dataset.tree/1` tree document.
    pub fn new(files: BTreeMap<String, DatasetTreeFile>) -> Self {
        Self {
            format: DATASET_TREE_FORMAT.to_owned(),
            files,
            source: None,
            splits: None,
            metadata: None,
        }
    }

    /// Validates format, every path (no traversal, no file/dir prefix collision), every entry's
    /// digest & length, and optional source provenance.
    pub fn validate(&self) -> Result<(), String> {
        if self.format != DATASET_TREE_FORMAT {
            return Err(format!(
                "unsupported dataset tree format {:?} (expected {DATASET_TREE_FORMAT:?})",
                self.format
            ));
        }
        if self.files.is_empty() {
            return Err("dataset tree must contain at least one file".into());
        }
        for (path, entry) in &self.files {
            validate_dataset_path(path)?;
            // Check every ancestor directory prefix so non-adjacent collisions
            // (e.g. "a", "a-b", "a/b" or "a", "a.txt", "a/b") are caught reliably.
            for (idx, _) in path.match_indices('/') {
                let ancestor = &path[..idx];
                if self.files.contains_key(ancestor) {
                    return Err(format!(
                        "dataset path {path:?} conflicts with parent file {ancestor:?}"
                    ));
                }
            }
            if !is_hex64(&entry.sha256) {
                return Err(format!(
                    "file {path:?} has invalid sha256 {:?}",
                    entry.sha256
                ));
            }
            if entry.length < 0 {
                return Err(format!("file {path:?} has negative length {}", entry.length));
            }
        }
        if let Some(src) = &self.source {
            if src.uri.trim().is_empty() {
                return Err("dataset source.uri must not be empty".into());
            }
        }
        Ok(())
    }

    /// Strictly parses and validates a `cozy.dataset.tree/1` JSON document.
    pub fn parse_and_validate(bytes: &[u8]) -> Result<Self, String> {
        let tree: Self =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid dataset tree JSON: {e}"))?;
        tree.validate()?;
        Ok(tree)
    }

    /// Validates and serializes the tree in canonical deterministic JSON form (sorted file keys).
    pub fn encode_canonical(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|e| format!("failed to encode dataset tree: {e}"))
    }

    /// Validates, encodes canonically, and returns `(sha256_hex, json_bytes)`.
    pub fn digest_and_bytes(&self) -> Result<(String, Vec<u8>), String> {
        let bytes = self.encode_canonical()?;
        let sha256 = hex::encode(Sha256::digest(&bytes));
        Ok((sha256, bytes))
    }

    /// Total byte length summed across all files in the tree.
    pub fn total_bytes(&self) -> u64 {
        self.files.values().map(|f| f.length.max(0) as u64).sum()
    }
}

/// Content-addressed object reference (`{sha256, length}`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetObjectRef {
    pub sha256: String,
    pub length: i64,
}

impl DatasetObjectRef {
    /// Canonical `sha256:<64 hex>` identifier.
    pub fn id(&self) -> String {
        format!("sha256:{}", self.sha256)
    }
}

/// Summary row for a dataset in `GET /v1/datasets` or `GET /v1/datasets/{org}/{name}`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetSummary {
    pub org: String,
    pub name: String,
    pub created_at: String,
    pub description: String,
    pub license: String,
    pub private: bool,
    #[serde(deserialize_with = "null_is_empty")]
    pub tags: Vec<String>,
    pub releases: i64,
    pub snapshots: i64,
}

/// Search metadata returned by `GET /v1/datasets`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetSearchMeta {
    pub total: i64,
    pub limit: i64,
    pub capped: bool,
}

/// Response body of `GET /v1/datasets`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetSearch {
    #[serde(deserialize_with = "null_is_empty")]
    pub datasets: Vec<DatasetSummary>,
    pub search: DatasetSearchMeta,
}

/// Dataset release view returned by `GET /v1/datasets/{org}/{name}` and `PUT .../releases/{release}`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetRelease {
    pub version: String,
    pub visibility: String,
    pub snapshot: DatasetObjectRef,
    pub file_count: i64,
    pub total_bytes: i64,
    pub created_at: String,
    #[serde(deserialize_with = "null_is_empty")]
    pub warnings: Vec<String>,
}

/// Dataset snapshot view returned by `GET /v1/datasets/{org}/{name}` and `POST .../snapshots`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetSnapshot {
    pub id: String,
    pub length: i64,
    pub file_count: i64,
    pub total_bytes: i64,
    pub source: Option<serde_json::Value>,
    pub splits: Option<serde_json::Value>,
    pub metadata: Option<serde_json::Value>,
    #[serde(deserialize_with = "null_is_empty")]
    pub releases: Vec<String>,
    pub created_at: String,
}

/// Full dataset card returned by `GET /v1/datasets/{org}/{name}`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetCard {
    pub dataset: DatasetSummary,
    #[serde(deserialize_with = "null_is_empty")]
    pub releases: Vec<DatasetRelease>,
    #[serde(deserialize_with = "null_is_empty")]
    pub snapshots: Vec<DatasetSnapshot>,
}

/// Request body for `PATCH /v1/datasets/{org}/{name}`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct DatasetUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub add_tags: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub remove_tags: Vec<String>,
}

impl DatasetUpdate {
    /// True if no fields are set.
    pub fn is_empty(&self) -> bool {
        self.description.is_none()
            && self.license.is_none()
            && self.tags.is_none()
            && self.add_tags.is_empty()
            && self.remove_tags.is_empty()
    }
}

/// Response body of `PATCH /v1/datasets/{org}/{name}`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetAnswer {
    pub dataset: DatasetSummary,
    #[serde(deserialize_with = "null_is_empty")]
    pub warnings: Vec<String>,
}

/// Response body of `DELETE /v1/datasets/{org}/{name}`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetDeleted {
    pub dataset: String,
}

/// Response body of `POST /v1/datasets/{org}/{name}/unpublish` and `.../releases/{release}/unpublish`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetUnpublished {
    pub dataset: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    pub unpublished: bool,
}

/// One requested target in `POST /v1/datasets/grants`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetGrantWant {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<String>,
}

/// Request body for `POST /v1/datasets/grants`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct DatasetGrantsRequest {
    pub want: Vec<DatasetGrantWant>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub have: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
}

/// One granted content-addressed object in `POST /v1/datasets/grants`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetGrantObject {
    pub digest: String,
    pub size: i64,
    pub kind: String,
    pub url: String,
}

/// Resolved target metadata on page 0 of `POST /v1/datasets/grants`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetGrantResolved {
    pub want: usize,
    pub dataset: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    pub snapshot: DatasetObjectRef,
}

/// Per-want refusal returned in `POST /v1/datasets/grants`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetGrantRefusal {
    pub want: usize,
    pub reason: String,
    pub detail: String,
}

/// Response body of `POST /v1/datasets/grants`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DatasetGrantsResponse {
    pub expires_at: String,
    pub max_objects: i64,
    #[serde(deserialize_with = "null_is_empty")]
    pub objects: Vec<DatasetGrantObject>,
    #[serde(deserialize_with = "null_is_empty")]
    pub resolved: Vec<DatasetGrantResolved>,
    #[serde(deserialize_with = "null_is_empty")]
    pub refused: Vec<DatasetGrantRefusal>,
    pub next: Option<String>,
}

/// Target selector on a dataset reference (`<org>/<name>[@<release|sha256:...>]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DatasetTarget {
    Latest,
    Release(String),
    Snapshot(String),
}

/// Parsed dataset reference `<org>/<name>[@<release|sha256:hex>]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetRef {
    pub org: String,
    pub name: String,
    pub target: DatasetTarget,
}

impl DatasetRef {
    /// Parses `<org>/<name>[@<release|sha256:<64 hex>>]`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let (base, rev) = match trimmed.split_once('@') {
            Some((b, r)) => (b, Some(r)),
            None => (trimmed, None),
        };
        let (org, name) = parse_org_name(base)?;
        let target = match rev {
            None => DatasetTarget::Latest,
            Some(r) if r.is_empty() => {
                return Err(format!("dataset reference {raw:?} has an empty revision after '@'"));
            }
            Some(r)
                if r.starts_with("sha256:") || r.starts_with("SHA256:") =>
            {
                let hex = normalize_sha256(r)?;
                DatasetTarget::Snapshot(format!("sha256:{hex}"))
            }
            Some(r) => DatasetTarget::Release(r.to_owned()),
        };
        Ok(Self { org, name, target })
    }

    /// Canonical `org/name` string.
    pub fn dataset_id(&self) -> String {
        format!("{}/{}", self.org, self.name)
    }

    /// Converts this reference into a `DatasetGrantWant` for `POST /v1/datasets/grants`.
    pub fn to_grant_want(&self, paths: Vec<String>) -> DatasetGrantWant {
        match &self.target {
            DatasetTarget::Latest => DatasetGrantWant {
                dataset: Some(self.dataset_id()),
                release: None,
                snapshot: None,
                paths,
            },
            DatasetTarget::Release(rel) => DatasetGrantWant {
                dataset: Some(self.dataset_id()),
                release: Some(rel.clone()),
                snapshot: None,
                paths,
            },
            DatasetTarget::Snapshot(snap) => DatasetGrantWant {
                dataset: Some(self.dataset_id()),
                release: None,
                snapshot: Some(snap.clone()),
                paths,
            },
        }
    }
}

/// Parses a plain `<org>/<name>` dataset identifier without revision suffix.
pub fn parse_org_name(raw: &str) -> Result<(String, String), String> {
    let trimmed = raw.trim();
    let Some((org, name)) = trimmed.split_once('/') else {
        return Err(format!("invalid dataset {raw:?}: expected <org>/<name>"));
    };
    if name.contains('/') || org.is_empty() || name.is_empty() {
        return Err(format!("invalid dataset {raw:?}: expected <org>/<name>"));
    }
    for part in [org, name] {
        if part == "."
            || part == ".."
            || part.contains(['@', '\\', '\0'])
            || part.bytes().any(|b| b <= 0x20 || b == 0x7f)
        {
            return Err(format!("invalid dataset {raw:?}: illegal segment {part:?}"));
        }
    }
    Ok((org.to_owned(), name.to_owned()))
}

// ---------------------------------------------------------------- local dataset CAS & materializer

/// Summary of a tree materialization.
#[derive(Debug, Clone, Default, Serialize)]
pub struct MaterializeSummary {
    pub files_written: usize,
    pub total_bytes: u64,
    pub copied: usize,
}

/// Content-addressed local dataset blob cache under `<cache_dir>/datasets/blobs/<aa>/<bb>/<sha>`.
#[derive(Debug, Clone)]
pub struct LocalDatasetCas {
    cache_dir: PathBuf,
}

impl LocalDatasetCas {
    /// Creates a local dataset CAS rooted at `cache_dir`.
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
        }
    }

    /// Default per-user dataset cache directory (`platform::paths::cache()`).
    pub fn default_cache() -> Self {
        let root = platform::paths::cache()
            .unwrap_or_else(|| std::env::temp_dir().join("cozy-cache"));
        Self::new(root)
    }

    /// Root cache directory.
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Blob storage directory (`<cache_dir>/datasets/blobs`).
    pub fn blobs_dir(&self) -> PathBuf {
        self.cache_dir.join("datasets").join("blobs")
    }

    /// Default materialized snapshot directory (`<cache_dir>/datasets/<org>/<name>/<snapshot_sha>`).
    pub fn snapshot_dir(&self, org: &str, name: &str, snapshot_sha: &str) -> Result<PathBuf, String> {
        let (org, name) = parse_org_name(&format!("{org}/{name}"))?;
        let sha = normalize_sha256(snapshot_sha)?;
        Ok(self.cache_dir.join("datasets").join(org).join(name).join(sha))
    }

    /// Path of a blob `<cache_dir>/datasets/blobs/<aa>/<bb>/<sha>`.
    pub fn blob_path(&self, sha256: &str) -> Result<PathBuf, String> {
        let sha = normalize_sha256(sha256)?;
        Ok(self.blobs_dir().join(&sha[..2]).join(&sha[2..4]).join(&sha))
    }

    /// Returns `true` if the blob is present in the local CAS.
    pub fn has_blob(&self, sha256: &str) -> bool {
        self.blob_path(sha256).is_ok_and(|p| p.is_file())
    }

    /// Enumerates all locally cached blob digests as `sha256:<64 hex>`.
    pub fn list_have_digests(&self) -> std::io::Result<Vec<String>> {
        let root = self.blobs_dir();
        if !root.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for aa in fs::read_dir(&root)? {
            let aa = aa?;
            if !aa.file_type()?.is_dir() {
                continue;
            }
            for bb in fs::read_dir(aa.path())? {
                let bb = bb?;
                if !bb.file_type()?.is_dir() {
                    continue;
                }
                for entry in fs::read_dir(bb.path())? {
                    let entry = entry?;
                    if !entry.file_type()?.is_file() {
                        continue;
                    }
                    if let Some(name) = entry.file_name().to_str() {
                        if is_hex64(name) {
                            out.push(format!("sha256:{name}"));
                        }
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Verifies `data` matches `expected_sha256` and stores it atomically in the local CAS.
    pub fn put_verified_bytes(&self, expected_sha256: &str, data: &[u8]) -> Result<PathBuf, String> {
        let expected = normalize_sha256(expected_sha256)?;
        let actual = hex::encode(Sha256::digest(data));
        if actual != expected {
            return Err(format!(
                "dataset blob SHA-256 mismatch: expected {expected}, got {actual}"
            ));
        }
        let dest = self.blob_path(&expected)?;
        if dest.is_file() {
            return Ok(dest);
        }
        let parent = dest.parent().ok_or_else(|| "blob path has no parent".to_owned())?;
        fs::create_dir_all(parent).map_err(|e| format!("create CAS dir {}: {e}", parent.display()))?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)
            .map_err(|e| format!("create CAS temp file: {e}"))?;
        tmp.write_all(data)
            .map_err(|e| format!("write CAS temp file: {e}"))?;
        tmp.as_file()
            .sync_all()
            .map_err(|e| format!("sync CAS temp file: {e}"))?;
        match tmp.persist_noclobber(&dest) {
            Ok(_) => Ok(dest),
            Err(e) if dest.is_file() => {
                drop(e);
                Ok(dest)
            }
            Err(e) => Err(format!("persist CAS blob {}: {}", dest.display(), e.error)),
        }
    }

    /// Reads and strictly validates a `cozy.dataset.tree/1` blob from local CAS (verifying its SHA-256).
    pub fn read_tree(&self, snapshot_sha256: &str) -> Result<DatasetTree, String> {
        let expected = normalize_sha256(snapshot_sha256)?;
        let path = self.blob_path(&expected)?;
        let bytes = fs::read(&path)
            .map_err(|e| format!("read cached dataset tree {}: {e}", path.display()))?;
        let actual = hex::encode(Sha256::digest(&bytes));
        if actual != expected {
            return Err(format!(
                "cached dataset tree {} is corrupt: expected {expected}, got {actual}",
                path.display()
            ));
        }
        DatasetTree::parse_and_validate(&bytes)
    }

    /// Materializes files from `tree` (optionally filtered by `path_filters`) into `dest_dir`.
    ///
    /// Always copies bytes out of the local CAS (`std::fs::copy`, which uses CoW reflinks
    /// automatically where supported) so a pulled file never shares a writable hard-link with the
    /// shared cache (cl-1366). Rejects any invalid or path-traversal entry before touching the
    /// filesystem, walks and creates subdirectories component-by-component (Windows `\\?\`-safe),
    /// and refuses any symlink ancestor directory or symlink/non-file target collision.
    pub fn materialize_tree(
        &self,
        tree: &DatasetTree,
        dest_dir: &Path,
        path_filters: &[String],
    ) -> Result<MaterializeSummary, String> {
        tree.validate()?;
        if let Ok(meta) = fs::symlink_metadata(dest_dir) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing to materialize into symlink destination {}",
                    dest_dir.display()
                ));
            }
            if !meta.is_dir() {
                return Err(format!(
                    "destination {} exists and is not a directory",
                    dest_dir.display()
                ));
            }
        } else {
            fs::create_dir_all(dest_dir)
                .map_err(|e| format!("create destination {}: {e}", dest_dir.display()))?;
        }

        let mut summary = MaterializeSummary::default();
        for (rel_path, entry) in &tree.files {
            if !matches_path_filters(rel_path, path_filters) {
                continue;
            }
            // Re-check path safety defensively before touching dest_dir.
            validate_dataset_path(rel_path)?;
            let blob_path = self.blob_path(&entry.sha256)?;
            if !blob_path.is_file() {
                return Err(format!(
                    "missing blob sha256:{} for dataset file {rel_path:?}",
                    entry.sha256
                ));
            }
            // Walk and create each ancestor component individually so pre-existing symlink
            // directories cannot redirect writes outside dest_dir and Windows verbatim paths
            // receive native path separators.
            let segments: Vec<&str> = rel_path.split('/').collect();
            let (file_name, parent_segs) = segments
                .split_last()
                .ok_or_else(|| format!("empty dataset path {rel_path:?}"))?;
            let mut cursor = dest_dir.to_path_buf();
            for seg in parent_segs {
                cursor.push(seg);
                match fs::symlink_metadata(&cursor) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            return Err(format!(
                                "refusing to traverse symlink directory {} while materializing {rel_path:?}",
                                cursor.display()
                            ));
                        }
                        if !meta.is_dir() {
                            return Err(format!(
                                "expected directory at {} while materializing {rel_path:?}",
                                cursor.display()
                            ));
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        fs::create_dir(&cursor).map_err(|e| {
                            format!("create directory {}: {e}", cursor.display())
                        })?;
                    }
                    Err(e) => {
                        return Err(format!("stat {}: {e}", cursor.display()));
                    }
                }
            }
            let target = cursor.join(file_name);
            // Refuse symlink or non-file collisions; remove any existing regular file before copying
            // fresh bytes from the CAS.
            match fs::symlink_metadata(&target) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "refusing to overwrite symlink at {}",
                            target.display()
                        ));
                    }
                    if !meta.is_file() {
                        return Err(format!(
                            "refusing to overwrite non-file at {}",
                            target.display()
                        ));
                    }
                    fs::remove_file(&target)
                        .map_err(|e| format!("replace existing file {}: {e}", target.display()))?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(format!("stat {}: {e}", target.display()));
                }
            }
            fs::copy(&blob_path, &target).map_err(|e| {
                format!(
                    "copy CAS blob {} -> {}: {e}",
                    blob_path.display(),
                    target.display()
                )
            })?;
            summary.copied += 1;
            summary.files_written += 1;
            summary.total_bytes += entry.length.max(0) as u64;
        }
        Ok(summary)
    }
}

// ---------------------------------------------------------------- shared pull & push orchestration

/// What's told of a dataset's bytes while its files come or go.
#[derive(Clone, Copy, Debug)]
pub enum Stretch {
    /// So many more have to move.
    Due(u64),
    /// So many more have moved.
    Moved(u64),
}

pub type Told = Arc<dyn Fn(Stretch) + Send + Sync>;

/// For a caller who shows nobody how far it is.
pub fn untold() -> Told {
    Arc::new(|_| ())
}

/// Options controlling `pull_dataset`.
#[derive(Debug, Clone)]
pub struct PullOptions {
    pub paths: Vec<String>,
    pub concurrency: usize,
}

impl Default for PullOptions {
    fn default() -> Self {
        Self {
            paths: Vec::new(),
            concurrency: DEFAULT_CONCURRENCY,
        }
    }
}

/// Structured outcome of pulling and materializing a dataset snapshot.
#[derive(Debug, Clone, Serialize)]
pub struct PullResult {
    pub dataset: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<String>,
    pub snapshot: String,
    pub snapshot_sha256: String,
    pub materialized_dir: PathBuf,
    pub total_files: usize,
    pub total_bytes: u64,
    pub downloaded_objects: usize,
    pub downloaded_bytes: u64,
    pub cached_objects: usize,
    pub copied: usize,
}

/// Pulls `target` from TensorHub via `POST /v1/datasets/grants` (with `have` deduplication,
/// pagination, parallel R2 download, and streaming SHA-256 verification) into `cas`, then
/// materializes the snapshot into `dest_dir` (or `<cache>/datasets/<org>/<name>/<snapshot>` when
/// `dest_dir` is `None`).
pub async fn pull_dataset(
    client: &Client,
    cas: &LocalDatasetCas,
    target: &DatasetRef,
    dest_dir: Option<&Path>,
    opts: &PullOptions,
    told: &Told,
) -> Result<PullResult, Error> {
    for f in &opts.paths {
        validate_path_filter(f).map_err(Error::Answer)?;
    }
    let mut have = cas
        .list_have_digests()
        .map_err(|e| Error::Call(format!("scan local dataset cache: {e}")))?;
    have.truncate(MAX_GRANT_HAVE_DIGESTS);

    let (resolved, objects) = collect_grant_pages(client, target, &opts.paths, &have).await?;
    let (dataset_id, release, snapshot_sha) = match resolved {
        Some(r) => (
            r.dataset,
            r.release,
            normalize_sha256(&r.snapshot.sha256).map_err(Error::Answer)?,
        ),
        None => match &target.target {
            DatasetTarget::Snapshot(s) => (
                target.dataset_id(),
                None,
                normalize_sha256(s).map_err(Error::Answer)?,
            ),
            _ => {
                return Err(Error::Answer(format!(
                    "Hub returned no resolved snapshot for {}",
                    target.dataset_id()
                )));
            }
        },
    };

    let (mut downloaded_objects, mut downloaded_bytes) =
        download_grant_objects(client, cas, &objects, opts.concurrency, told).await?;

    let tree = cas.read_tree(&snapshot_sha).map_err(Error::Answer)?;

    // Defensive pass: if the local CAS already held the tree blob (e.g. from an earlier interrupted
    // or partial `--path` pull), TensorHub's grant endpoint skips emitting objects when `have`
    // contains the root tree digest and `paths` is empty. Verify every selected file is resident;
    // if any is missing, re-request grants omitting the root tree digest from `have`.
    let mut missing_any = false;
    let mut selected_files = 0usize;
    let mut selected_unique_digests = BTreeSet::new();
    for (rel_path, entry) in &tree.files {
        if !matches_path_filters(rel_path, &opts.paths) {
            continue;
        }
        selected_files += 1;
        selected_unique_digests.insert(entry.sha256.clone());
        if !cas.has_blob(&entry.sha256) {
            missing_any = true;
        }
    }
    if missing_any {
        // Pin retry to the exact resolved snapshot so a concurrent publish on `Latest` cannot
        // switch snapshots mid-pull, and restrict `have` to only resident file digests referenced
        // by this tree (omitting the root tree digest and capped under the 4 MiB grant body cap).
        let pinned_target = DatasetRef {
            org: target.org.clone(),
            name: target.name.clone(),
            target: DatasetTarget::Snapshot(format!("sha256:{snapshot_sha}")),
        };
        let mut file_have: Vec<String> = selected_unique_digests
            .iter()
            .filter(|sha| *sha != &snapshot_sha && cas.has_blob(sha))
            .map(|sha| format!("sha256:{sha}"))
            .collect();
        file_have.truncate(MAX_GRANT_HAVE_DIGESTS);
        let (_, missing_objects) =
            collect_grant_pages(client, &pinned_target, &opts.paths, &file_have).await?;
        let (extra_objs, extra_bytes) =
            download_grant_objects(client, cas, &missing_objects, opts.concurrency, told).await?;
        downloaded_objects += extra_objs;
        downloaded_bytes += extra_bytes;
    }

    let target_dir = match dest_dir {
        Some(dir) => dir.to_path_buf(),
        None => cas
            .snapshot_dir(&target.org, &target.name, &snapshot_sha)
            .map_err(Error::Answer)?,
    };

    let mat = cas
        .materialize_tree(&tree, &target_dir, &opts.paths)
        .map_err(Error::Answer)?;

    // Total unique objects in selection (files + tree) minus freshly downloaded objects.
    let total_unique_objects = selected_unique_digests.len() + 1;
    let cached_objects = total_unique_objects.saturating_sub(downloaded_objects);

    Ok(PullResult {
        dataset: dataset_id,
        release,
        snapshot: format!("sha256:{snapshot_sha}"),
        snapshot_sha256: snapshot_sha,
        materialized_dir: target_dir,
        total_files: selected_files,
        total_bytes: mat.total_bytes,
        downloaded_objects,
        downloaded_bytes,
        cached_objects,
        copied: mat.copied,
    })
}

async fn collect_grant_pages(
    client: &Client,
    target: &DatasetRef,
    paths: &[String],
    have: &[String],
) -> Result<(Option<DatasetGrantResolved>, Vec<DatasetGrantObject>), Error> {
    let mut cursor: Option<String> = None;
    let mut resolved: Option<DatasetGrantResolved> = None;
    let mut all_objects = Vec::new();
    let mut seen_digests = BTreeSet::new();

    loop {
        let req = DatasetGrantsRequest {
            want: vec![target.to_grant_want(paths.to_vec())],
            have: have.to_vec(),
            cursor: cursor.clone(),
        };
        let resp = client.dataset_grants(&req).await?;
        // Check refusals on EVERY page (not only page 0).
        if let Some(refusal) = resp.refused.first() {
            return Err(Error::Hub {
                status: 404,
                code: format!("dataset.grant_{}", refusal.reason),
                message: if refusal.detail.is_empty() {
                    format!("dataset grant refused ({})", refusal.reason)
                } else {
                    refusal.detail.clone()
                },
                remedy: "check the dataset name, revision, and access permissions".into(),
                retry_after_s: None,
                metadata: None,
            });
        }
        if cursor.is_none() {
            resolved = resp.resolved.into_iter().next();
        }
        for obj in resp.objects {
            if seen_digests.insert(obj.digest.clone()) {
                all_objects.push(obj);
            }
        }
        match resp.next {
            Some(next) if !next.is_empty() => cursor = Some(next),
            _ => break,
        }
    }

    Ok((resolved, all_objects))
}

async fn download_grant_objects(
    client: &Client,
    cas: &LocalDatasetCas,
    objects: &[DatasetGrantObject],
    concurrency: usize,
    told: &Told,
) -> Result<(usize, u64), Error> {
    if objects.is_empty() {
        return Ok((0, 0));
    }
    let lacks = |object: &&DatasetGrantObject| normalize_sha256(&object.digest).is_ok_and(|sha| !cas.has_blob(&sha));
    told(Stretch::Due(objects.iter().filter(lacks).map(|object| object.size.max(0) as u64).sum()));
    let sem = Arc::new(Semaphore::new(concurrency.clamp(1, 32)));
    let http = client.bulk_http().clone();
    let mut set = tokio::task::JoinSet::new();
    let mut count = 0usize;
    let mut total_bytes = 0u64;

    for obj in objects {
        while let Some(joined) = set.try_join_next() {
            let n = joined.map_err(|e| Error::Call(format!("download task failed: {e}")))??;
            count += 1;
            total_bytes += n;
        }
        let sha = normalize_sha256(&obj.digest).map_err(Error::Answer)?;
        if cas.has_blob(&sha) {
            continue;
        }
        let permit = sem
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| Error::Call(e.to_string()))?;
        let http = http.clone();
        let cas = cas.clone();
        let url = obj.url.clone();
        let expected_size = obj.size;
        let told = told.clone();
        set.spawn(async move {
            let _permit = permit;
            let bytes = download_blob_to_cas(&http, &cas, &url, &sha, expected_size, &told).await?;
            Ok::<u64, Error>(bytes)
        });
    }

    while let Some(joined) = set.join_next().await {
        let n = joined.map_err(|e| Error::Call(format!("download task failed: {e}")))??;
        count += 1;
        total_bytes += n;
    }
    Ok((count, total_bytes))
}

/// Streams a presigned GET URL directly into the local CAS while computing & verifying SHA-256.
///
/// Never sends Hub credentials (presigned object URLs carry their own signature).
async fn download_blob_to_cas(
    http: &reqwest::Client,
    cas: &LocalDatasetCas,
    url: &str,
    expected_sha: &str,
    expected_size: i64,
    told: &Told,
) -> Result<u64, Error> {
    let dest = cas.blob_path(expected_sha).map_err(Error::Answer)?;
    if dest.is_file() {
        let len = fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
        return Ok(len);
    }
    let parent = dest
        .parent()
        .ok_or_else(|| Error::Answer("blob path has no parent".into()))?;
    fs::create_dir_all(parent)
        .map_err(|e| Error::Call(format!("create CAS dir {}: {e}", parent.display())))?;

    let mut resp = http.get(url).send().await.map_err(|e| Error::unanswered(&e))?;
    if !resp.status().is_success() {
        return Err(Error::refused(resp).await);
    }

    let mut tmp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| Error::Call(format!("create CAS temp file: {e}")))?;
    let mut hasher = Sha256::new();
    let mut written = 0u64;

    while let Some(chunk) = resp.chunk().await.map_err(|e| Error::unanswered(&e))? {
        tmp.write_all(&chunk)
            .map_err(|e| Error::Call(format!("write CAS temp file: {e}")))?;
        hasher.update(&chunk);
        written += chunk.len() as u64;
        told(Stretch::Moved(chunk.len() as u64));
    }
    tmp.as_file()
        .sync_all()
        .map_err(|e| Error::Call(format!("sync CAS temp file: {e}")))?;

    if expected_size >= 0 && written != expected_size as u64 {
        return Err(Error::Answer(format!(
            "dataset blob sha256:{expected_sha} length mismatch: expected {expected_size} B, got {written} B"
        )));
    }
    let actual_sha = hex::encode(hasher.finalize());
    if actual_sha != expected_sha {
        return Err(Error::Answer(format!(
            "dataset blob SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )));
    }

    match tmp.persist_noclobber(&dest) {
        Ok(_) => Ok(written),
        Err(e) if dest.is_file() => {
            drop(e);
            Ok(written)
        }
        Err(e) => Err(Error::Call(format!(
            "persist CAS blob {}: {}",
            dest.display(),
            e.error
        ))),
    }
}

/// Options controlling `push_directory`.
#[derive(Debug, Clone, Default)]
pub struct PushOptions {
    pub publish: Option<String>,
    pub description: Option<String>,
    pub license: Option<String>,
    pub tags: Vec<String>,
    pub source: Option<DatasetSource>,
    pub concurrency: usize,
}

/// Structured outcome of pushing a local directory to TensorHub Datasets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PushResult {
    pub dataset: String,
    pub snapshot: DatasetSnapshot,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<DatasetRelease>,
    pub file_count: usize,
    pub total_bytes: u64,
    pub uploaded_blobs: usize,
    pub deduplicated_blobs: usize,
}

/// Scans `local_dir`, hashes files, deduplicates and uploads missing blobs in parallel to
/// `dataset_cas`, uploads `cozy.dataset.tree/1`, commits the snapshot, optionally updates dataset
/// metadata, and optionally publishes a release.
pub async fn push_directory(
    client: &Client,
    local_dir: &Path,
    org: &str,
    name: &str,
    opts: &PushOptions,
) -> Result<PushResult, Error> {
    let (org, name) = parse_org_name(&format!("{org}/{name}")).map_err(Error::Answer)?;
    let scanned = scan_local_directory(local_dir).map_err(Error::Answer)?;
    if scanned.is_empty() {
        return Err(Error::Answer(format!(
            "directory {} contains no files to push",
            local_dir.display()
        )));
    }

    let concurrency = if opts.concurrency == 0 {
        DEFAULT_CONCURRENCY
    } else {
        opts.concurrency.clamp(1, 32)
    };

    // Deduplicate unique blobs to upload (multiple paths may share identical bytes).
    let mut unique_blobs: BTreeMap<String, (u64, PathBuf)> = BTreeMap::new();
    let mut files = BTreeMap::new();
    let mut total_bytes = 0u64;
    for item in &scanned {
        unique_blobs
            .entry(item.sha256.clone())
            .or_insert_with(|| (item.length, item.abs_path.clone()));
        total_bytes += item.length;
        files.insert(
            item.rel_path.clone(),
            DatasetTreeFile {
                sha256: item.sha256.clone(),
                length: item.length as i64,
                media_type: guess_media_type(&item.rel_path).map(str::to_owned),
            },
        );
    }

    let sem = Arc::new(Semaphore::new(concurrency));
    let mut set = tokio::task::JoinSet::new();
    let mut uploaded_blobs = 0usize;
    let mut deduplicated_blobs = 0usize;
    for (sha, (length, path)) in unique_blobs {
        while let Some(joined) = set.try_join_next() {
            let uploaded = joined.map_err(|e| Error::Call(format!("upload task failed: {e}")))??;
            if uploaded {
                uploaded_blobs += 1;
            } else {
                deduplicated_blobs += 1;
            }
        }
        let permit = sem
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| Error::Call(e.to_string()))?;
        let client = client.clone();
        set.spawn(async move {
            let _permit = permit;
            client.upload_dataset_blob_file(&sha, length, &path, &untold()).await
        });
    }

    while let Some(joined) = set.join_next().await {
        let uploaded = joined.map_err(|e| Error::Call(format!("upload task failed: {e}")))??;
        if uploaded {
            uploaded_blobs += 1;
        } else {
            deduplicated_blobs += 1;
        }
    }

    let mut tree = DatasetTree::new(files);
    tree.source = opts.source.clone();
    let (tree_sha, tree_bytes) = tree.digest_and_bytes().map_err(Error::Answer)?;
    let tree_uploaded = client.upload_dataset_blob(&tree_sha, &tree_bytes).await?;
    if tree_uploaded {
        uploaded_blobs += 1;
    } else {
        deduplicated_blobs += 1;
    }

    let snapshot = client
        .commit_dataset_snapshot(&org, &name, &tree_sha, tree_bytes.len() as i64)
        .await?;

    let edit = DatasetUpdate {
        description: opts.description.clone(),
        license: opts.license.clone(),
        tags: None,
        add_tags: opts.tags.clone(),
        remove_tags: Vec::new(),
    };
    if !edit.is_empty() {
        let _ = client.update_dataset(&org, &name, &edit).await?;
    }

    let release = match &opts.publish {
        Some(ver) => {
            let snap_id = format!("sha256:{tree_sha}");
            Some(
                client
                    .publish_dataset_release(&org, &name, ver, &snap_id)
                    .await?,
            )
        }
        None => None,
    };

    Ok(PushResult {
        dataset: format!("{org}/{name}"),
        snapshot,
        release,
        file_count: scanned.len(),
        total_bytes,
        uploaded_blobs,
        deduplicated_blobs,
    })
}

pub struct ScannedFile {
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub sha256: String,
    pub length: u64,
}

pub fn scan_local_directory(root: &Path) -> Result<Vec<ScannedFile>, String> {
    let canonical_root = fs::canonicalize(root)
        .map_err(|e| format!("open dataset directory {}: {e}", root.display()))?;
    if !canonical_root.is_dir() {
        return Err(format!("{} is not a directory", root.display()));
    }
    let mut out = Vec::new();
    walk_local_dir(&canonical_root, &canonical_root, &mut out)?;
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

fn walk_local_dir(root: &Path, dir: &Path, out: &mut Vec<ScannedFile>) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("list {}: {e}", dir.display()))?
        .collect::<std::io::Result<_>>()
        .map_err(|e| format!("list {}: {e}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing symlink {} inside dataset directory (materialize real files before push)",
                path.display()
            ));
        }
        if meta.is_dir() {
            // Skip VCS/tool hidden directories (.git, .hg, .svn, .cache, __pycache__).
            if name.starts_with('.') {
                continue;
            }
            walk_local_dir(root, &path, out)?;
        } else if meta.is_file() {
            if name == ".DS_Store" {
                continue;
            }
            let rel = path
                .strip_prefix(root)
                .map_err(|e| format!("relative path for {}: {e}", path.display()))?;
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            validate_dataset_path(&rel_str)?;
            let (sha256, length) = hash_file(&path)?;
            out.push(ScannedFile {
                rel_path: rel_str,
                abs_path: path,
                sha256,
                length,
            });
        }
    }
    Ok(())
}

/// Computes `(sha256_hex, byte_length)` of a local file by streaming it in 1 MiB chunks.
pub fn hash_file(path: &Path) -> Result<(String, u64), String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex::encode(hasher.finalize()), total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::Credential;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use std::collections::HashMap;
    use std::io::BufRead as _;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    #[test]
    fn tree_validation_rejects_traversal_and_prefix_collisions() {
        let sha = "a".repeat(64);
        for bad in [
            "",
            "/etc/passwd",
            "train/",
            "../escape.png",
            "train/../escape.png",
            "train/./a.png",
            "train//a.png",
            r"train\0001.png",
            "C:foo.png",
            "c:/foo.png",
            "train/bad\x00name.png",
            "train/bad\nname.png",
        ] {
            assert!(
                validate_dataset_path(bad).is_err(),
                "expected path {bad:?} to be rejected"
            );
        }

        // Prefix collision ("a" and "a/b") AND non-adjacent collisions ("a", "a-b", "a/b" and
        // "a", "a.txt", "a/b") must all be rejected (#1).
        for colliding_paths in [
            vec!["a", "a/b"],
            vec!["a", "a-b", "a/b"],
            vec!["a", "a.txt", "a/b"],
            vec!["dir/sub", "dir/sub-other", "dir/sub/file.png"],
        ] {
            let mut files = BTreeMap::new();
            for p in &colliding_paths {
                files.insert(
                    (*p).to_owned(),
                    DatasetTreeFile {
                        sha256: sha.clone(),
                        length: 1,
                        media_type: None,
                    },
                );
            }
            let colliding = DatasetTree::new(files);
            assert!(
                colliding.validate().is_err(),
                "expected collision in {colliding_paths:?} to be rejected"
            );
        }

        // Valid tree round-trips cleanly.
        let mut ok_files = BTreeMap::new();
        ok_files.insert(
            "train/0001.png".into(),
            DatasetTreeFile {
                sha256: sha.clone(),
                length: 1024,
                media_type: Some("image/png".into()),
            },
        );
        let mut tree = DatasetTree::new(ok_files);
        tree.source = Some(DatasetSource {
            uri: "https://huggingface.co/datasets/acme/bench".into(),
            commit: Some("b".repeat(40)),
        });
        let (digest, raw) = tree.digest_and_bytes().unwrap();
        assert!(is_hex64(&digest));
        let parsed = DatasetTree::parse_and_validate(&raw).unwrap();
        assert_eq!(parsed, tree);
    }

    #[test]
    fn dataset_ref_parses_latest_release_and_snapshot() {
        let r = DatasetRef::parse("acme/eval-v1").unwrap();
        assert_eq!(r.org, "acme");
        assert_eq!(r.name, "eval-v1");
        assert_eq!(r.target, DatasetTarget::Latest);

        let r2 = DatasetRef::parse("acme/eval-v1@1.0.0").unwrap();
        assert_eq!(r2.target, DatasetTarget::Release("1.0.0".into()));

        let hex = "0123456789abcdef".repeat(4);
        let r3 = DatasetRef::parse(&format!("acme/eval-v1@sha256:{hex}")).unwrap();
        assert_eq!(r3.target, DatasetTarget::Snapshot(format!("sha256:{hex}")));

        assert!(DatasetRef::parse("invalid-no-slash").is_err());
        assert!(DatasetRef::parse("acme/eval@").is_err());
        assert!(DatasetRef::parse("acme/eval@sha256:short").is_err());
    }

    #[derive(Default)]
    struct MockHubState {
        /// Proof objects staged by PUT before confirming HEAD promotes them.
        proofs: HashMap<String, Vec<u8>>,
        /// Promoted canonical CAS blobs keyed by bare 64-hex sha256.
        blobs: HashMap<String, Vec<u8>>,
        /// Committed snapshots per dataset (`org/name` -> vec of sha256).
        snapshots: HashMap<String, Vec<String>>,
        /// Published releases per dataset (`org/name` -> version -> sha256).
        releases: HashMap<String, HashMap<String, String>>,
        /// Observed PUT headers for verification.
        put_headers: Vec<(String, Option<String>, Option<String>)>,
        /// Observed Authorization headers on presigned storage PUTs and GETs (must ALWAYS be None!).
        storage_put_auth: Vec<Option<String>>,
        storage_get_auth: Vec<Option<String>>,
        /// Observed grant requests (`have` lengths + object count served).
        grant_calls: Vec<(usize, usize)>,
        /// Observed grant targets `(dataset, release, snapshot)` + raw `have` lists.
        grant_targets: Vec<(Option<String>, Option<String>, Option<String>, Vec<String>)>,
        /// Optional refusal to inject on a non-zero cursor page (tests #10).
        refuse_on_nonzero_cursor: bool,
    }

    fn spawn_mock_dataset_hub_and_storage(state: Arc<Mutex<MockHubState>>) -> (String, String) {
        let hub_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let hub_addr = hub_listener.local_addr().unwrap();
        let hub_origin = format!("http://{hub_addr}");

        let storage_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let storage_addr = storage_listener.local_addr().unwrap();
        let storage_origin = format!("http://{storage_addr}");

        let storage_for_hub = storage_origin.clone();
        let state_hub = Arc::clone(&state);
        std::thread::spawn(move || {
            for stream in hub_listener.incoming().flatten() {
                let state = Arc::clone(&state_hub);
                let storage_origin = storage_for_hub.clone();
                std::thread::spawn(move || {
                    handle_mock_conn(stream, &state, &storage_origin);
                });
            }
        });

        let storage_for_r2 = storage_origin.clone();
        std::thread::spawn(move || {
            for stream in storage_listener.incoming().flatten() {
                let state = Arc::clone(&state);
                let storage_origin = storage_for_r2.clone();
                std::thread::spawn(move || {
                    handle_mock_conn(stream, &state, &storage_origin);
                });
            }
        });

        (hub_origin, storage_origin)
    }

    fn spawn_mock_dataset_hub(state: Arc<Mutex<MockHubState>>) -> String {
        spawn_mock_dataset_hub_and_storage(state).0
    }

    fn handle_mock_conn(
        mut stream: std::net::TcpStream,
        state: &Arc<Mutex<MockHubState>>,
        origin: &str,
    ) {
        let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
            return;
        }
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_owned();
        let path = parts.next().unwrap_or("").to_owned();

        let mut headers = HashMap::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }

        let content_length: usize = headers
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body).unwrap();
        }

        let path_no_query = path.split('?').next().unwrap_or(&path);
        let segs: Vec<&str> = path_no_query.trim_start_matches('/').split('/').collect();

        match (method.as_str(), segs.as_slice()) {
            // HEAD /dataset-blobs/{aa}/{bb}/{sha}
            ("HEAD", ["dataset-blobs", _aa, _bb, sha]) => {
                let mut st = state.lock().unwrap();
                if let Some(data) = st.blobs.get(*sha) {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"sha256:{sha}\"\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if let Some(staged) = st.proofs.remove(*sha) {
                    let actual = hex::encode(Sha256::digest(&staged));
                    assert_eq!(actual, *sha, "uploaded proof bytes must match sha256");
                    let len = staged.len();
                    st.blobs.insert((*sha).to_owned(), staged);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nETag: \"sha256:{sha}\"\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let loc = format!("{origin}/r2-proof/{sha}?sig=mock");
                    let resp = format!(
                        "HTTP/1.1 404 Not Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
            // PUT /r2-proof/{sha}
            ("PUT", ["r2-proof", sha]) => {
                let checksum = headers.get("x-amz-checksum-sha256").cloned();
                let if_none_match = headers.get("if-none-match").cloned();
                let auth = headers.get("authorization").cloned();
                let want_b64 = STANDARD.encode(hex::decode(sha).unwrap());
                assert_eq!(
                    checksum.as_deref(),
                    Some(want_b64.as_str()),
                    "PUT must carry valid x-amz-checksum-sha256"
                );
                assert_eq!(
                    if_none_match.as_deref(),
                    Some("*"),
                    "PUT must carry if-none-match: *"
                );
                let mut st = state.lock().unwrap();
                st.storage_put_auth.push(auth);
                st.put_headers
                    .push(((*sha).to_owned(), checksum, if_none_match));
                st.proofs.insert((*sha).to_owned(), body);
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
            // GET /r2-get/{sha}
            ("GET", ["r2-get", sha]) => {
                let auth = headers.get("authorization").cloned();
                let mut st = state.lock().unwrap();
                st.storage_get_auth.push(auth);
                if let Some(data) = st.blobs.get(*sha) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(data);
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
            // POST /v1/datasets/{org}/{name}/snapshots
            ("POST", ["v1", "datasets", org, name, "snapshots"]) => {
                let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let sha = v["snapshot"]["sha256"].as_str().unwrap().to_owned();
                let length = v["snapshot"]["length"].as_i64().unwrap();
                let mut st = state.lock().unwrap();
                let tree_bytes = st
                    .blobs
                    .get(&sha)
                    .expect("tree blob must be promoted before snapshot commit");
                let tree = DatasetTree::parse_and_validate(tree_bytes).unwrap();
                for entry in tree.files.values() {
                    assert!(
                        st.blobs.contains_key(&entry.sha256),
                        "file blob {} must exist in dataset_cas",
                        entry.sha256
                    );
                }
                let ds = format!("{org}/{name}");
                st.snapshots.entry(ds).or_default().push(sha.clone());
                let resp_body = serde_json::json!({
                    "id": format!("sha256:{sha}"),
                    "length": length,
                    "file_count": tree.files.len(),
                    "total_bytes": tree.total_bytes(),
                    "releases": [],
                    "created_at": "2026-12-12T00:00:00Z"
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
            // PUT /v1/datasets/{org}/{name}/releases/{release}
            ("PUT", ["v1", "datasets", org, name, "releases", release]) => {
                let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let snap_str = v["snapshot"].as_str().unwrap();
                let sha = normalize_sha256(snap_str).unwrap();
                let mut st = state.lock().unwrap();
                let tree_bytes = st.blobs.get(&sha).unwrap().clone();
                let tree = DatasetTree::parse_and_validate(&tree_bytes).unwrap();
                let ds = format!("{org}/{name}");
                st.releases
                    .entry(ds)
                    .or_default()
                    .insert((*release).to_owned(), sha.clone());
                let resp_body = serde_json::json!({
                    "version": release,
                    "visibility": "public",
                    "snapshot": {"sha256": sha, "length": tree_bytes.len()},
                    "file_count": tree.files.len(),
                    "total_bytes": tree.total_bytes(),
                    "created_at": "2026-12-12T00:00:00Z"
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
            // POST /v1/datasets/grants
            ("POST", ["v1", "datasets", "grants"]) => {
                let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                let wants = v["want"].as_array().unwrap();
                let have: BTreeSet<String> = v["have"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|x| x.as_str())
                    .filter_map(|s| normalize_sha256(s).ok())
                    .collect();
                let cursor: usize = v["cursor"]
                    .as_str()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);

                let mut st = state.lock().unwrap();
                let want0 = &wants[0];
                let ds = want0["dataset"].as_str().unwrap().to_owned();
                let rel = want0["release"].as_str().map(str::to_owned);
                let explicit_snap = want0["snapshot"].as_str().map(str::to_owned);
                let paths: Vec<String> = want0["paths"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect();

                st.grant_targets.push((
                    Some(ds.clone()),
                    rel.clone(),
                    explicit_snap.clone(),
                    have.iter().cloned().collect(),
                ));

                if cursor > 0 && st.refuse_on_nonzero_cursor {
                    let resp_body = serde_json::json!({
                        "expires_at": "2026-12-13T00:00:00Z",
                        "max_objects": 2,
                        "objects": [],
                        "resolved": [],
                        "refused": [{"want": 0, "reason": "missing", "detail": "page-2 storage refusal"}],
                        "next": null
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    return;
                }

                let sha = if let Some(ref s) = explicit_snap {
                    normalize_sha256(s).unwrap()
                } else if let Some(ref r) = rel {
                    st.releases[&ds][r].clone()
                } else {
                    st.snapshots[&ds].last().unwrap().clone()
                };
                let tree_bytes = st.blobs[&sha].clone();
                let tree = DatasetTree::parse_and_validate(&tree_bytes).unwrap();

                let mut objects = Vec::new();
                if !(have.contains(&sha) && paths.is_empty()) {
                    if !have.contains(&sha) {
                        objects.push(serde_json::json!({
                            "digest": format!("sha256:{sha}"),
                            "size": tree_bytes.len(),
                            "kind": "tree",
                            "url": format!("{origin}/r2-get/{sha}")
                        }));
                    }
                    let mut seen = BTreeSet::new();
                    for (p, entry) in &tree.files {
                        if !matches_path_filters(p, &paths) {
                            continue;
                        }
                        if have.contains(&entry.sha256) || !seen.insert(entry.sha256.clone()) {
                            continue;
                        }
                        objects.push(serde_json::json!({
                            "digest": format!("sha256:{}", entry.sha256),
                            "size": entry.length,
                            "kind": "file",
                            "url": format!("{origin}/r2-get/{}", entry.sha256)
                        }));
                    }
                }

                // Paginate with max 2 objects per page to exercise `next` cursor pagination!
                let page_size = 2usize;
                let end = (cursor + page_size).min(objects.len());
                let page_objs = objects[cursor..end].to_vec();
                let next = if end < objects.len() {
                    Some(end.to_string())
                } else {
                    None
                };
                st.grant_calls.push((have.len(), page_objs.len()));

                let resolved = if cursor == 0 {
                    vec![serde_json::json!({
                        "want": 0,
                        "dataset": ds,
                        "release": rel,
                        "snapshot": {"sha256": sha, "length": tree_bytes.len()}
                    })]
                } else {
                    vec![]
                };

                let resp_body = serde_json::json!({
                    "expires_at": "2026-12-13T00:00:00Z",
                    "max_objects": page_size,
                    "objects": page_objs,
                    "resolved": resolved,
                    "refused": [],
                    "next": next
                })
                .to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
            _ => {
                let _ = stream.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
        }
    }

    #[tokio::test]
    async fn end_to_end_push_publish_pull_and_repeat_pull_cache_hit() {
        let state = Arc::new(Mutex::new(MockHubState::default()));
        let origin = spawn_mock_dataset_hub(Arc::clone(&state));
        let client = Client::connect(
            &origin,
            reqwest::Client::new(),
            Credential::Bearer("test-token".into()),
        );

        // Prepare source directory with 3 files (two distinct, one duplicate to verify dedup).
        let src_dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(src_dir.path().join("images/ref")).unwrap();
        fs::write(src_dir.path().join("manifest.json"), br#"{"suite":"demo"}"#).unwrap();
        fs::write(src_dir.path().join("images/ref/01.png"), b"PNG-BYTES-01").unwrap();
        fs::write(src_dir.path().join("images/ref/02.png"), b"PNG-BYTES-02").unwrap();
        fs::write(src_dir.path().join("images/ref/02_dup.png"), b"PNG-BYTES-02").unwrap();

        // 1. Push + publish release 1.0.0.
        let pushed = push_directory(
            &client,
            src_dir.path(),
            "acme",
            "bench",
            &PushOptions {
                publish: Some("1.0.0".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(pushed.dataset, "acme/bench");
        assert_eq!(pushed.file_count, 4);
        // 3 unique file blobs + 1 tree blob = 4 uploaded blobs.
        assert_eq!(pushed.uploaded_blobs, 4);
        assert_eq!(pushed.deduplicated_blobs, 0);
        assert_eq!(pushed.release.as_ref().unwrap().version, "1.0.0");

        // 2. Push the same directory a second time -> 100% deduplicated on server HEAD 200!
        let pushed_again = push_directory(
            &client,
            src_dir.path(),
            "acme",
            "bench",
            &PushOptions::default(),
        )
        .await
        .unwrap();
        assert_eq!(pushed_again.uploaded_blobs, 0);
        assert_eq!(pushed_again.deduplicated_blobs, 4);

        // 3. Pull release 1.0.0 into a fresh local CAS and materialize via hardlinks.
        let cache_dir = tempfile::tempdir().unwrap();
        let cas = LocalDatasetCas::new(cache_dir.path());
        let out_dir = tempfile::tempdir().unwrap();
        let target = DatasetRef::parse("acme/bench@1.0.0").unwrap();

        let said = Arc::new(std::sync::Mutex::new((0u64, 0u64)));
        let told: Told = {
            let said = said.clone();
            Arc::new(move |stretch| match stretch {
                Stretch::Due(bytes) => said.lock().unwrap().0 += bytes,
                Stretch::Moved(bytes) => said.lock().unwrap().1 += bytes,
            })
        };
        let pulled = pull_dataset(
            &client,
            &cas,
            &target,
            Some(out_dir.path()),
            &PullOptions::default(),
            &told,
        )
        .await
        .unwrap();
        let (due, moved) = *said.lock().unwrap();
        assert_eq!((due, moved), (pulled.downloaded_bytes, pulled.downloaded_bytes));
        assert_eq!(pulled.dataset, "acme/bench");
        assert_eq!(pulled.release.as_deref(), Some("1.0.0"));
        assert_eq!(pulled.total_files, 4);
        // 3 unique file blobs + 1 tree blob downloaded across paginated grant pages.
        assert_eq!(pulled.downloaded_objects, 4);
        assert_eq!(pulled.copied, 4);
        assert_eq!(
            fs::read(out_dir.path().join("manifest.json")).unwrap(),
            br#"{"suite":"demo"}"#
        );
        assert_eq!(
            fs::read(out_dir.path().join("images/ref/01.png")).unwrap(),
            b"PNG-BYTES-01"
        );
        assert_eq!(
            fs::read(out_dir.path().join("images/ref/02_dup.png")).unwrap(),
            b"PNG-BYTES-02"
        );

        // cl-1366: Editing a pulled file in place must NEVER mutate the shared CAS blob or corrupt
        // later pulls. Verify both independent inode (on Unix) and uncorrupted repeat pull bytes.
        let pulled_file = out_dir.path().join("images/ref/01.png");
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            let blob_sha = hex::encode(Sha256::digest(b"PNG-BYTES-01"));
            let blob_path = cas.blob_path(&blob_sha).unwrap();
            assert_ne!(
                fs::metadata(&pulled_file).unwrap().ino(),
                fs::metadata(&blob_path).unwrap().ino(),
                "pulled dataset file must not hard-link the CAS blob"
            );
        }
        fs::write(&pulled_file, b"USER-CORRUPTED-EDIT").unwrap();

        // 4. Repeat pull into a new output directory -> 100% cache hit (0 objects downloaded)
        // and still gets the original published bytes!
        let out_dir2 = tempfile::tempdir().unwrap();
        let pulled_repeat = pull_dataset(
            &client,
            &cas,
            &target,
            Some(out_dir2.path()),
            &PullOptions::default(),
            &untold(),
        )
        .await
        .unwrap();
        assert_eq!(pulled_repeat.downloaded_objects, 0);
        assert_eq!(pulled_repeat.downloaded_bytes, 0);
        assert_eq!(pulled_repeat.cached_objects, 4);
        assert_eq!(pulled_repeat.copied, 4);
        assert_eq!(
            fs::read(out_dir2.path().join("images/ref/01.png")).unwrap(),
            b"PNG-BYTES-01"
        );

        // Verify grant call history: first pull paged (2 + 2 objects), repeat pull sent have=4 and received 0 objects!
        let st = state.lock().unwrap();
        assert_eq!(st.grant_calls, vec![(0, 2), (0, 2), (4, 0)]);
        // Regression (#5): presigned storage PUT and GET must NEVER carry Hub Authorization!
        assert!(!st.storage_put_auth.is_empty());
        assert!(st.storage_put_auth.iter().all(Option::is_none));
        assert!(!st.storage_get_auth.is_empty());
        assert!(st.storage_get_auth.iter().all(Option::is_none));

        // Verify local CAS rejects corrupt bytes on put_verified_bytes.
        let bad_err = cas.put_verified_bytes(&"f".repeat(64), b"tampered").unwrap_err();
        assert!(bad_err.contains("SHA-256 mismatch"));
    }

    #[cfg(unix)]
    #[test]
    fn materialize_tree_rejects_symlink_directory_escape() {
        let cache = tempfile::tempdir().unwrap();
        let cas = LocalDatasetCas::new(cache.path());
        let data = b"secret-dataset-bytes";
        let sha = hex::encode(Sha256::digest(data));
        cas.put_verified_bytes(&sha, data).unwrap();

        let mut files = BTreeMap::new();
        files.insert(
            "images/0001.png".to_owned(),
            DatasetTreeFile {
                sha256: sha,
                length: data.len() as i64,
                media_type: Some("image/png".into()),
            },
        );
        let tree = DatasetTree::new(files);

        let outside = tempfile::tempdir().unwrap();
        let dest = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), dest.path().join("images")).unwrap();

        let err = cas
            .materialize_tree(&tree, dest.path(), &[])
            .unwrap_err();
        assert!(
            err.contains("symlink"),
            "expected symlink refusal, got: {err}"
        );
        assert!(
            !outside.path().join("0001.png").exists(),
            "must never write outside destination through symlink"
        );
    }

    #[tokio::test]
    async fn partial_cache_retry_pins_snapshot_and_page2_refusal_fails() {
        let state = Arc::new(Mutex::new(MockHubState::default()));
        let origin = spawn_mock_dataset_hub(Arc::clone(&state));
        let client = Client::connect(
            &origin,
            reqwest::Client::new(),
            Credential::Bearer("test-token".into()),
        )
        .with_bulk_http(reqwest::Client::new());

        // Push v1 (2 files) into dataset.
        let src_v1 = tempfile::tempdir().unwrap();
        fs::write(src_v1.path().join("a.txt"), b"v1-a").unwrap();
        fs::write(src_v1.path().join("b.txt"), b"v1-b").unwrap();
        let p1 = push_directory(&client, src_v1.path(), "acme", "pin", &PushOptions::default())
            .await
            .unwrap();
        let snap1_sha = normalize_sha256(&p1.snapshot.id).unwrap();

        // Pre-populate local CAS with ONLY the tree blob of v1 + 1 unrelated blob (simulating
        // an interrupted/partial pull where the root tree is cached but files are missing).
        let cache = tempfile::tempdir().unwrap();
        let cas = LocalDatasetCas::new(cache.path());
        let tree1_bytes = state.lock().unwrap().blobs[&snap1_sha].clone();
        cas.put_verified_bytes(&snap1_sha, &tree1_bytes).unwrap();
        let unrelated = b"unrelated-other-dataset-blob";
        let unrelated_sha = hex::encode(Sha256::digest(unrelated));
        cas.put_verified_bytes(&unrelated_sha, unrelated).unwrap();

        // Pull `acme/pin` (Latest): initial grant skips files because root tree is in `have`;
        // retry pass MUST pin to `sha256:<snap1_sha>` and NOT send unrelated CAS digests!
        let out = tempfile::tempdir().unwrap();
        let pulled = pull_dataset(
            &client,
            &cas,
            &DatasetRef::parse("acme/pin").unwrap(),
            Some(out.path()),
            &PullOptions::default(),
            &untold(),
        )
        .await
        .unwrap();
        assert_eq!(pulled.snapshot_sha256, snap1_sha);
        assert_eq!(fs::read(out.path().join("a.txt")).unwrap(), b"v1-a");
        assert_eq!(fs::read(out.path().join("b.txt")).unwrap(), b"v1-b");

        {
            let st = state.lock().unwrap();
            // Call 0: initial grant (skipped because tree was in `have`).
            // Calls 1 & 2: paginated retry (page_size=2 for 3 objects: tree + a.txt + b.txt).
            assert_eq!(st.grant_targets.len(), 3);
            for retry_call in &st.grant_targets[1..] {
                assert_eq!(
                    retry_call.2.as_deref(),
                    Some(format!("sha256:{snap1_sha}").as_str())
                );
                assert!(!retry_call.3.contains(&unrelated_sha));
                assert!(!retry_call.3.contains(&snap1_sha));
            }
        }

        // Regression (#10): non-empty `refused` on a non-zero cursor page must fail loudly!
        state.lock().unwrap().refuse_on_nonzero_cursor = true;
        let fresh_cache = tempfile::tempdir().unwrap();
        let fresh_cas = LocalDatasetCas::new(fresh_cache.path());
        let err = pull_dataset(
            &client,
            &fresh_cas,
            &DatasetRef::parse("acme/pin").unwrap(),
            None,
            &PullOptions::default(),
            &untold(),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("page-2 storage refusal"),
            "expected page-2 refusal error, got: {err}"
        );
    }
}
