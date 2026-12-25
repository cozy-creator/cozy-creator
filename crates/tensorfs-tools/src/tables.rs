//! Side-file precomputed table verification, atomic index writing, and selective-download
//! savings analysis (`cozy.tables/1`, `tables/index.json`, `tfs-312`).
//!
//! Owner decision (2026-12-17): Precomputed tables live as separate side-files outside
//! `.cozytensors` in the repo (`cozy.tables/1`, `tables/index.json`), and `tensorfs` + `strassen`
//! treat side-file tables and caller-declared selective tensor downloads as a first-class pattern.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use platform::durable;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::failure::{fail, Failure, Kind, Result};
use crate::format::{
    check_file, is_digest, is_header, layout, tensor_key_matches_pattern, Dtype, Header,
    ObjectRef, TableEntry, TableIndex, HEADER_PATH, TABLE_INDEX_PATH,
};
use crate::sha256::hex_digest;
use crate::store::{folder_files, wanted_filtered, Checkpoint as StoreCheckpoint, Selection};

/// Canonical isolation group tags emitted by [`crate::format::layout::isolation_group`].
pub const KNOWN_ISOLATION_GROUPS: &[&str] = &[
    "adaln",
    "lm_head",
    "vision",
    "encoder",
    "decoder",
    "audio",
];

/// Parsed metadata for one tensor inside a side-file table payload (`.safetensors` or
/// `.cozytensors`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideFileTensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

/// Structural summary returned by [`inspect_side_file_bytes`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideFileSummary {
    pub format: String,
    pub tensor_count: usize,
    pub tensors: BTreeMap<String, SideFileTensorInfo>,
    pub payload_bytes: u64,
    pub total_bytes: u64,
    pub sha256: String,
}

/// Result of atomically attaching a side-file table to a plain repository directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttachedSideFile {
    pub table_id: String,
    pub entry: TableEntry,
    pub table_object: ObjectRef,
    pub meta_object: Option<ObjectRef>,
    pub index_object: ObjectRef,
    pub tensor_count: usize,
}

/// Per-entry verification summary emitted by [`verify_repo_dir`] / [`verify_store_checkpoint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableEntryVerification {
    pub table_id: String,
    pub component: String,
    pub kind: String,
    pub file: String,
    pub file_sha256: String,
    pub file_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta_sha256: Option<String>,
    pub meta_bytes: u64,
    pub tensor_count: usize,
    pub matched_replaced_tensors: usize,
    pub excluded_components: Vec<String>,
    pub skipped_chunks: usize,
    pub skipped_bytes: u64,
    pub kept_bytes: u64,
    pub component_total_bytes: u64,
}

/// Complete verification report for a repository's `tables/index.json` (`cozy.tables/1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableVerificationReport {
    pub format: String,
    pub header_sha256: String,
    pub index_sha256: String,
    pub entries: Vec<TableEntryVerification>,
    pub total_side_file_bytes: u64,
    pub total_skipped_bytes: u64,
}

/// Exact byte-level download savings report for selective exclusion of components / isolation
/// groups / tensor-key patterns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExclusionSavingsReport {
    pub header_sha256: String,
    pub excludes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component_filter: Option<String>,
    pub total_checkpoint_bytes: u64,
    pub total_repo_bytes: u64,
    pub selective_download_bytes: u64,
    pub skipped_chunk_bytes: u64,
    pub skipped_chunks: usize,
    pub total_chunks: usize,
    pub overlap_chunks: usize,
    pub overlap_bytes: u64,
    pub excluded_tensors: usize,
    pub kept_tensors: usize,
    pub side_file_table_bytes: u64,
    pub net_download_bytes: u64,
    pub net_savings_bytes: u64,
    pub net_savings_percent: f64,
}

/// Write `index` to `<repo_dir>/tables/index.json` atomically as canonical sorted-key JSON,
/// returning its [`ObjectRef`] (`sha256`, `length`).
pub fn write_table_index_atomic(repo_dir: &Path, index: &TableIndex) -> Result<ObjectRef> {
    let bytes = index.to_bytes()?;
    let dest = repo_dir.join(TABLE_INDEX_PATH);
    write_file_atomic(&dest, &bytes)?;
    Ok(ObjectRef::of(&bytes))
}

/// Atomically write a side-file table (and optional companion metadata JSON) into a plain
/// repository directory and update `tables/index.json` with canonical sorted-key JSON and
/// SHA-256 digests.
pub fn attach_side_file_to_dir(
    repo_dir: &Path,
    table_id: &str,
    entry: TableEntry,
    table_bytes: &[u8],
    meta_bytes: Option<&[u8]>,
) -> Result<AttachedSideFile> {
    if table_id.trim().is_empty() {
        return fail(Kind::Invalid, "table id must be non-empty");
    }
    check_file(&entry.file)?;
    if let Some(ref meta_path) = entry.meta {
        check_file(meta_path)?;
        if meta_bytes.is_none() {
            return fail(
                Kind::Invalid,
                format!("table {table_id:?} declares meta path {meta_path:?} without meta bytes"),
            );
        }
    }

    let (_, header) = read_repo_dir_header(repo_dir)?;
    if header.component(&entry.component).is_none() {
        let has: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
        return fail(
            Kind::Invalid,
            format!(
                "component {:?} not found in repository header (has {has:?})",
                entry.component
            ),
        );
    }

    // Validate tensor shapes/dtypes inside the side-file before writing anything.
    let summary = inspect_side_file_bytes(&entry.file, table_bytes)?;

    if let Some(meta_raw) = meta_bytes {
        let meta_val: Value = serde_json::from_slice(meta_raw).map_err(|e| Failure {
            kind: Kind::Invalid,
            detail: format!("table {table_id:?} companion meta is not valid JSON: {e}"),
        })?;
        if let Some(declared_sha) = meta_val.get("tensor_sha256").and_then(Value::as_str) {
            if declared_sha != summary.sha256.as_str() {
                return fail(
                    Kind::Integrity,
                    format!(
                        "table {table_id:?} meta tensor_sha256 ({declared_sha}) != actual file sha256 ({})",
                        summary.sha256
                    ),
                );
            }
        }
    }

    let table_dest = repo_dir.join(&entry.file);
    write_file_atomic(&table_dest, table_bytes)?;
    let table_object = ObjectRef::of(table_bytes);

    let meta_object = match (&entry.meta, meta_bytes) {
        (Some(meta_path), Some(bytes)) => {
            let meta_dest = repo_dir.join(meta_path);
            write_file_atomic(&meta_dest, bytes)?;
            Some(ObjectRef::of(bytes))
        }
        _ => None,
    };

    let index_path = repo_dir.join(TABLE_INDEX_PATH);
    let mut index = match fs::read(&index_path) {
        Ok(existing) => TableIndex::parse(&existing)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => TableIndex::new(),
        Err(e) => {
            return Err(Failure {
                kind: Kind::Io,
                detail: format!("read {}: {e}", index_path.display()),
            });
        }
    };

    index.set_digest(entry.file.as_str(), table_object.sha256.as_str());
    if let (Some(meta_path), Some(meta_obj)) = (&entry.meta, &meta_object) {
        index.set_digest(meta_path.as_str(), meta_obj.sha256.as_str());
    }
    index.tables.insert(table_id.to_owned(), entry.clone());
    let index_object = write_table_index_atomic(repo_dir, &index)?;

    Ok(AttachedSideFile {
        table_id: table_id.to_owned(),
        entry,
        table_object,
        meta_object,
        index_object,
        tensor_count: summary.tensor_count,
    })
}

/// Parse and validate a side-file table's tensor headers, dtypes, shapes, and byte bounds.
///
/// Supports `.safetensors` (standard side-file format) as well as `.cozytensors` headers.
pub fn inspect_side_file_bytes(path: &str, bytes: &[u8]) -> Result<SideFileSummary> {
    let sha256 = hex_digest(bytes);
    if path.ends_with(".cozytensors") {
        let header = Header::from_cbor(bytes)?;
        let mut tensors = BTreeMap::new();
        let mut payload_bytes = 0u64;
        for (comp_name, t) in header.tensors() {
            if t.dtype.bits().is_none() {
                return fail(
                    Kind::Invalid,
                    format!(
                        "side-file {path:?} tensor {comp_name}/{:?} has unknown dtype {:?}",
                        t.key,
                        t.dtype.name()
                    ),
                );
            }
            let Some(byte_len) = t.dtype.byte_len(&t.shape) else {
                return fail(
                    Kind::Invalid,
                    format!(
                        "side-file {path:?} tensor {comp_name}/{:?} has invalid dtype/shape ({}, {:?})",
                        t.key,
                        t.dtype.name(),
                        t.shape
                    ),
                );
            };
            payload_bytes = payload_bytes.saturating_add(byte_len);
            let full_key = if header.components().len() == 1 {
                t.key.clone()
            } else {
                format!("{comp_name}/{}", t.key)
            };
            tensors.insert(
                full_key,
                SideFileTensorInfo {
                    dtype: t.dtype.clone(),
                    shape: t.shape.clone(),
                    byte_len,
                },
            );
        }
        if tensors.is_empty() {
            return fail(
                Kind::Invalid,
                format!("side-file {path:?} contains zero tensors"),
            );
        }
        return Ok(SideFileSummary {
            format: "cozytensors".to_owned(),
            tensor_count: tensors.len(),
            tensors,
            payload_bytes,
            total_bytes: bytes.len() as u64,
            sha256,
        });
    }

    inspect_safetensors_bytes(path, bytes, sha256)
}

fn inspect_safetensors_bytes(path: &str, bytes: &[u8], sha256: String) -> Result<SideFileSummary> {
    if bytes.len() < 8 {
        return fail(
            Kind::Invalid,
            format!(
                "side-file {path:?} is truncated ({} B < 8 B safetensors header length)",
                bytes.len()
            ),
        );
    }
    let header_len_u64 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let header_len = usize::try_from(header_len_u64).map_err(|_| Failure {
        kind: Kind::Invalid,
        detail: format!("side-file {path:?} header length {header_len_u64} overflows usize"),
    })?;
    let data_start = 8usize.checked_add(header_len).ok_or_else(|| Failure {
        kind: Kind::Invalid,
        detail: format!("side-file {path:?} header length overflow"),
    })?;
    if data_start > bytes.len() {
        return fail(
            Kind::Invalid,
            format!(
                "side-file {path:?} safetensors header length {header_len} exceeds file size {}",
                bytes.len()
            ),
        );
    }
    let header_val: Value = serde_json::from_slice(&bytes[8..data_start]).map_err(|e| Failure {
        kind: Kind::Invalid,
        detail: format!("side-file {path:?} safetensors header is invalid JSON: {e}"),
    })?;
    let Some(obj) = header_val.as_object() else {
        return fail(
            Kind::Invalid,
            format!("side-file {path:?} safetensors header must be a JSON object"),
        );
    };
    let payload_len = (bytes.len() - data_start) as u64;
    let mut tensors = BTreeMap::new();

    for (key, meta) in obj {
        if key == "__metadata__" {
            continue;
        }
        let Some(dtype_str) = meta.get("dtype").and_then(Value::as_str) else {
            return fail(
                Kind::Invalid,
                format!("side-file {path:?} tensor {key:?} missing string dtype"),
            );
        };
        let dtype = Dtype::parse(dtype_str);
        if dtype.bits().is_none() {
            return fail(
                Kind::Invalid,
                format!("side-file {path:?} tensor {key:?} has unknown dtype {dtype_str:?}"),
            );
        }
        let Some(shape_arr) = meta.get("shape").and_then(Value::as_array) else {
            return fail(
                Kind::Invalid,
                format!("side-file {path:?} tensor {key:?} missing shape array"),
            );
        };
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let Some(d) = dim.as_u64() else {
                return fail(
                    Kind::Invalid,
                    format!("side-file {path:?} tensor {key:?} has non-integer shape dim {dim}"),
                );
            };
            shape.push(d);
        }
        let Some(offsets) = meta.get("data_offsets").and_then(Value::as_array) else {
            return fail(
                Kind::Invalid,
                format!("side-file {path:?} tensor {key:?} missing data_offsets"),
            );
        };
        if offsets.len() != 2 {
            return fail(
                Kind::Invalid,
                format!("side-file {path:?} tensor {key:?} data_offsets must have 2 elements"),
            );
        }
        let (Some(start), Some(end)) = (offsets[0].as_u64(), offsets[1].as_u64()) else {
            return fail(
                Kind::Invalid,
                format!("side-file {path:?} tensor {key:?} has invalid data_offsets"),
            );
        };
        if start > end || end > payload_len {
            return fail(
                Kind::Invalid,
                format!(
                    "side-file {path:?} tensor {key:?} data_offsets [{start}, {end}) out of bounds for {payload_len} B payload"
                ),
            );
        }
        let span_len = end - start;
        let Some(expected_len) = dtype.byte_len(&shape) else {
            return fail(
                Kind::Invalid,
                format!(
                    "side-file {path:?} tensor {key:?} dtype {dtype_str:?} and shape {shape:?} overflow or are not byte-aligned"
                ),
            );
        };
        if span_len != expected_len {
            return fail(
                Kind::Invalid,
                format!(
                    "side-file {path:?} tensor {key:?} byte span {span_len} != expected {expected_len} for dtype {dtype_str:?} shape {shape:?}"
                ),
            );
        }
        tensors.insert(
            key.clone(),
            SideFileTensorInfo {
                dtype,
                shape,
                byte_len: span_len,
            },
        );
    }

    if tensors.is_empty() {
        return fail(
            Kind::Invalid,
            format!("side-file {path:?} safetensors contains zero tensors"),
        );
    }

    Ok(SideFileSummary {
        format: "safetensors".to_owned(),
        tensor_count: tensors.len(),
        tensors,
        payload_bytes: payload_len,
        total_bytes: bytes.len() as u64,
        sha256,
    })
}

/// Verify a plain repository directory (`<repo-dir>`):
/// - `tables/index.json` parses cleanly against `cozy.tables/1`,
/// - every referenced side-file and companion metadata file exists,
/// - every side-file's SHA-256 matches its recorded digest (`index.digests` and/or `meta.tensor_sha256`),
/// - every side-file's tensor shapes and dtypes parse cleanly with valid byte bounds,
/// - every entry's `replaces` patterns and declared `excluded_components` match actual tensors
///   and isolated chunk tags in the main `.cozytensors` manifest so selective download skips
///   100% of excluded chunks over the wire.
pub fn verify_repo_dir(repo_dir: &Path) -> Result<TableVerificationReport> {
    if !repo_dir.is_dir() {
        return fail(
            Kind::NotFound,
            format!("{} is not a directory", repo_dir.display()),
        );
    }
    let (header_ref, header) = read_repo_dir_header(repo_dir)?;
    verify_against_reader(&header, &header_ref, None, true, |rel_path| {
        let full = repo_dir.join(rel_path);
        fs::read(&full).map_err(|e| Failure {
            kind: if e.kind() == std::io::ErrorKind::NotFound {
                Kind::NotFound
            } else {
                Kind::Io
            },
            detail: format!("read {}: {e}", full.display()),
        })
    })
}

/// Verify an open [`crate::store::Checkpoint`]'s attached `tables/index.json` (`cozy.tables/1`)
/// and side-file tables.
pub fn verify_store_checkpoint(checkpoint: &StoreCheckpoint) -> Result<TableVerificationReport> {
    verify_against_reader(
        checkpoint.header(),
        checkpoint.id(),
        Some(checkpoint.repo_files()),
        false,
        |rel_path| checkpoint.read_repo_file(rel_path).map_err(Failure::from),
    )
}

/// Verify an open session [`crate::Checkpoint`]'s attached `tables/index.json` (`cozy.tables/1`)
/// and side-file tables.
pub fn verify_session_checkpoint(checkpoint: &crate::Checkpoint) -> Result<TableVerificationReport> {
    verify_against_reader(
        checkpoint.header(),
        checkpoint.id(),
        Some(checkpoint.repo_files()),
        false,
        |rel_path| checkpoint.read_repo_file(rel_path),
    )
}

fn verify_against_reader(
    header: &Header,
    header_ref: &ObjectRef,
    tree_repo_files: Option<&BTreeMap<String, ObjectRef>>,
    require_explicit_digest: bool,
    read_file: impl Fn(&str) -> Result<Vec<u8>>,
) -> Result<TableVerificationReport> {
    if let Some(files) = tree_repo_files {
        if !files.contains_key(TABLE_INDEX_PATH) {
            return fail(
                Kind::NotFound,
                format!("checkpoint does not contain {TABLE_INDEX_PATH}"),
            );
        }
    }
    let index_bytes = read_file(TABLE_INDEX_PATH)?;
    let index_sha256 = hex_digest(&index_bytes);
    if let Some(obj) = tree_repo_files.and_then(|f| f.get(TABLE_INDEX_PATH)) {
        verify_object_ref(TABLE_INDEX_PATH, &index_bytes, &index_sha256, obj)?;
    }

    let index = TableIndex::parse(&index_bytes)?;
    if index.tables.is_empty() {
        return fail(
            Kind::Invalid,
            format!("{TABLE_INDEX_PATH} declares zero side-file tables"),
        );
    }

    let mut entries = Vec::with_capacity(index.tables.len());
    let mut seen_side_files = BTreeSet::new();
    let mut total_side_file_bytes = index_bytes.len() as u64;
    let mut total_skipped_bytes = 0u64;

    for (table_id, entry) in &index.tables {
        let Some(comp) = header.component(&entry.component) else {
            let has: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            return fail(
                Kind::Invalid,
                format!(
                    "table {table_id:?} targets unknown component {:?} (manifest has {has:?})",
                    entry.component
                ),
            );
        };

        // 1. Read & verify side-file payload bytes + SHA-256 + tensor headers/dtypes/shapes.
        let file_bytes = read_file(&entry.file)?;
        let file_summary = inspect_side_file_bytes(&entry.file, &file_bytes)?;
        let mut verified_digest = false;

        if let Some(tree_obj) = tree_repo_files.and_then(|f| f.get(&entry.file)) {
            verify_object_ref(&entry.file, &file_bytes, &file_summary.sha256, tree_obj)?;
            verified_digest = true;
        } else if tree_repo_files.is_some() {
            return fail(
                Kind::NotFound,
                format!(
                    "table {table_id:?} references {:?} which is missing from commit tree repo_files",
                    entry.file
                ),
            );
        }

        if let Some(expected_sha) = index.digest_of(&entry.file) {
            if file_summary.sha256 != expected_sha {
                return fail(
                    Kind::Integrity,
                    format!(
                        "table {table_id:?} side-file {:?} sha256 mismatch: expected {expected_sha}, got {}",
                        entry.file, file_summary.sha256
                    ),
                );
            }
            verified_digest = true;
        }

        // 2. Read & verify optional companion metadata JSON (+ tensor_sha256 + excluded_components).
        let mut meta_sha256 = None;
        let mut meta_bytes_len = 0u64;
        let mut excluded_components: Vec<String> = Vec::new();
        if let Some(ref meta_path) = entry.meta {
            let meta_raw = read_file(meta_path)?;
            let m_sha = hex_digest(&meta_raw);
            if let Some(tree_obj) = tree_repo_files.and_then(|f| f.get(meta_path)) {
                verify_object_ref(meta_path, &meta_raw, &m_sha, tree_obj)?;
            } else if tree_repo_files.is_some() {
                return fail(
                    Kind::NotFound,
                    format!(
                        "table {table_id:?} references meta {meta_path:?} missing from commit tree repo_files"
                    ),
                );
            }
            if let Some(expected_meta_sha) = index.digest_of(meta_path) {
                if m_sha != expected_meta_sha {
                    return fail(
                        Kind::Integrity,
                        format!(
                            "table {table_id:?} meta {meta_path:?} sha256 mismatch: expected {expected_meta_sha}, got {m_sha}"
                        ),
                    );
                }
            }
            let meta_val: Value = serde_json::from_slice(&meta_raw).map_err(|e| Failure {
                kind: Kind::Invalid,
                detail: format!("table {table_id:?} meta {meta_path:?} is invalid JSON: {e}"),
            })?;
            if let Some(declared_sha) = meta_val.get("tensor_sha256").and_then(Value::as_str) {
                if !is_digest(declared_sha) {
                    return fail(
                        Kind::Invalid,
                        format!(
                            "table {table_id:?} meta {meta_path:?} has invalid tensor_sha256 {declared_sha:?}"
                        ),
                    );
                }
                if file_summary.sha256.as_str() != declared_sha {
                    return fail(
                        Kind::Integrity,
                        format!(
                            "table {table_id:?} side-file {:?} sha256 ({}) != meta tensor_sha256 ({declared_sha})",
                            entry.file, file_summary.sha256
                        ),
                    );
                }
                verified_digest = true;
            }
            if let Some(excl_val) = meta_val.get("excluded_components") {
                let Some(arr) = excl_val.as_array() else {
                    return fail(
                        Kind::Invalid,
                        format!(
                            "table {table_id:?} meta {meta_path:?} excluded_components must be an array of strings"
                        ),
                    );
                };
                for item in arr {
                    let Some(s) = item.as_str().filter(|s| !s.trim().is_empty()) else {
                        return fail(
                            Kind::Invalid,
                            format!(
                                "table {table_id:?} meta {meta_path:?} contains invalid excluded_components item {item}"
                            ),
                        );
                    };
                    excluded_components.push(s.to_owned());
                }
            }
            if seen_side_files.insert(meta_path.clone()) {
                total_side_file_bytes = total_side_file_bytes.saturating_add(meta_raw.len() as u64);
            }
            meta_bytes_len = meta_raw.len() as u64;
            meta_sha256 = Some(m_sha);
        }

        if require_explicit_digest && !verified_digest {
            return fail(
                Kind::Integrity,
                format!(
                    "table {table_id:?} side-file {:?} has no recorded SHA-256 digest in {TABLE_INDEX_PATH} `digests` or companion meta `tensor_sha256`",
                    entry.file
                ),
            );
        }

        if seen_side_files.insert(entry.file.clone()) {
            total_side_file_bytes =
                total_side_file_bytes.saturating_add(file_bytes.len() as u64);
        }

        // 3. Verify `excluded_components` and `replaces` match actual tensors + isolated chunks
        //    in the main `.cozytensors` manifest!
        if entry.replaces.is_empty() && excluded_components.is_empty() {
            return fail(
                Kind::Invalid,
                format!(
                    "table {table_id:?} declares neither `replaces` patterns nor `excluded_components`"
                ),
            );
        }

        // Check every declared `excluded_components` tag against the manifest's actual chunk
        // isolation groups or component names.
        for tag in &excluded_components {
            if header.component(tag).is_some() {
                continue;
            }
            if !KNOWN_ISOLATION_GROUPS.contains(&tag.as_str()) {
                return fail(
                    Kind::Invalid,
                    format!(
                        "table {table_id:?} declares unknown excluded_component {tag:?} (expected a manifest component or one of {KNOWN_ISOLATION_GROUPS:?})"
                    ),
                );
            }
            let tag_hits = comp
                .tensors
                .iter()
                .filter(|t| layout::isolation_group(&t.key) == Some(tag.as_str()))
                .count();
            if tag_hits == 0 {
                return fail(
                    Kind::Invalid,
                    format!(
                        "table {table_id:?} declares excluded_component {tag:?} which matches 0 tensors in component {:?}",
                        entry.component
                    ),
                );
            }
        }

        let mut excluded_tensor_count = 0usize;
        let mut excluded_chunks = BTreeSet::new();
        let mut kept_chunks = BTreeSet::new();
        let mut effective_exclude_patterns = entry.replaces.clone();
        let mut inferred_tags = BTreeSet::new();

        for t in &comp.tensors {
            let matches_replaces = !entry.replaces.is_empty() && entry.matches_replaced_key(&t.key);
            let matches_tag = entry.replaces.is_empty()
                && layout::isolation_group(&t.key)
                    .is_some_and(|g| excluded_components.iter().any(|e| e.as_str() == g));
            let is_excluded = matches_replaces || matches_tag;
            if is_excluded {
                excluded_tensor_count += 1;
                if let Some(g) = layout::isolation_group(&t.key) {
                    inferred_tags.insert(g.to_owned());
                }
                if entry.replaces.is_empty() {
                    effective_exclude_patterns.push(t.key.clone());
                }
                for (_, loc) in t.locations() {
                    for span in header.spans(&loc) {
                        excluded_chunks.insert(span.chunk);
                    }
                }
            } else {
                for (_, loc) in t.locations() {
                    for span in header.spans(&loc) {
                        kept_chunks.insert(span.chunk);
                    }
                }
            }
        }

        if excluded_tensor_count == 0 {
            return fail(
                Kind::Invalid,
                format!(
                    "table {table_id:?} `replaces` ({:?}) matches 0 tensors in component {:?}",
                    entry.replaces, entry.component
                ),
            );
        }

        // Verify declared `excluded_components` align with the actual chunk isolation tags of the
        // replaced tensors when both are specified.
        if !excluded_components.is_empty() && !entry.replaces.is_empty() {
            for t in &comp.tensors {
                if !entry.matches_replaced_key(&t.key) {
                    continue;
                }
                let tag_matches = layout::isolation_group(&t.key)
                    .is_some_and(|g| excluded_components.iter().any(|e| e.as_str() == g))
                    || excluded_components.iter().any(|e| e.as_str() == entry.component.as_str());
                if !tag_matches {
                    return fail(
                        Kind::Invalid,
                        format!(
                            "table {table_id:?} replaced tensor {:?} has isolation group {:?} which does not match declared excluded_components {:?}",
                            t.key,
                            layout::isolation_group(&t.key),
                            excluded_components
                        ),
                    );
                }
            }
        }

        let overlap: Vec<usize> = excluded_chunks.intersection(&kept_chunks).copied().collect();
        if !overlap.is_empty() {
            return fail(
                Kind::Invalid,
                format!(
                    "table {table_id:?} excluded tensors share {} chunk(s) ({overlap:?}) with tensors of component {:?} that are kept, so leaving them out saves no download: only tensors in groups of their own can be left out",
                    overlap.len(),
                    entry.component
                ),
            );
        }

        // Confirm `wanted_filtered` skips 100% of excluded chunks cleanly.
        let selected = wanted_filtered(
            header,
            tree_repo_files,
            &[Selection::ComponentFilter {
                component: entry.component.clone(),
                include: None,
                exclude: effective_exclude_patterns,
                include_assets: false,
            }],
        )?;
        let selected_shas: BTreeSet<&str> = selected.iter().map(|o| o.sha256.as_str()).collect();
        for &chunk_idx in &excluded_chunks {
            let chunk_obj = &header.chunks[chunk_idx];
            if selected_shas.contains(chunk_obj.sha256.as_str()) {
                return fail(
                    Kind::Invalid,
                    format!(
                        "table {table_id:?}: selective wanted_filtered still pulls excluded chunk {chunk_idx} ({})",
                        chunk_obj.sha256
                    ),
                );
            }
        }

        let skipped_bytes: u64 = excluded_chunks
            .iter()
            .map(|&c| header.chunks[c].length)
            .sum();
        let kept_bytes: u64 = kept_chunks.iter().map(|&c| header.chunks[c].length).sum();
        let component_total_bytes = skipped_bytes.saturating_add(kept_bytes);
        total_skipped_bytes = total_skipped_bytes.saturating_add(skipped_bytes);

        let reported_excluded_components = if !excluded_components.is_empty() {
            excluded_components
        } else {
            inferred_tags.into_iter().collect()
        };

        entries.push(TableEntryVerification {
            table_id: table_id.clone(),
            component: entry.component.clone(),
            kind: entry.kind.clone(),
            file: entry.file.clone(),
            file_sha256: file_summary.sha256,
            file_bytes: file_summary.total_bytes,
            meta: entry.meta.clone(),
            meta_sha256,
            meta_bytes: meta_bytes_len,
            tensor_count: file_summary.tensor_count,
            matched_replaced_tensors: excluded_tensor_count,
            excluded_components: reported_excluded_components,
            skipped_chunks: excluded_chunks.len(),
            skipped_bytes,
            kept_bytes,
            component_total_bytes,
        });
    }

    Ok(TableVerificationReport {
        format: index.format,
        header_sha256: header_ref.sha256.clone(),
        index_sha256,
        entries,
        total_side_file_bytes,
        total_skipped_bytes,
    })
}

/// Inspect exact total repo bytes vs selective download bytes vs side-file table bytes for a
/// plain repository directory (`<repo-dir>`).
pub fn inspect_savings_repo_dir(
    repo_dir: &Path,
    excludes: &[String],
    component_filter: Option<&str>,
) -> Result<ExclusionSavingsReport> {
    if !repo_dir.is_dir() {
        return fail(
            Kind::NotFound,
            format!("{} is not a directory", repo_dir.display()),
        );
    }
    let (header_ref, header) = read_repo_dir_header(repo_dir)?;
    let side_file_bytes = repo_dir_side_file_bytes(repo_dir)?;
    inspect_savings_header(&header, &header_ref, side_file_bytes, excludes, component_filter)
}

/// Inspect exact download savings for an open [`crate::store::Checkpoint`].
pub fn inspect_savings_store_checkpoint(
    checkpoint: &StoreCheckpoint,
    excludes: &[String],
    component_filter: Option<&str>,
) -> Result<ExclusionSavingsReport> {
    let side_file_bytes = repo_files_side_file_bytes(checkpoint.repo_files());
    inspect_savings_header(
        checkpoint.header(),
        checkpoint.id(),
        side_file_bytes,
        excludes,
        component_filter,
    )
}

/// Inspect exact download savings for a [`Header`] given its `header_ref`, attached side-file
/// table bytes, and exclude specifications (component names, isolation group tags like `"adaln"`,
/// or tensor-key globs like `"transformer_blocks.*.adaln_proj.*"`).
pub fn inspect_savings_header(
    header: &Header,
    header_ref: &ObjectRef,
    side_file_table_bytes: u64,
    excludes: &[String],
    component_filter: Option<&str>,
) -> Result<ExclusionSavingsReport> {
    let parsed_excludes: Vec<String> = excludes
        .iter()
        .flat_map(|raw| raw.split(','))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if parsed_excludes.is_empty() {
        return fail(
            Kind::Invalid,
            "inspect-savings requires at least one --exclude <component|group|glob>",
        );
    }
    if let Some(comp_name) = component_filter {
        if header.component(comp_name).is_none() {
            let has: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            return fail(
                Kind::Invalid,
                format!("component {comp_name:?} not found in checkpoint (has {has:?})"),
            );
        }
    }

    // Validate each exclude token so typos fail loudly.
    let mut excluded_comp_names = BTreeSet::new();
    let mut excluded_groups = BTreeSet::new();
    let mut excluded_globs = Vec::new();
    for tok in &parsed_excludes {
        if header.component(tok).is_some() {
            excluded_comp_names.insert(tok.clone());
        } else if KNOWN_ISOLATION_GROUPS.contains(&tok.as_str()) {
            excluded_groups.insert(tok.clone());
        } else if tok.contains('*') || tok.contains('{') || tok.contains('.') {
            excluded_globs.push(tok.clone());
        } else {
            let comps: Vec<&str> = header.components().iter().map(|c| c.name.as_str()).collect();
            return fail(
                Kind::Invalid,
                format!(
                    "unknown --exclude target {tok:?}: expected a checkpoint component ({comps:?}), an isolation group ({KNOWN_ISOLATION_GROUPS:?}), or a tensor-key glob"
                ),
            );
        }
    }

    let mut total_chunks_used = BTreeSet::new();
    let mut kept_chunks = BTreeSet::new();
    let mut excluded_only_candidates = BTreeSet::new();
    let mut total_assets: BTreeMap<String, u64> = BTreeMap::new();
    let mut kept_assets: BTreeMap<String, u64> = BTreeMap::new();
    let mut excluded_tensors = 0usize;
    let mut kept_tensors = 0usize;

    for comp in header.components() {
        if let Some(only) = component_filter {
            if comp.name != only {
                continue;
            }
        }
        let whole_comp_excluded = excluded_comp_names.contains(&comp.name);
        for asset in comp.assets.values() {
            total_assets.insert(asset.sha256.clone(), asset.length);
            if !whole_comp_excluded {
                kept_assets.insert(asset.sha256.clone(), asset.length);
            }
        }
        for t in &comp.tensors {
            let is_excluded = whole_comp_excluded
                || layout::isolation_group(&t.key)
                    .is_some_and(|g| excluded_groups.contains(g))
                || excluded_globs
                    .iter()
                    .any(|pat| tensor_key_matches_pattern(&t.key, pat));
            if is_excluded {
                excluded_tensors += 1;
            } else {
                kept_tensors += 1;
            }
            for (_, loc) in t.locations() {
                for span in header.spans(&loc) {
                    total_chunks_used.insert(span.chunk);
                    if is_excluded {
                        excluded_only_candidates.insert(span.chunk);
                    } else {
                        kept_chunks.insert(span.chunk);
                    }
                }
            }
        }
    }

    let overlap_chunks_set: BTreeSet<usize> = excluded_only_candidates
        .intersection(&kept_chunks)
        .copied()
        .collect();
    let skipped_chunks_set: BTreeSet<usize> = total_chunks_used
        .difference(&kept_chunks)
        .copied()
        .collect();

    let total_chunk_bytes: u64 = total_chunks_used
        .iter()
        .map(|&c| header.chunks[c].length)
        .sum();
    let kept_chunk_bytes: u64 = kept_chunks.iter().map(|&c| header.chunks[c].length).sum();
    let skipped_chunk_bytes: u64 = skipped_chunks_set
        .iter()
        .map(|&c| header.chunks[c].length)
        .sum();
    let overlap_bytes: u64 = overlap_chunks_set
        .iter()
        .map(|&c| header.chunks[c].length)
        .sum();

    let total_asset_bytes: u64 = total_assets.values().copied().sum();
    let kept_asset_bytes: u64 = kept_assets.values().copied().sum();

    let total_checkpoint_bytes = total_chunk_bytes.saturating_add(total_asset_bytes);
    let total_repo_bytes = total_checkpoint_bytes.saturating_add(side_file_table_bytes);
    let selective_download_bytes = kept_chunk_bytes.saturating_add(kept_asset_bytes);
    let net_download_bytes = selective_download_bytes.saturating_add(side_file_table_bytes);
    let net_savings_bytes = total_checkpoint_bytes.saturating_sub(net_download_bytes);
    let net_savings_percent = if total_checkpoint_bytes > 0 {
        (net_savings_bytes as f64 / total_checkpoint_bytes as f64) * 100.0
    } else {
        0.0
    };

    Ok(ExclusionSavingsReport {
        header_sha256: header_ref.sha256.clone(),
        excludes: parsed_excludes,
        component_filter: component_filter.map(str::to_owned),
        total_checkpoint_bytes,
        total_repo_bytes,
        selective_download_bytes,
        skipped_chunk_bytes,
        skipped_chunks: skipped_chunks_set.len(),
        total_chunks: total_chunks_used.len(),
        overlap_chunks: overlap_chunks_set.len(),
        overlap_bytes,
        excluded_tensors,
        kept_tensors,
        side_file_table_bytes,
        net_download_bytes,
        net_savings_bytes,
        net_savings_percent,
    })
}

/// Format a byte count into a concise human-readable string (`GiB` / `MiB` / `KiB` / `B`).
pub fn format_bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB ({} B)", b / GIB, bytes)
    } else if b >= MIB {
        format!("{:.2} MiB ({} B)", b / MIB, bytes)
    } else if b >= KIB {
        format!("{:.2} KiB ({} B)", b / KIB, bytes)
    } else {
        format!("{bytes} B")
    }
}

/// Sum the byte lengths of `tables/*` repository side-files in a commit tree's `repo_files`.
pub fn repo_files_side_file_bytes(repo_files: &BTreeMap<String, ObjectRef>) -> u64 {
    repo_files
        .iter()
        .filter(|(p, _)| p.starts_with("tables/"))
        .map(|(_, obj)| obj.length)
        .sum()
}

fn repo_dir_side_file_bytes(repo_dir: &Path) -> Result<u64> {
    let index_path = repo_dir.join(TABLE_INDEX_PATH);
    let Ok(index_bytes) = fs::read(&index_path) else {
        return Ok(0);
    };
    let mut total = index_bytes.len() as u64;
    if let Ok(index) = TableIndex::parse(&index_bytes) {
        let mut seen = BTreeSet::new();
        for entry in index.tables.values() {
            if seen.insert(entry.file.clone()) {
                if let Ok(m) = fs::metadata(repo_dir.join(&entry.file)) {
                    total = total.saturating_add(m.len());
                }
            }
            if let Some(ref meta) = entry.meta {
                if seen.insert(meta.clone()) {
                    if let Ok(m) = fs::metadata(repo_dir.join(meta)) {
                        total = total.saturating_add(m.len());
                    }
                }
            }
        }
    }
    Ok(total)
}

fn read_repo_dir_header(repo_dir: &Path) -> Result<(ObjectRef, Header)> {
    let default_header = repo_dir.join(HEADER_PATH);
    let header_path = if default_header.is_file() {
        default_header
    } else {
        let all_files = folder_files(repo_dir, "")?;
        let root_headers: Vec<String> = all_files
            .iter()
            .filter(|p| !p.contains('/') && is_header(p))
            .cloned()
            .collect();
        let picked = match root_headers.as_slice() {
            [one] => one.clone(),
            _ => {
                let any_headers: Vec<String> = all_files
                    .into_iter()
                    .filter(|p| is_header(p))
                    .collect();
                match any_headers.as_slice() {
                    [one] => one.clone(),
                    _ => {
                        return fail(
                            Kind::Invalid,
                            format!(
                                "repository directory {} must contain one root .cozytensors header (found {any_headers:?})",
                                repo_dir.display()
                            ),
                        );
                    }
                }
            }
        };
        repo_dir.join(picked)
    };
    let (_, header_bytes, header) = crate::store::file::header(&header_path)?;
    Ok((ObjectRef::of(&header_bytes), header))
}

/// Atomically write `bytes` to `dest`, creating parent directories as needed.
pub fn write_file_atomic(dest: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| Failure {
                kind: Kind::Io,
                detail: format!("create {}: {e}", parent.display()),
            })?;
        }
    }
    durable::replace(dest, bytes, 0o644).map_err(|e| {
        let io_err = std::io::Error::from(e);
        Failure {
            kind: Kind::Io,
            detail: format!("write {}: {io_err}", dest.display()),
        }
    })
}

fn verify_object_ref(
    path: &str,
    bytes: &[u8],
    actual_sha256: &str,
    expected: &ObjectRef,
) -> Result<()> {
    if bytes.len() as u64 != expected.length || actual_sha256 != expected.sha256 {
        return fail(
            Kind::Integrity,
            format!(
                "repo file {path:?} integrity mismatch: expected sha256:{} ({} B), got sha256:{actual_sha256} ({} B)",
                expected.sha256,
                expected.length,
                bytes.len()
            ),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        layout::{plan, Item},
        Body, ClassRef, Component, Config, Location, Metadata, Tensor, TABLE_INDEX_FORMAT,
    };

    fn build_safetensors_f32(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header_map = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, shape, vals) in tensors {
            let start = payload.len();
            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            header_map.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header_map).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    fn write_isolated_h3_repo_dir(dir: &Path) -> (Header, Vec<ObjectRef>) {
        let items = [
            Item {
                component: "transformer",
                key: "proj_in.weight",
                length: 4096,
                standalone: false,
                group_id: None,
            },
            Item {
                component: "transformer",
                key: "norm_out.norm.weight",
                length: 4096,
                standalone: false,
                group_id: None,
            },
            Item {
                component: "transformer",
                key: "time_embedder.linear_1.weight",
                length: 16_384,
                standalone: false,
                group_id: None,
            },
            Item {
                component: "transformer",
                key: "norm_out.linear.weight",
                length: 16_384,
                standalone: false,
                group_id: None,
            },
            Item {
                component: "transformer",
                key: "transformer_blocks.0.attn.to_q.weight",
                length: 32_768,
                standalone: false,
                group_id: None,
            },
            Item {
                component: "transformer",
                key: "transformer_blocks.0.adaln_proj.linear.weight",
                length: 65_536,
                standalone: false,
                group_id: None,
            },
            Item {
                component: "transformer",
                key: "transformer_blocks.1.attn.to_q.weight",
                length: 32_768,
                standalone: false,
                group_id: None,
            },
            Item {
                component: "transformer",
                key: "transformer_blocks.1.adaln_proj.linear.weight",
                length: 65_536,
                standalone: false,
                group_id: None,
            },
        ];
        let p = plan(&items);
        let chunks_dir = dir.join(crate::format::CHUNKS_DIR);
        fs::create_dir_all(&chunks_dir).unwrap();

        let mut chunks = Vec::with_capacity(p.chunks.len());
        for (idx, &len) in p.chunks.iter().enumerate() {
            let data = vec![(idx as u8).wrapping_add(1); len as usize];
            let obj = ObjectRef::of(&data);
            fs::write(chunks_dir.join(&obj.sha256), &data).unwrap();
            chunks.push(obj);
        }
        let tensors: Vec<Tensor> = items
            .iter()
            .zip(&p.places)
            .map(|(it, &loc)| Tensor {
                key: it.key.to_owned(),
                dtype: Dtype::U8,
                shape: vec![it.length],
                body: Body::Data(loc),
            })
            .collect();
        let header = Header::new(
            chunks.clone(),
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
                config: Config::new(),
                tensors,
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        let header_cbor = header.to_cbor().unwrap();
        fs::write(dir.join(HEADER_PATH), &header_cbor).unwrap();
        (header, chunks)
    }

    #[test]
    fn cozy_tables_v1_round_trip_write_verify_and_selective_wanted_filtered_skips_adaln() {
        let dir = tempfile::tempdir().unwrap();
        let repo_dir = dir.path().join("repo");
        let (header, chunks) = write_isolated_h3_repo_dir(&repo_dir);

        let st_bytes = build_safetensors_f32(&[
            ("transformer_blocks.0.adaln_proj.table", &[2, 6, 4], &[1.0f32; 48]),
            ("transformer_blocks.1.adaln_proj.table", &[2, 6, 4], &[2.0f32; 48]),
            ("norm_out.table", &[2, 2, 4], &[3.0f32; 16]),
        ]);
        let st_sha = hex_digest(&st_bytes);
        let meta_bytes = serde_json::to_vec(&serde_json::json!({
            "format": TABLE_INDEX_FORMAT,
            "table_id": "adaln/transformer/default",
            "excluded_components": ["adaln"],
            "tensor_sha256": st_sha,
        }))
        .unwrap();

        let entry = TableEntry {
            file: "tables/adaln_fl2va_default.safetensors".into(),
            meta: Some("tables/adaln_fl2va_default.json".into()),
            component: "transformer".into(),
            replaces: vec![
                "transformer_blocks.*.adaln_proj.*".into(),
                "time_embedder.*".into(),
                "norm_out.linear.*".into(),
            ],
            kind: "adaln_table".into(),
            schedule_fingerprint: Some("sha256:0000000000000000000000000000000000000000000000000000000000000001".into()),
        };

        let attached = attach_side_file_to_dir(
            &repo_dir,
            "adaln/transformer/default",
            entry.clone(),
            &st_bytes,
            Some(&meta_bytes),
        )
        .expect("attach side-file table atomically");
        assert_eq!(attached.tensor_count, 3);
        assert_eq!(attached.table_object.sha256, st_sha);

        // Verify plain repo directory passes all checks.
        let report = verify_repo_dir(&repo_dir).expect("verify_repo_dir must succeed");
        assert_eq!(report.format, TABLE_INDEX_FORMAT);
        assert_eq!(report.entries.len(), 1);
        assert_eq!(report.entries[0].tensor_count, 3);
        assert_eq!(report.entries[0].matched_replaced_tensors, 4);
        assert_eq!(report.entries[0].excluded_components, vec!["adaln"]);
        assert!(report.entries[0].skipped_chunks > 0);
        assert!(report.total_skipped_bytes >= 16_384 * 2 + 65_536 * 2);

        // Verify inspect-savings with `--exclude adaln` reports 0 overlap and exact skipped bytes.
        let savings = inspect_savings_repo_dir(&repo_dir, &["adaln".into()], None)
            .expect("inspect_savings_repo_dir");
        assert_eq!(savings.overlap_chunks, 0);
        assert_eq!(savings.overlap_bytes, 0);
        assert_eq!(savings.excluded_tensors, 4);
        assert_eq!(savings.kept_tensors, 4);
        assert_eq!(savings.skipped_chunk_bytes, report.entries[0].skipped_bytes);
        assert!(savings.side_file_table_bytes >= st_bytes.len() as u64);

        // Admit into a TensorFS Store, verify via store checkpoint, and verify `wanted_filtered`
        // skips 100% of adaln chunks while selecting side-file table objects!
        let store_dir = dir.path().join("store");
        let mut writer = crate::store::StoreWriter::open_exclusive(&store_dir).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = writer.store().clone();
        let (tree_ref, absent) = store.admit_folder(&repo_dir, "bf16").unwrap();
        assert!(absent.is_empty());
        let ck = store.at_checkpoint(&tree_ref).unwrap();

        let store_report = verify_store_checkpoint(&ck).expect("verify_store_checkpoint");
        assert_eq!(store_report.entries[0].file_sha256, st_sha);
        assert_eq!(store_report.total_skipped_bytes, report.total_skipped_bytes);

        let selected = wanted_filtered(
            ck.header(),
            Some(ck.repo_files()),
            &[
                Selection::ComponentFilter {
                    component: "transformer".into(),
                    include: None,
                    exclude: entry.replaces.clone(),
                    include_assets: true,
                },
                Selection::RepoFiles {
                    paths: vec![
                        TABLE_INDEX_PATH.to_owned(),
                        entry.file.clone(),
                        entry.meta.clone().unwrap(),
                    ],
                },
            ],
        )
        .unwrap();
        let selected_shas: BTreeSet<&str> = selected.iter().map(|o| o.sha256.as_str()).collect();
        // Side-file table + index + meta are selected:
        assert!(selected_shas.contains(attached.table_object.sha256.as_str()));
        assert!(selected_shas.contains(attached.index_object.sha256.as_str()));
        assert!(selected_shas.contains(attached.meta_object.as_ref().unwrap().sha256.as_str()));

        // Every adaln chunk is 100% excluded from `wanted_filtered`, every core chunk is included!
        for t in &header.components()[0].tensors {
            let is_adaln = layout::isolation_group(&t.key) == Some("adaln");
            for (_, loc) in t.locations() {
                for span in header.spans(&loc) {
                    let sha = chunks[span.chunk].sha256.as_str();
                    if is_adaln {
                        assert!(
                            !selected_shas.contains(sha),
                            "adaln chunk {} ({}) must be skipped",
                            span.chunk,
                            t.key
                        );
                    } else {
                        assert!(
                            selected_shas.contains(sha),
                            "core chunk {} ({}) must be retained",
                            span.chunk,
                            t.key
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn verify_rejects_corrupt_sha256_missing_side_file_and_mismatched_excluded_components() {
        let dir = tempfile::tempdir().unwrap();
        let repo_dir = dir.path().join("repo");
        let _ = write_isolated_h3_repo_dir(&repo_dir);

        let st_bytes = build_safetensors_f32(&[
            ("transformer_blocks.0.adaln_proj.table", &[1, 6, 4], &[0.5f32; 24]),
            ("norm_out.table", &[1, 2, 4], &[1.0f32; 8]),
        ]);
        let st_sha = hex_digest(&st_bytes);
        let meta_bytes = serde_json::to_vec(&serde_json::json!({
            "format": TABLE_INDEX_FORMAT,
            "excluded_components": ["adaln"],
            "tensor_sha256": st_sha,
        }))
        .unwrap();
        let entry = TableEntry {
            file: "tables/adaln_fl2va_default.safetensors".into(),
            meta: Some("tables/adaln_fl2va_default.json".into()),
            component: "transformer".into(),
            replaces: vec![
                "transformer_blocks.*.adaln_proj.*".into(),
                "time_embedder.*".into(),
                "norm_out.linear.*".into(),
            ],
            kind: "adaln_table".into(),
            schedule_fingerprint: None,
        };
        attach_side_file_to_dir(
            &repo_dir,
            "adaln/transformer/default",
            entry.clone(),
            &st_bytes,
            Some(&meta_bytes),
        )
        .unwrap();

        // 1. Corrupt 1 byte of the side-file -> Kind::Integrity!
        let side_path = repo_dir.join(&entry.file);
        let mut corrupted = st_bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xff;
        fs::write(&side_path, &corrupted).unwrap();
        let err = verify_repo_dir(&repo_dir).unwrap_err();
        assert_eq!(err.kind, Kind::Integrity, "expected integrity error, got {err}");

        // 2. Missing side-file -> Kind::NotFound!
        fs::remove_file(&side_path).unwrap();
        let err = verify_repo_dir(&repo_dir).unwrap_err();
        assert_eq!(err.kind, Kind::NotFound, "expected not_found error, got {err}");

        // Restore valid side-file.
        fs::write(&side_path, &st_bytes).unwrap();
        assert!(verify_repo_dir(&repo_dir).is_ok());

        // 3. Mismatched `excluded_components` (e.g. "vision" when no vision tensors exist) -> Kind::Invalid!
        let bad_meta = serde_json::to_vec(&serde_json::json!({
            "format": TABLE_INDEX_FORMAT,
            "excluded_components": ["vision"],
            "tensor_sha256": st_sha,
        }))
        .unwrap();
        let mut idx = TableIndex::parse(&fs::read(repo_dir.join(TABLE_INDEX_PATH)).unwrap()).unwrap();
        idx.set_digest("tables/adaln_fl2va_default.json", hex_digest(&bad_meta));
        fs::write(repo_dir.join("tables/adaln_fl2va_default.json"), &bad_meta).unwrap();
        write_table_index_atomic(&repo_dir, &idx).unwrap();
        let err = verify_repo_dir(&repo_dir).unwrap_err();
        assert_eq!(err.kind, Kind::Invalid, "expected invalid error for mismatched excluded_components, got {err}");

        // 4. Shared/overlapping chunk between adaln and core attn tensor -> Kind::Invalid!
        let overlap_dir = dir.path().join("overlap_repo");
        fs::create_dir_all(overlap_dir.join(crate::format::CHUNKS_DIR)).unwrap();
        let shared_chunk_data = vec![0xabu8; 8192];
        let shared_chunk = ObjectRef::of(&shared_chunk_data);
        fs::write(
            overlap_dir.join(crate::format::CHUNKS_DIR).join(&shared_chunk.sha256),
            &shared_chunk_data,
        )
        .unwrap();
        let bad_header = Header::new(
            vec![shared_chunk],
            None,
            vec![Component {
                name: "transformer".into(),
                class: ClassRef::new("diffusers", "0.36.0", "MiniMaxH3Transformer3DModel"),
                config: Config::new(),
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
                        body: Body::Data(Location { chunk: 0, offset: 4096, length: 4096 }),
                    },
                ],
                assets: BTreeMap::new(),
                config_file: None,
            }],
            Metadata::new(),
        )
        .unwrap();
        fs::write(overlap_dir.join(HEADER_PATH), bad_header.to_cbor().unwrap()).unwrap();
        attach_side_file_to_dir(
            &overlap_dir,
            "adaln/transformer/default",
            entry,
            &st_bytes,
            Some(&meta_bytes),
        )
        .unwrap();
        let err = verify_repo_dir(&overlap_dir).unwrap_err();
        assert_eq!(err.kind, Kind::Invalid, "expected overlap error, got {err}");
        assert!(
            err.detail.contains("share") && err.detail.contains("groups of their own"),
            "expected chunk overlap diagnostic, got: {}",
            err.detail
        );
    }

    #[test]
    fn inspect_savings_handles_groups_components_globs_and_rejects_unknown_targets() {
        let dir = tempfile::tempdir().unwrap();
        let repo_dir = dir.path().join("repo");
        let _ = write_isolated_h3_repo_dir(&repo_dir);

        let by_group = inspect_savings_repo_dir(&repo_dir, &["adaln".into()], None).unwrap();
        let by_glob = inspect_savings_repo_dir(
            &repo_dir,
            &[
                "transformer_blocks.*.adaln_proj.*".into(),
                "time_embedder.*".into(),
                "norm_out.linear.*".into(),
            ],
            None,
        )
        .unwrap();
        assert_eq!(by_group.skipped_chunk_bytes, by_glob.skipped_chunk_bytes);
        assert_eq!(by_group.selective_download_bytes, by_glob.selective_download_bytes);

        let whole_comp = inspect_savings_repo_dir(&repo_dir, &["transformer".into()], None).unwrap();
        assert_eq!(whole_comp.selective_download_bytes, 0);
        assert_eq!(whole_comp.skipped_chunk_bytes, whole_comp.total_checkpoint_bytes);

        let err = inspect_savings_repo_dir(&repo_dir, &["totally_bogus".into()], None).unwrap_err();
        assert_eq!(err.kind, Kind::Invalid);
    }
}
