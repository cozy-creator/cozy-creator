//! Allowlist of staged run inputs built strictly from `Invoke.inputs`.
//!
//! Shared across native `cozy-runtime` apps, the WASM plugin host, and the `llm` VLM app
//! (`cr-359`): maps a declared field key or `sha256:<64-hex>` digest to the read-only file
//! Engine materialized for this run, with no raw filesystem fallback, no TensorFS store lookup,
//! and no environment variable read.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::InputFile;

/// Canonical error code when a request names a file that was not staged with this run.
pub const INPUT_NOT_STAGED_CODE: &str = "input_not_staged";

/// Strictly parse a `"sha256:<64-lowercase-hex>"` digest reference.
///
/// Returns the bare 64-character lowercase hex digest on success, or `None` for any malformed
/// input (wrong prefix, wrong length, uppercase, non-hex, or path traversal characters).
pub fn parse_sha256_digest(raw: &str) -> Option<&str> {
    let hex = raw.trim().strip_prefix("sha256:")?;
    if is_sha256_hex(hex) { Some(hex) } else { None }
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Refusal returned when a request field references a path or digest not staged in `Invoke.inputs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedInputError {
    pub field: String,
    pub reference: String,
}

impl StagedInputError {
    pub fn new(field: impl Into<String>, reference: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            reference: reference.into(),
        }
    }

    pub const fn code(&self) -> &'static str {
        INPUT_NOT_STAGED_CODE
    }
}

impl fmt::Display for StagedInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{INPUT_NOT_STAGED_CODE}: {} names no file sent with this run",
            self.field
        )
    }
}

impl std::error::Error for StagedInputError {}

/// Allowlist of staged input files for a single run, built strictly from `Invoke.inputs`.
///
/// Has no constructor from request text, no TensorFS store lookup, and no environment read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StagedInputs {
    by_key: BTreeMap<String, PathBuf>,
}

impl StagedInputs {
    /// Empty allowlist (used during `PrepareRequest` before `Invoke.inputs` arrives).
    pub fn empty() -> Self {
        Self {
            by_key: BTreeMap::new(),
        }
    }

    /// Build the allowlist from Engine's `Invoke.inputs`.
    ///
    /// Indexes each staged [`InputFile`] by:
    /// - its field key (e.g. `"image"`, `"video.file"`, `"prompt.references.0.file"`),
    /// - its full `"sha256:<64-hex>"` digest, and
    /// - its bare 64-char lowercase hex digest when valid.
    pub fn from_invoke(inputs: &BTreeMap<String, InputFile>) -> Self {
        let mut by_key = BTreeMap::new();
        for (field, file) in inputs {
            let field_trimmed = field.trim();
            if !field_trimmed.is_empty() && !field_trimmed.contains('\0') {
                by_key.insert(field_trimmed.to_owned(), file.local.clone());
            }
            let digest = file.digest.trim();
            if !digest.is_empty() && !digest.contains('\0') {
                by_key.insert(digest.to_owned(), file.local.clone());
                if let Some(hex) = parse_sha256_digest(digest) {
                    by_key.insert(hex.to_owned(), file.local.clone());
                } else if is_sha256_hex(digest) {
                    by_key.insert(format!("sha256:{digest}"), file.local.clone());
                }
            }
        }
        Self { by_key }
    }

    /// Build an allowlist from an iterator of `(key, staged_path)` pairs.
    pub fn from_pairs<I, K>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (K, PathBuf)>,
        K: Into<String>,
    {
        let mut staged = Self::empty();
        for (key, path) in pairs {
            staged.insert(key, path);
        }
        staged
    }

    /// Insert a staged `(key, path)` entry into this allowlist.
    pub fn insert(&mut self, key: impl Into<String>, path: PathBuf) {
        let key = key.into();
        let trimmed = key.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return;
        }
        self.by_key.insert(trimmed.to_owned(), path.clone());
        if let Some(hex) = parse_sha256_digest(trimmed) {
            self.by_key.insert(hex.to_owned(), path);
        } else if is_sha256_hex(trimmed) {
            self.by_key.insert(format!("sha256:{trimmed}"), path);
        }
    }

    /// Whether no staged inputs were supplied.
    pub fn is_empty(&self) -> bool {
        self.by_key.is_empty()
    }

    /// Number of indexed keys.
    pub fn len(&self) -> usize {
        self.by_key.len()
    }

    /// Look up a staged file by exact field key or `sha256:<64-hex>` digest.
    ///
    /// Never interprets `key` as a host filesystem path or TensorFS store blob.
    pub fn get(&self, key: &str) -> Option<&Path> {
        let trimmed = key.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            return None;
        }
        if let Some(path) = self.by_key.get(trimmed) {
            return Some(path.as_path());
        }
        if let Some(hex) = parse_sha256_digest(trimmed) {
            return self.by_key.get(hex).map(PathBuf::as_path);
        }
        if is_sha256_hex(trimmed) {
            return self
                .by_key
                .get(&format!("sha256:{trimmed}"))
                .map(PathBuf::as_path);
        }
        None
    }

    /// Resolve a request reference against this run's staged inputs, or refuse with
    /// [`StagedInputError`] (`input_not_staged`).
    pub fn resolve(&self, field: &str, reference: &str) -> Result<PathBuf, StagedInputError> {
        self.get(reference)
            .map(Path::to_path_buf)
            .ok_or_else(|| StagedInputError::new(field, reference))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_staged_field_and_digest_and_refuses_raw_paths() {
        let hex = "a".repeat(64);
        let digest = format!("sha256:{hex}");
        let mut invoke_inputs = BTreeMap::new();
        invoke_inputs.insert(
            "image".to_owned(),
            InputFile {
                local: PathBuf::from("/spool/inputs/000-image"),
                media_type: "image/png".to_owned(),
                digest: digest.clone(),
                length: 128,
                order: 0,
                ..InputFile::default()
            },
        );
        let staged = StagedInputs::from_invoke(&invoke_inputs);

        assert_eq!(
            staged.resolve("image", "image").unwrap(),
            PathBuf::from("/spool/inputs/000-image")
        );
        assert_eq!(
            staged.resolve("image", &digest).unwrap(),
            PathBuf::from("/spool/inputs/000-image")
        );
        assert_eq!(
            staged.resolve("image", &hex).unwrap(),
            PathBuf::from("/spool/inputs/000-image")
        );

        // Raw filesystem paths and unstaged digests are unconditionally refused.
        let raw_err = staged.resolve("image", "/etc/passwd").unwrap_err();
        assert_eq!(raw_err.code(), INPUT_NOT_STAGED_CODE);
        assert!(raw_err.to_string().starts_with("input_not_staged:"));

        let other_digest = format!("sha256:{}", "b".repeat(64));
        let unstaged_err = staged.resolve("image", &other_digest).unwrap_err();
        assert_eq!(unstaged_err.code(), INPUT_NOT_STAGED_CODE);

        // Staged file's own local spool path is NOT an accepted request key.
        assert!(staged.resolve("image", "/spool/inputs/000-image").is_err());
    }
}
