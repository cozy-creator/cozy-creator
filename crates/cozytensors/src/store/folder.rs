//! Read-only inspection of plain checkpoint folders on disk.

use std::fs;
use std::path::Path;

use super::{fail, Result};
use crate::format::{check_file, CHUNKS_DIR};

/// Every regular file under `dir`, as tree paths, excluding top-level `chunks/`.
pub fn files(dir: &Path, prefix: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).map_err(fail("list", dir))? {
        let entry = entry.map_err(fail("list", dir))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = match prefix {
            "" if name == CHUNKS_DIR => continue,
            "" => name,
            p => format!("{p}/{name}"),
        };
        let kind = entry.file_type().map_err(fail("stat", entry.path()))?;
        if kind.is_dir() {
            out.extend(files(&entry.path(), &path)?);
        } else if kind.is_file() {
            check_file(&path)?;
            out.push(path);
        }
    }
    Ok(out)
}
