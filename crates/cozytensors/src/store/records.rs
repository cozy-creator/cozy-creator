//! Read-only model ref resolution under `<store>/refs/<org>/<name>.json`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use super::{fail, invalid, Result};
use crate::format::{model_name, Model, ObjectRef};

/// ASCII letters, digits, `.`, `_` and `-`, not leading `.`.
pub fn is_name(text: &str, max: usize) -> bool {
    !text.is_empty()
        && text.len() <= max
        && !text.starts_with('.')
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Portable case-folded local filename for one `<org>` or `<name>` segment.
pub fn ref_segment(segment: &str) -> String {
    let folded = segment.to_ascii_lowercase();
    let stem = folded.split('.').next().unwrap_or("");
    let device = matches!(stem, "con" | "prn" | "aux" | "nul")
        || (stem.len() == 4
            && (stem.starts_with("com") || stem.starts_with("lpt"))
            && matches!(stem.as_bytes()[3], b'1'..=b'9'));
    if is_name(&folded, 128) && !folded.ends_with('.') && !device {
        folded
    } else {
        format!("%{}", ObjectRef::of(folded.as_bytes()).sha256)
    }
}

/// Resolve `<root>/refs/<org>/<name>.json` for a validated `org/name` model identifier.
pub fn ref_path_under(root: &Path, name: &str) -> Result<PathBuf> {
    match name.split_once('/') {
        Some((org, model)) if model_name(name) => Ok(root
            .join("refs")
            .join(ref_segment(org))
            .join(format!("{}.json", ref_segment(model)))),
        _ => Err(invalid(
            root.join("refs"),
            format!("{name:?} is not org/name"),
        )),
    }
}

/// Read a model ref directly under `root/refs/...` without opening or writing `root`.
pub fn read_ref_in(root: &Path, name: &str) -> Result<Option<Model>> {
    let path = ref_path_under(root, name)?;
    let model = match fs::read(&path) {
        Ok(bytes) => Model::from_json(&bytes)
            .map(Some)
            .map_err(|error| invalid(&path, error))?,
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(fail("read", &path)(error)),
    };
    if model
        .as_ref()
        .is_some_and(|m| !m.name.eq_ignore_ascii_case(name))
    {
        return Err(invalid(&path, format!("ref does not name {name:?}")));
    }
    Ok(model)
}

/// List all valid `cozytensors.model/1` ref names under `root/refs/` in sorted order.
pub fn list_refs_in(root: &Path) -> Result<Vec<String>> {
    let refs_dir = root.join("refs");
    let entries = match fs::read_dir(&refs_dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(fail("list", &refs_dir)(err)),
    };
    let mut names = Vec::new();
    for org_entry in entries {
        let org_entry = org_entry.map_err(fail("list", &refs_dir))?;
        let org_path = org_entry.path();
        if !org_entry
            .file_type()
            .map_err(fail("stat", &org_path))?
            .is_dir()
        {
            continue;
        }
        for file_entry in fs::read_dir(&org_path).map_err(fail("list", &org_path))? {
            let file_entry = file_entry.map_err(fail("list", &org_path))?;
            let path = file_entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(bytes) = fs::read(&path) {
                if let Ok(model) = Model::from_json(&bytes) {
                    names.push(model.name);
                }
            }
        }
    }
    names.sort();
    Ok(names)
}
