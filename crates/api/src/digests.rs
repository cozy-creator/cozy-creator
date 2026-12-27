//! Input files' sha256, remembered by what names one version of a file (its path, length,
//! modification time and, on Unix, its inode), so a big video is read once, not on every run.
//! Each entry is a file under the memo directory, touched when used; one unused for `UNUSED` goes
//! the next time an entry is written.
use std::{
    fs::{self, File},
    io,
    path::Path,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use crate::{
    error::{Error, Kind},
    ids::Digest,
};
use sha2::{Digest as _, Sha256};

const UNUSED: Duration = Duration::from_secs(30 * 24 * 60 * 60);

/// The file's sha256: remembered in `memo` (when given) for as long as the file is unchanged.
pub fn of(memo: Option<&Path>, path: &Path) -> Result<Digest, Error> {
    let Some(memo) = memo else { return hash(path) };
    let Some(version) = key(path) else {
        return hash(path);
    };
    let entry = memo.join(&version);
    if let Some(digest) = fs::read_to_string(&entry)
        .ok()
        .and_then(|t| t.trim().parse().ok())
    {
        let _ = File::options()
            .write(true)
            .open(&entry)
            .and_then(|f| f.set_modified(SystemTime::now()));
        return Ok(digest);
    }
    let digest = hash(path)?;
    // Only a version that held still while it was read is remembered.
    if key(path).as_deref() == Some(version.as_str()) {
        let _ = remember(memo, &entry, &digest);
    }
    Ok(digest)
}

/// The hash that a project's file is named by, `files/<sha256>.png`. None: `path` is no project's file.
pub fn named_for(path: &Path) -> Option<Digest> {
    let path = fs::canonicalize(path).ok()?;
    let files = path.parent().filter(|dir| dir.ends_with("files"))?;
    files.with_file_name("project.db").is_file().then_some(())?;
    format!("sha256:{}", path.file_stem()?.to_str()?).parse().ok()
}

fn remember(memo: &Path, entry: &Path, digest: &Digest) -> io::Result<()> {
    fs::create_dir_all(memo)?;
    let before = SystemTime::now() - UNUSED;
    for old in fs::read_dir(memo)?.flatten() {
        if old
            .metadata()
            .and_then(|m| m.modified())
            .is_ok_and(|at| at < before)
        {
            let _ = fs::remove_file(old.path());
        }
    }
    let part = tempfile::NamedTempFile::new_in(memo)?;
    fs::write(part.path(), digest.to_string())?;
    part.persist(entry).map_err(|e| e.error)?;
    Ok(())
}

/// What names this version of the file; None when it cannot be read.
fn key(path: &Path) -> Option<String> {
    let path = fs::canonicalize(path).ok()?;
    let meta = fs::metadata(&path).ok()?;
    let modified = meta
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos();
    #[cfg(unix)]
    let inode = std::os::unix::fs::MetadataExt::ino(&meta);
    #[cfg(not(unix))]
    let inode = 0u64;
    let named = format!("{}\0{}\0{modified}\0{inode}", path.display(), meta.len());
    Some(hex::encode(Sha256::digest(named.as_bytes())))
}

fn hash(path: &Path) -> Result<Digest, Error> {
    let unreadable = |e: io::Error| {
        Error::new(
            Kind::NotFound,
            "input_file_unreadable",
            format!("input file {}: {e}", path.display()),
        )
    };
    let mut file = File::open(path).map_err(unreadable)?;
    let mut hasher = tensorfs::sha256::Sha256::new();
    io::copy(&mut file, &mut hasher).map_err(unreadable)?;
    Ok(Digest::from_bytes(hasher.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_projects_file_is_named_by_its_hash_and_no_other_is() {
        let dir = tempfile::tempdir().unwrap();
        let digest = Digest::of(b"a picture");
        let named = |folder: &str| {
            let at = dir.path().join(folder).join("files");
            fs::create_dir_all(&at).unwrap();
            let file = at.join(format!("{}.png", hex::encode(digest.bytes())));
            fs::write(&file, b"another picture").unwrap();
            file
        };
        let (project, downloads) = (named("film"), named("downloads"));
        fs::write(dir.path().join("film/project.db"), b"").unwrap();
        assert_eq!((named_for(&project), named_for(&downloads)), (Some(digest), None));
        assert_eq!(named_for(&dir.path().join("film/project.db")), None);
    }
}
