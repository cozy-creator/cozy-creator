//! What's deleted for good is gone everywhere in its project (cl-1882; Paul, 11-12: "when you delete a picture it should be _gone_"). `purge` takes a file out
//! of `files/`. Here its copies follow: the one it was uploaded as, those that runs had staged, the pieces cut from it for a run, and what this computer's
//! machine kept to save itself work.
//!
//! What goes is told by the document, which marks what a purge took (`Document::purged_files`), never by nothing naming it; and only a file that neither
//! `files/` nor a machine has: a take that was marked by mistake (cl-1873) still has its file there, and keeps every copy.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};

use api::{error::Error, ids::Digest, machine::project_area};

use super::{
    Located,
    folder::{self, Folder, Lock},
    leftovers::Needed,
    now_ms, purge, vault,
};
use crate::{api::Api, private_io, runs::{clip, files}};

/// What's to be done for the copies after [`clear`].
#[derive(PartialEq, Eq, Debug)]
pub(super) enum Left {
    Nothing,
    /// The machine's: what it has of the files `gone`, by hash. `waits`: also a copy here, which something still reads.
    Machine { gone: Vec<String>, waits: bool },
}

/// The copies in the project's own folders go, if a purge owes that or no Cozy has looked at this project's yet. Those that an unfinished run reads stay
/// owed, as do the machine's.
pub(super) fn clear(api: &Api, folder: &Folder) -> Result<Left, Error> {
    let owed = folder.copies()?;
    if owed == Copies::Gone { return Ok(Left::Nothing); }
    // A file isn't kept in between.
    let _collecting = folder.collecting();
    let (doc, lock) = (folder.document()?, folder.lock()?);
    let marked = doc.map(|doc| doc.purged_files(&[])).transpose()?.unwrap_or_default();
    let mut gone: BTreeSet<String> = marked.into_iter().filter(|sha256| lock.files.get(sha256).is_none_or(|file| folder.missing(file))).collect();
    if gone.is_empty() && owed == Copies::NeverLooked {
        // One that can't be written is looked at again as it opens next.
        let _ = folder.copies_gone();
        return Ok(Left::Nothing);
    }
    let (pieces, mut waits) = pieces(api, folder, &lock, &mut gone)?;
    let here: Vec<PathBuf> = gone.iter().filter_map(|sha256| folder.path(&lock.files.get(sha256)?.path)).collect();
    if !here.is_empty() {
        folder.update_lock(|lock| lock.files.retain(|sha256, _| !gone.contains(sha256)))?;
        here.iter().for_each(|path| purge::remove(path));
        purge::forget_derived(&folder.dir, &gone);
    }
    let digests: BTreeSet<Digest> = gone.iter().filter_map(|sha256| sha256.parse().ok()).collect();
    // Uploaded since the last deletion, it's being added again: a file like any other, which the next deletion looks at.
    files::forget(&folder.dir, &digests, if let Copies::Owed { since_ms } = owed { since_ms } else { i64::MAX })?;
    let staged = |digest: &Digest| folder.dir.join(files::STAGED).join(hex::encode(digest.bytes()));
    let _staging = api.calcifer.staging();
    let (goes, reads) = folder.journal_read(|conn| crate::store::staged_for_gone(conn, &digests)).map_err(|why| Error::internal("project_journal", why.to_string()))?;
    waits |= reads;
    for digest in goes {
        if digests.contains(&digest) || !lock.files.contains_key(&digest.to_string()) { purge::remove(&staged(&digest)); }
    }
    // A piece is told by its clip, which goes last.
    for (clip, sha256) in pieces {
        if gone.contains(&sha256) && !sha256.parse().is_ok_and(|digest| staged(&digest).exists()) { purge::remove(&clip); }
    }
    Ok(Left::Machine { gone: gone.iter().map(|sha256| folder::hex_of(sha256).to_owned()).collect(), waits })
}

/// The clips cut from the films `gone`, and from those clips, each with its hash, which joins `gone`. But for one that's a file of the project that something
/// still needs; and whether that can't be told now. What a cut of an earlier Calcifer's left as that was killed goes, as nothing tells of which film it is.
fn pieces(api: &Api, folder: &Folder, lock: &Lock, gone: &mut BTreeSet<String>) -> Result<(BTreeMap<PathBuf, String>, bool), Error> {
    let own = folder.dir.join(private_io::OWN).join("clips");
    let clips: Vec<(String, PathBuf)> = purge::caches(api).into_iter().chain([own])
        .flat_map(|dir| std::fs::read_dir(dir).into_iter().flatten().flatten())
        .map(|entry| (entry.file_name().to_string_lossy().into_owned(), entry.path())).collect();
    let earlier = |path: &Path| files::changed_ms(path).is_some_and(|at| at < purge::started_ms());
    clips.iter().filter(|(name, path)| name.starts_with(clip::UNFINISHED) && earlier(path)).for_each(|(_, path)| purge::remove(path));
    let (mut pieces, mut unread, mut waits, mut needed) = (BTreeMap::new(), BTreeSet::new(), false, None);
    loop {
        let cut: Vec<&PathBuf> = clips.iter().filter(|(name, path)| !pieces.contains_key(path) && !unread.contains(path) && gone.iter().any(|film| clip::is_of(name, film))).map(|(_, path)| path).collect();
        if cut.is_empty() { return Ok((pieces, waits)); }
        for path in cut {
            let Ok(sha256) = folder::hash(path) else {
                // No clip, or one that can't be read now. The rest goes all the same.
                if std::fs::symlink_metadata(path).is_ok_and(|entry| entry.is_dir()) { let _ = std::fs::remove_dir_all(path); }
                waits |= path.exists();
                unread.insert(path.clone());
                continue;
            };
            if lock.files.contains_key(&sha256) {
                if needed.is_none() { needed = Some(Needed::of(folder, lock)?); }
                match needed.as_ref().expect("told above") {
                    Ok(needed) if !needed.has(&sha256) => drop(gone.insert(sha256.clone())),
                    Ok(_) => {}
                    Err(_) => waits = true,
                }
            } else {
                gone.insert(sha256.clone());
            }
            pieces.insert(path.clone(), sha256);
        }
    }
}

/// The machine's copies go, of project `id` at `root`. Whether nothing is owed any more, here either (`waits`): a run that isn't over keeps what it reads, and
/// nothing goes while a run's files are on their way.
pub(super) async fn clear_machine(api: &Arc<Api>, id: &str, root: &Path, gone: Vec<String>, waits: bool) -> Result<bool, Error> {
    let admitted = || -> Result<Option<(vault::Read, Folder)>, Error> {
        let Some(access) = vault::try_admit_root(root)? else { return Ok(None) };
        Ok(Some((access, Folder::at(&vault::resolve_path(root)?))))
    };
    let has = |folder: &Folder| folder.dir.join(project_area::DIR).join("objects").exists();
    // Not held while the machine starts, as a lock would wait for that.
    let starts = match admitted()? {
        Some((_access, folder)) => has(&folder) && !api.machines.local.running(),
        None => return Ok(false),
    };
    if starts { api.machines.local_up().await?; }
    let Some((_access, folder)) = admitted()? else { return Ok(false) };
    if has(&folder) {
        let Ok(Some(link)) = api.calcifer.link("local") else { return Ok(false) };
        let link = private_io::existing_run_link(&Located::named(id, root), "local", &link).await?;
        // A run that begins to be sent after this look keeps what it uses.
        let since = now_ms();
        let unread = |why: crate::store::StoreError| Error::internal("project_journal", why.to_string());
        if folder.journal_read(crate::store::moving_here).map_err(unread)? { return Ok(false); }
        if link.clear_private(since, gone).await.map_err(|why| Error::internal("machine_copies", why.to_string()))? { return Ok(false); }
    }
    if waits { return Ok(false); }
    folder.copies_gone()?;
    Ok(true)
}

/// What a project's database says of the copies of what was deleted for good.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Copies {
    /// It's from a Cozy that left them.
    NeverLooked,
    /// The last one's file went at `since_ms`.
    Owed { since_ms: i64 },
    Gone,
}
