//! Annotations belong to the shared project document, outside its boxes and render snapshots.
//! Store stable box ids so a rename follows the same host and a reused name cannot steal a note.
use std::collections::BTreeMap;

use sha2::{Digest, Sha256};
use api::{calcifer::project::{Card, Guidepost, GuidepostEdit}, error::{Error, Kind}};

use super::{folder::{Folder, Made}, history::Change, written::Written};

pub(super) const SECTION: &str = "guideposts";
type Posts = BTreeMap<String, Guidepost>;

/// Guidepost text, expansion or position changed, or a stable host acquired or lost its display name.
pub(super) fn changed(before: &Written, after: &Written) -> bool {
    fn section(doc: &Written) -> Option<&serde_json::Value> {
        doc.head.iter().find(|(key, _)| key == SECTION).map(|(_, value)| value)
    }
    let old = section(before);
    old != section(after) || (old.is_some() && before.boxes.iter().map(|b| (&b.id, &b.name))
        .ne(after.boxes.iter().map(|b| (&b.id, &b.name))))
}

pub(super) fn stored(written: &Written) -> Result<Posts, Error> {
    let Some((_, value)) = written.head.iter().find(|(section, _)| section == SECTION) else { return Ok(Posts::new()) };
    serde_json::from_value(value.clone()).map_err(|_| Error::new(Kind::Validation, "guideposts_invalid", "The project's guideposts could not be read."))
}

pub(super) fn shown(written: &Written) -> Result<Posts, Error> {
    let mut posts = stored(written)?;
    if posts.is_empty() { return Ok(posts); }
    let names: BTreeMap<_, _> = written.boxes.iter().map(|b| (&b.id, &b.name)).collect();
    for note in posts.values_mut() {
        note.host = note.host.as_ref().and_then(|id| names.get(id)).map(|name| (*name).clone());
    }
    Ok(posts)
}

fn put(written: &mut Written, posts: &Posts) {
    if posts.is_empty() {
        written.head.retain(|(section, _)| section != SECTION);
    } else {
        let value = serde_json::to_value(posts).expect("guideposts serialize");
        if let Some((_, old)) = written.head.iter_mut().find(|(section, _)| section == SECTION) {
            *old = value;
        } else {
            written.head.push((SECTION.to_owned(), value));
        }
    }
}

pub(super) fn conflict() -> Error {
    Error::new(Kind::Conflict, "guidepost_changed", "The guidepost or its neighbors changed in another window.").remedy("Check the current layout and try again.")
}

fn geometry(post: &Guidepost) -> (f64, f64, bool, Option<&str>) {
    (post.x, post.y, post.expanded, post.host.as_deref())
}

/// Bind a placement to the layout it was computed against, including other windows' new posts.
/// Edits to unrelated text leave this key unchanged.
fn layout_key(posts: &Posts) -> String {
    let geometry: Vec<_> = posts.iter().map(|(id, post)| (id, geometry(post))).collect();
    hex::encode(Sha256::digest(serde_json::to_vec(&geometry).expect("guidepost layout serializes")))
}

pub(super) fn key(written: &Written) -> Result<String, Error> {
    Ok(layout_key(&stored(written)?))
}

pub(super) fn apply(folder: &Folder, edits: BTreeMap<String, GuidepostEdit>, expected: Option<&str>) -> Result<String, Error> {
    folder.edit(|written| {
        let visible = shown(written)?;
        let mut posts = stored(written)?;
        let moves = edits.values().any(|edit| edit.before.as_ref().map(geometry) != edit.after.as_ref().map(geometry));
        if moves && expected != Some(layout_key(&posts).as_str()) { return Err(conflict()); }
        for (id, mut edit) in edits {
            if id.is_empty() || id.len() > 80 || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                return Err(Error::new(Kind::Validation, "guidepost_id", "A guidepost needs an id of letters, digits or hyphens."));
            }
            if visible.get(&id) != edit.before.as_ref() { return Err(conflict()); }
            if let Some(note) = &mut edit.after {
                if !note.x.is_finite() || !note.y.is_finite() {
                    return Err(Error::new(Kind::Validation, "guidepost_position", "A guidepost needs a finite position."));
                }
                if let Some(host) = &note.host {
                    let owner = written.get(host).filter(|b| !b.id.is_empty()).ok_or_else(conflict)?;
                    note.host = Some(owner.id.clone());
                }
            }
            let before = posts.remove(&id);
            if let Some(after) = &edit.after { posts.insert(id.clone(), after.clone()); }
            if before != edit.after {
                folder.made(|| Made::Change(Change::Guidepost { id, before, after: edit.after }));
            }
        }
        put(written, &posts);
        Ok(layout_key(&posts))
    })
}

/// Keep the signs where their owner last stood, even after a move or a stack of several signs.
/// Match guidepostLayout.ts. The detach and the owner deletion undo together.
pub(super) fn detach_deleted(folder: &Folder, written: &mut Written, owner: &str, at: Option<Card>) -> Result<(), Error> {
    let mut posts = stored(written)?;
    let mut y = at.map(|row| row.y);
    let mut changed = false;
    for (id, post) in posts.iter_mut().filter(|(_, p)| p.host.as_deref() == Some(owner)) {
        let before = Some(post.clone());
        post.host = None;
        if let Some(row) = at {
            post.x = row.x + row.w.unwrap_or(300.) + 16.;
        }
        if let Some(top) = y {
            post.y = top;
            y = Some(top + if post.expanded { 162. } else { 36. } + 16.);
        }
        changed = true;
        folder.made(|| Made::Change(Change::Guidepost { id: id.clone(), before, after: Some(post.clone()) }));
    }
    if changed { put(written, &posts); }
    Ok(())
}

/// History stores the durable host id, so no name resolution is needed during undo.
pub(super) fn restore(folder: &Folder, id: &str, value: &Option<Guidepost>) -> Result<(), Error> {
    folder.edit(|written| {
        let mut posts = stored(written)?;
        if let Some(note) = value { posts.insert(id.to_owned(), note.clone()); } else { posts.remove(id); }
        put(written, &posts);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{canvas, db};
    use api::calcifer::project::Card;

    fn project() -> (tempfile::TempDir, Folder) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(db::DB);
        db::create(&path, &db::Stored::default(), &[], &[]).unwrap();
        db::set_identity(&mut db::open(&path).unwrap(), &path, "test", "Guideposts", None).unwrap();
        let folder = Folder::at(dir.path());
        folder.edit(|doc| doc.added("hero", "", &Default::default())).unwrap();
        (dir, folder)
    }

    fn post(host: Option<&str>) -> Guidepost {
        Guidepost { text: "Review <hero>.\nThen read <missing.1> 🌿".into(), x: 110., y: -7., expanded: true, host: host.map(str::to_owned) }
    }

    fn edit(folder: &Folder, before: Option<Guidepost>, after: Option<Guidepost>) -> Result<(), Error> {
        let seen = folder.canvas_at()?.guidepost_key;
        folder.act(|| apply(folder, BTreeMap::from([("post1".into(), GuidepostEdit { before, after })]), Some(&seen))).map(drop)
    }

    #[test]
    fn standalone_attach_rename_collapse_detach_reopen_and_remove() {
        let (dir, folder) = project();
        let snapshot = folder.written().unwrap().snapshot();
        edit(&folder, None, Some(post(None))).unwrap();
        edit(&folder, Some(post(None)), Some(post(Some("hero")))).unwrap();
        assert_eq!(folder.written().unwrap().snapshot(), snapshot);
        folder.edit(|doc| doc.renamed("hero", "lead")).unwrap();
        assert_eq!(folder.canvas_at().unwrap().guideposts["post1"], post(Some("lead")));
        let closed = Guidepost { expanded: false, ..post(Some("lead")) };
        edit(&folder, Some(post(Some("lead"))), Some(closed.clone())).unwrap();
        drop(folder);
        let folder = Folder::at(dir.path());
        assert_eq!(folder.canvas_at().unwrap().guideposts["post1"], closed);
        edit(&folder, Some(closed), Some(post(None))).unwrap();
        edit(&folder, Some(post(None)), None).unwrap();
        assert!(folder.canvas_at().unwrap().guideposts.is_empty());
    }

    #[test]
    fn old_name_cannot_take_a_deleted_nodes_guidepost() {
        let (_dir, folder) = project();
        edit(&folder, None, Some(post(Some("hero")))).unwrap();
        folder.edit(|doc| { doc.removed("hero")?; doc.added("hero", "", &Default::default()) }).unwrap();
        assert_eq!(folder.canvas_at().unwrap().guideposts["post1"], post(None));
        assert!(edit(&folder, Some(post(None)), Some(post(Some("missing")))).is_err());
    }

    #[test]
    fn two_new_posts_at_the_same_spot_cannot_both_commit_from_one_layout() {
        let (_dir, folder) = project();
        let seen = folder.canvas_at().unwrap().guidepost_key;
        edit(&folder, None, Some(post(None))).unwrap();
        let other = GuidepostEdit { before: None, after: Some(post(None)) };
        assert!(folder.act(|| apply(&folder, BTreeMap::from([("post2".into(), other)]), Some(&seen))).is_err());
        assert_eq!(folder.canvas_at().unwrap().guideposts.len(), 1);
    }

    #[test]
    fn deletion_detaches_the_stack_beside_the_moved_owner() {
        let (_dir, folder) = project();
        let seen = folder.canvas_at().unwrap().guidepost_key;
        let add = GuidepostEdit { before: None, after: Some(post(Some("hero"))) };
        let edits = BTreeMap::from([("a".into(), add.clone()), ("b".into(), add)]);
        folder.act(|| apply(&folder, edits, Some(&seen))).unwrap();
        let moved = Card { x: -500., y: 300., w: Some(270.) };
        folder.edit(|written| {
            let owner = written.get("hero").unwrap().id.clone();
            detach_deleted(&folder, written, &owner, Some(moved))?;
            written.removed("hero").map(drop)
        }).unwrap();
        let posts = folder.canvas_at().unwrap().guideposts;
        assert_eq!(posts["a"], Guidepost { x: -214., y: 300., ..post(None) });
        assert_eq!(posts["b"], Guidepost { x: -214., y: 478., ..post(None) });
    }

    #[test]
    fn stale_editor_keeps_both_the_current_note_and_the_saved_layout() {
        let (_dir, folder) = project();
        let card = Card { x: 9., y: 16., w: Some(300.) };
        canvas::set(&folder, "test", BTreeMap::from([("hero".into(), Some(card))])).unwrap();
        edit(&folder, None, Some(post(None))).unwrap();
        let before = folder.canvas_at().unwrap();
        let changed = folder.act(|| {
            canvas::set(&folder, "test", BTreeMap::from([("hero".into(), Some(Card { x: 100., ..card }))]))?;
            apply(&folder, BTreeMap::from([("post1".into(), GuidepostEdit { before: None, after: Some(post(Some("hero"))) })]), Some(&before.guidepost_key))
        });
        assert!(changed.is_err());
        assert_eq!(folder.canvas_at().unwrap(), before);
    }
}
