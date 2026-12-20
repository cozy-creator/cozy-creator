//! Retained file trees: a run's native inputs, a result's bytes, each a `api::tree` document
//! and its files. One use in the machine's store, named by its owner, keeps the document and every
//! file past a restart; the machine holds them while it runs (`Objects::sweep`).
use std::{collections::BTreeMap, io};

use api::tree::{self, Member};

use crate::{execution::Engine, storage};
use tensorfs::format::ObjectRef;
use tensorfs::store::StorePin;

/// A held tree: its hold's id, its document and the bytes of its files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tree {
    pub hold: String,
    pub manifest: ObjectRef,
    pub content: u64,
}

/// The use that keeps `owner`'s tree.
pub(crate) fn name(owner: &str) -> String {
    tensorfs::sha256::hex_digest(owner.as_bytes())
}

/// A tree's document for `files`.
pub(crate) fn document(files: &BTreeMap<String, ObjectRef>) -> Vec<u8> {
    let member = |o: &ObjectRef| Member { length: o.length, sha256: o.sha256.clone(), executable: false };
    tree::document(&files.iter().map(|(path, o)| (path.clone(), member(o))).collect())
}

/// A tree document's files, by path.
pub(crate) fn parse(bytes: &[u8]) -> io::Result<BTreeMap<String, ObjectRef>> {
    let files = tree::parse(bytes)?.into_iter();
    Ok(files.map(|(path, Member { length, sha256, .. })| (path, ObjectRef { sha256, length })).collect())
}

/// A run's products use its admitted store even on background execution threads.
#[allow(dead_code)]
pub(crate) fn put_for(engine: &Engine, run: &str, owner: &str, files: BTreeMap<String, ObjectRef>) -> io::Result<Tree> {
    put_for_pinned(engine, run, owner, files).map(|(tree, _pin)| tree)
}

/// Same as [`put_for`], returning an RAII [`StorePin`] protecting the newly admitted manifest,
/// every referenced file, and the `uses/<owner_hash>` lane until the caller durably roots them.
/// Returns `None` in encrypted fallback mode where blobs live in the sealed vault.
pub(crate) fn put_for_pinned(
    engine: &Engine,
    run: &str,
    owner: &str,
    files: BTreeMap<String, ObjectRef>,
) -> io::Result<(Tree, Option<StorePin>)> {
    if engine.private_storage(run)?.is_none() && engine.is_encrypted_fallback() {
        let doc = document(&files);
        let manifest = engine.put_run_object(Some(run), &doc[..], None)?;
        let scope = engine.active_scope()?;
        for file in files.values() {
            if !scope.has_sealed(&file.sha256) {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("object {} is absent", file.id()),
                ));
            }
        }
        return Ok((
            Tree {
                hold: format!("tree-{}", name(owner)),
                manifest,
                content: files.values().map(|f| f.length).sum(),
            },
            None,
        ));
    }
    let store = engine.store_for(run)?;
    let (tree, pin) = put_in(&store, owner, files)?;
    Ok((tree, Some(pin)))
}

fn put_in(store: &storage::Store, owner: &str, files: BTreeMap<String, ObjectRef>) -> io::Result<(Tree, StorePin)> {
    put_in_with_hook(store, owner, files, || {})
}

fn put_in_with_hook(
    store: &storage::Store,
    owner: &str,
    files: BTreeMap<String, ObjectRef>,
    after_manifest_put: impl FnOnce(),
) -> io::Result<(Tree, StorePin)> {
    let use_name = name(owner);
    let (manifest, mut pin) = store
        .put_pinned(&document(&files)[..], None)
        .map_err(storage::io_error)?;
    after_manifest_put();
    let mut roots = vec![manifest.clone()];
    for file in files.values() {
        let Some(file_pin) = store.pin_if_present(file).map_err(storage::io_error)? else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("object {} is absent", file.id()),
            ));
        };
        pin.absorb(file_pin);
        if !roots.contains(file) {
            roots.push(file.clone());
        }
    }
    let use_pin = store.pin_digest(&use_name).map_err(storage::io_error)?;
    pin.absorb(use_pin);
    store.used(&use_name, &roots).map_err(storage::io_error)?;
    Ok((
        Tree {
            hold: format!("tree-{use_name}"),
            manifest,
            content: files.values().map(|f| f.length).sum(),
        },
        pin,
    ))
}

/// A held tree's document and files, when its document is still here.
pub(crate) fn roots_for(engine: &Engine, manifest: &ObjectRef) -> Option<Vec<ObjectRef>> {
    let bytes = engine.read_run_object(None, manifest).ok()?;
    let files = parse(&bytes).ok()?;
    let mut roots = vec![manifest.clone()];
    roots.extend(files.into_values().filter(|file| file != manifest));
    Some(roots)
}

#[cfg(test)]
mod pin_regression_tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::time::Duration;
    use tensorfs::store::StoreWriter;

    #[test]
    fn put_in_survives_gc_between_manifest_put_and_used_then_reclaims_after_pin_drop() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = StoreWriter::open_exclusive(dir.path().join("store")).unwrap();
        writer.complete_reconciliation(&BTreeSet::new(), &BTreeSet::new()).unwrap();
        let store = writer.store().clone();

        let payload = vec![0x77u8; 32 << 10];
        let (file_obj, file_pin) = store.put_bytes_pinned(&payload).unwrap();
        let (tree, tree_pin) = put_in_with_hook(
            &store,
            "owner:tree-gc-test",
            [("payload".to_string(), file_obj.clone())].into(),
            || { let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap(); },
        ).expect("put_in must survive GC between manifest put and store.used");

        drop(file_pin);
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(store.read(&file_obj).unwrap(), payload);
        assert!(store.holds(&tree.manifest));
        assert!(store.root().join("uses").join(name("owner:tree-gc-test")).is_file());

        drop(tree_pin);
        let freed = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(freed.bytes >= file_obj.length + tree.manifest.length);
        assert!(!store.holds(&file_obj) && !store.holds(&tree.manifest));
    }
}
