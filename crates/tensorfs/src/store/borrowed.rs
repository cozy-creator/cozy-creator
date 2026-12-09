//! Read-only sharing of an already-authorized source store. Liveness pins only the
//! authorized borrowed object digests with a `Hold` (releasing the shared `gc.lock` fence
//! immediately so GC on the source store is never stalled), never writing uses, refs, or the
//! caller's private derived identity into the source store.
use std::{collections::BTreeMap, fs::File, path::PathBuf, sync::Arc};

use super::{invalid, retention, Error, ObjectRef, Result, Store};

#[derive(Clone, Debug)]
pub struct BorrowedObjects(Arc<ReadOnly>);

#[derive(Debug)]
struct ReadOnly {
    store: Store,
    objects: BTreeMap<String, ObjectRef>,
    // One hold file pinning only the borrowed public digests; drops & unlinks on release.
    _hold: Option<Arc<retention::Hold>>,
}

impl Store {
    /// Borrow only objects the caller has already authorized as public. Opens are read-only
    /// and lazy; pins only the borrowed digests via a hold (releasing the shared GC fence
    /// immediately) and writes no uses, refs or caller identity into the source store.
    pub fn borrow_objects(&self, objects: &[ObjectRef]) -> Result<BorrowedObjects> {
        let _fence = (!objects.is_empty()).then(|| retention::acquire(self)).transpose()?;
        let mut selected = BTreeMap::new();
        for object in objects {
            if let Some(old) = selected.insert(object.sha256.clone(), object.clone()) {
                if old != *object {
                    return Err(invalid(self.root(), "borrowed object has conflicting lengths"));
                }
            }
            // Validate admission and length without touching its use metadata. This temporary
            // descriptor closes immediately; the hold created under `_fence` protects later opens.
            drop(self.file(object)?);
        }
        let hold = (!selected.is_empty())
            .then(|| retention::Hold::new(self, selected.keys().cloned()))
            .transpose()?;
        Ok(BorrowedObjects(Arc::new(ReadOnly { store: self.clone(), objects: selected, _hold: hold })))
    }
}

impl BorrowedObjects {
    pub(super) fn holds(&self, object: &ObjectRef) -> bool {
        self.0.objects.get(&object.sha256) == Some(object)
    }

    pub(super) fn file(&self, object: &ObjectRef) -> Result<File> {
        if !self.holds(object) { return Err(Error::Absent(object.sha256.clone())); }
        self.0.store.file(object)
    }

    pub(super) fn path(&self, object: &ObjectRef) -> Option<PathBuf> {
        self.holds(object).then(|| self.0.store.object_path(&object.sha256))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_objects_pins_via_hold_without_blocking_source_gc() {
        let dir = tempfile::tempdir().unwrap();
        let source = Store::open(dir.path()).unwrap();
        let borrowed_obj = source.put_bytes(b"public-shared-weights").unwrap();
        let other_obj = source.put_bytes(b"unrelated-evictable-weights").unwrap();
        source.used(&other_obj.sha256, [&other_obj]).unwrap();

        let borrowed = source.borrow_objects(std::slice::from_ref(&borrowed_obj)).unwrap();

        // Source store's `gc.lock` MUST NOT be held while `BorrowedObjects` is alive:
        // exclusive GC must be acquirable immediately without stalling.
        let gc = retention::try_collect(&source).unwrap();
        assert!(
            gc.is_some(),
            "BorrowedObjects must not hold source gc.lock across its lifetime"
        );
        // Borrowed digest IS pinned as a root via Hold, and no uses/refs were written for it.
        let roots = source.roots().unwrap();
        assert!(roots.contains(&borrowed_obj.sha256), "borrowed object must be pinned by Hold");
        assert!(!source.root().join("uses").join(&borrowed_obj.sha256).exists());
        drop(gc);

        // Dropping `BorrowedObjects` cleans up its hold file and unpins the digest.
        drop(borrowed);
        let _gc = retention::exclusive(&source).unwrap();
        assert!(!source.roots().unwrap().contains(&borrowed_obj.sha256));
    }
}
