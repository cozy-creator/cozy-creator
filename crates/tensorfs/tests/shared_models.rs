//! A folder of models that others keep, read before the origin (`VolumeOrigin::shared`), with real stores on disk.
#![cfg(feature = "net")]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tensorfs::err::Result;
use tensorfs::fetch::{Boxed, Client, Config, Fetcher, Location, Origin, SourcePolicy, VolumeOrigin, Want, LINKED};
use tensorfs::format::{Header, Model, ObjectRef, Tree};
use tensorfs::store::{ReadOnlyStore, Store, StoreWriter};

/// An origin of plain files, and what it was asked for.
struct Files(PathBuf, Mutex<Vec<String>>);

impl Origin for Files {
    fn locate<'a>(&'a self, objects: &'a [ObjectRef]) -> Boxed<'a, Result<Vec<Location>>> {
        self.1.lock().unwrap().extend(objects.iter().map(|object| object.sha256.clone()));
        Box::pin(async move { Ok(objects.iter().map(|object| Location::File(self.0.join(&object.sha256))).collect()) })
    }
}

struct Stage {
    dir: tempfile::TempDir,
    rt: tokio::runtime::Runtime,
    _writer: StoreWriter,
    store: Store,
    files: Arc<Files>,
}

impl Stage {
    fn new() -> Stage {
        let dir = tempfile::tempdir().unwrap();
        drop(Store::shared(dir.path().join("base")).unwrap());
        fs::create_dir(dir.path().join("origin")).unwrap();
        let mut writer = StoreWriter::open_exclusive(dir.path().join("store")).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = writer.store().clone();
        let files = Arc::new(Files(dir.path().join("origin"), Mutex::default()));
        Stage { rt: tokio::runtime::Runtime::new().unwrap(), _writer: writer, store, files, dir }
    }

    fn base(&self) -> PathBuf {
        self.dir.path().join("base")
    }

    fn give_origin(&self, bytes: &[u8]) -> ObjectRef {
        let object = ObjectRef::of(bytes);
        fs::write(self.files.0.join(&object.sha256), bytes).unwrap();
        object
    }

    /// `bytes` at the origin, and in the shared folder too.
    fn give(&self, bytes: &[u8]) -> ObjectRef {
        self.give_origin(bytes);
        Store::shared(self.base()).unwrap().put_bytes(bytes).unwrap()
    }

    /// A downloader as it is after a start.
    fn fetch(&self, objects: &[&ObjectRef]) -> Result<()> {
        self.fetch_as(true, objects)
    }

    /// `model`: they're a model's, and not a program's, say.
    fn fetch_as(&self, model: bool, objects: &[&ObjectRef]) -> Result<()> {
        let objects: Vec<ObjectRef> = objects.iter().map(|object| (*object).clone()).collect();
        let origin: Arc<dyn Origin> = self.files.clone();
        self.rt.block_on(async {
            let client = Client::new(SourcePolicy::default());
            let fetcher = Fetcher::new(Arc::new(self.store.clone()), client, Some(VolumeOrigin::shared(self.base())), Config::default());
            fetcher.objects(&origin, &objects, &Want { model, ..Want::default() }).await.map(drop)
        })
    }

    fn asked(&self) -> Vec<String> {
        std::mem::take(&mut *self.files.1.lock().unwrap())
    }

    /// What another process of this machine finds: an executor.
    fn reader(&self) -> ReadOnlyStore {
        ReadOnlyStore::open(self.store.root()).unwrap()
    }
}

fn large(seed: u8) -> Vec<u8> {
    (0..LINKED as usize + 4096).map(|i| (i as u8).wrapping_mul(31).wrapping_add((i >> 12) as u8) ^ seed).collect()
}

/// `path`'s bytes with one of them changed, written as an owner of the folder would: a new file under the same name.
fn damage(path: &Path) {
    let mut bytes = fs::read(path).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 1;
    let beside = path.with_extension("new");
    fs::write(&beside, bytes).unwrap();
    fs::rename(beside, path).unwrap();
}

/// Each file of a folder, with its length and time of change.
fn all(dir: &Path) -> BTreeMap<PathBuf, (u64, std::time::SystemTime)> {
    let mut found = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap().flatten() {
        let metadata = entry.metadata().unwrap();
        match metadata.is_dir() {
            true => found.extend(all(&entry.path())),
            false => drop(found.insert(entry.path(), (metadata.len(), metadata.modified().unwrap()))),
        }
    }
    found
}

#[test]
fn a_shared_file_is_linked_once_it_was_hashed_and_a_damaged_one_comes_from_the_origin() {
    let stage = Stage::new();
    let (good, bad, small) = (stage.give(&large(1)), stage.give(&large(2)), stage.give(b"a commit, a header"));
    damage(&Store::shared(stage.base()).unwrap().path(&bad).unwrap());
    let before = all(&stage.base());

    // Nothing of the folder is here for any reader until its bytes were seen to be right.
    for object in [&good, &bad, &small] {
        assert!(!stage.store.holds(object) && !stage.store.reuse(object).unwrap() && !stage.reader().inner().has_object(object).unwrap());
    }
    stage.fetch(&[&good, &bad, &small]).unwrap();
    assert_eq!(stage.asked(), [bad.sha256.clone()]);
    for (object, bytes) in [(&good, large(1)), (&bad, large(2)), (&small, b"a commit, a header".to_vec())] {
        assert!(stage.store.read(object).unwrap() == bytes && stage.reader().inner().read_document(object).unwrap() == bytes);
    }
    assert_eq!([&good, &bad, &small].map(|object| stage.store.is_link(&object.sha256)), [cfg!(unix), false, false]);
    // A snapshot in the store holds the bytes, not a second link that nobody would check.
    let snapshot = stage.store.root().join("tmp/snapshot/weights");
    stage.store.materialize(&good, &snapshot).unwrap();
    assert!(fs::symlink_metadata(&snapshot).unwrap().is_file() && fs::read(&snapshot).unwrap() == large(1));
    fs::remove_dir_all(snapshot.parent().unwrap()).unwrap();
    assert_eq!(all(&stage.base()), before, "the shared folder is only read");
    stage.fetch(&[&good]).unwrap();
    assert_eq!(stage.asked(), Vec::<String>::new());
}

/// An executor reads weights that nothing waited for by the store's word alone: a file changed under its link is absent there, so it
/// asks for it, and gets the right bytes.
#[test]
#[cfg(unix)]
fn a_shared_file_that_changed_since_is_absent_to_every_reader() {
    let stage = Stage::new();
    let object = stage.give(&large(3));
    stage.fetch(&[&object]).unwrap();
    let path = stage.store.path(&object).unwrap();
    assert!(cozytensors::store::open_blob(&path).is_ok());
    damage(&Store::shared(stage.base()).unwrap().path(&object).unwrap());

    assert!(!stage.store.holds(&object) && !stage.store.reuse(&object).unwrap());
    assert!(!stage.reader().inner().has_object(&object).unwrap());
    assert!(matches!(stage.store.read(&object), Err(tensorfs::store::Error::Absent(_))));
    assert!(matches!(stage.reader().inner().open_object(&object), Err(cozytensors::store::Error::Absent(_))));
    assert_eq!(cozytensors::store::open_blob(&path).unwrap_err().kind(), std::io::ErrorKind::NotFound);
    stage.fetch(&[&object]).unwrap();
    assert_eq!(stage.asked(), [object.sha256.clone()]);
    assert!(stage.store.read(&object).unwrap() == large(3) && !stage.store.is_link(&object.sha256));
}

#[test]
fn a_folder_that_isnt_there_is_said_and_nothing_is_downloaded_in_its_place() {
    let stage = Stage::new();
    let object = stage.give(&large(4));
    let away = stage.dir.path().join("away");
    fs::rename(stage.base(), &away).unwrap();
    let why = stage.fetch(&[&object]).unwrap_err().to_string();
    assert!(why.contains("The folder of shared models (machine.base_store) can't be read"), "{why}");
    assert_eq!(stage.asked(), Vec::<String>::new());

    // There again, it's read again, and a link made before goes on without another look at its bytes.
    fs::rename(&away, stage.base()).unwrap();
    stage.fetch(&[&object]).unwrap();
    fs::rename(stage.base(), &away).unwrap();
    assert!(!stage.store.holds(&object) || cfg!(not(unix)));
    fs::rename(&away, stage.base()).unwrap();
    assert!(stage.store.holds(&object) && stage.store.read(&object).unwrap() == large(4));
    assert_eq!(stage.asked(), Vec::<String>::new());
}

/// What isn't a model's never waits for the folder and is never a link into it.
#[test]
#[cfg(unix)]
fn a_folder_that_hangs_stops_only_models() {
    let stage = Stage::new();
    let (program, record, weights) = (stage.give(&large(11)), stage.give(b"a record"), stage.give(&large(12)));
    stage.fetch_as(false, &[&program]).unwrap();
    assert!(stage.asked() == [program.sha256.clone()] && !stage.store.is_link(&program.sha256));

    // Whoever reads this waits until somebody writes it.
    let format = stage.base().join("format");
    let kept = fs::read(&format).unwrap();
    fs::remove_file(&format).unwrap();
    assert!(std::process::Command::new("mkfifo").arg(&format).status().unwrap().success());
    let other = stage.give_origin(&large(13));
    stage.fetch_as(false, &[&other, &record]).unwrap();
    assert!(stage.store.holds(&other) && stage.store.holds(&record));
    std::thread::scope(|scope| {
        let refused = scope.spawn(|| stage.fetch(&[&weights]).unwrap_err().to_string());
        // The look at the folder is given up on; only then is it let go, or the runtime would wait for it.
        while !refused.is_finished() {
            std::thread::sleep(Duration::from_millis(50));
        }
        fs::write(&format, &kept).unwrap();
        let why = refused.join().unwrap();
        assert!(why.contains("doesn't answer"), "{why}");
    });
    assert!(!stage.asked().contains(&weights.sha256));
    fs::remove_file(&format).unwrap();
    fs::write(&format, &kept).unwrap();
    stage.fetch(&[&weights]).unwrap();
    assert!(stage.store.is_link(&weights.sha256));
}

/// What a person brings, or a run makes, is this store's own file, whatever the shared folder has.
#[test]
fn what_is_put_is_the_stores_own() {
    let stage = Stage::new();
    let bytes = [large(5), large(6), large(7)];
    let [put, expected, named] = [&bytes[0], &bytes[1], &bytes[2]].map(|bytes| stage.give(bytes));
    stage.fetch(&[&put, &expected, &named]).unwrap();
    stage.store.put_bytes(&bytes[0]).unwrap();
    drop(stage.store.put_pinned(&bytes[1][..], Some(&expected)).unwrap());
    stage.store.own(&named).unwrap();
    fs::remove_dir_all(stage.base()).unwrap();
    for (object, bytes) in [&put, &expected, &named].into_iter().zip(&bytes) {
        assert!(!stage.store.is_link(&object.sha256) && stage.store.read(object).unwrap() == *bytes);
    }
}

/// `weights` as the model `name`, its header and commit put by `store`.
fn model(store: &Store, name: &str, weights: &[&ObjectRef]) -> (ObjectRef, ObjectRef) {
    let header = store.put_bytes(&Header::new(weights.iter().map(|object| (*object).clone()).collect(), None, vec![], BTreeMap::new()).unwrap().to_cbor().unwrap()).unwrap();
    let tree = store.put_tree(&Tree::of("bf16", header.clone(), &BTreeMap::new()).unwrap()).unwrap();
    store
        .update_ref(name, |_| {
            let mut model = Model::new(name);
            model.set_lane("1", "bf16", tree.clone());
            Some(model)
        })
        .unwrap();
    (header, tree)
}

#[test]
fn no_state_of_the_shared_folder_stops_a_deletion_here() {
    for gone in [false, true] {
        let stage = Stage::new();
        let base = Store::shared(stage.base()).unwrap();
        let (shared, came) = (stage.give(&large(8)), stage.give(&large(10)));
        damage(&base.path(&came).unwrap());
        let (header, tree) = model(&base, "org/shared", &[&shared, &came]);
        for object in [&header, &tree] {
            fs::copy(base.path(object).unwrap(), stage.files.0.join(&object.sha256)).unwrap();
        }
        stage.fetch(&[&header, &tree, &shared, &came]).unwrap();
        stage
            .store
            .update_ref("org/shared", |_| {
                let mut model = Model::new("org/shared");
                model.set_lane("1", "bf16", tree.clone());
                Some(model)
            })
            .unwrap();
        let mine = stage.store.put_bytes(&large(9)).unwrap();
        let unused = stage.store.put_bytes(b"nothing names it").unwrap();
        model(&stage.store, "org/mine", &[&mine]);
        for object in [&header, &tree] {
            damage(&base.path(object).unwrap());
        }
        let refs = stage.base().join("refs/org/shared.json");
        fs::write(&refs, b"{").unwrap();
        drop(base);
        if gone {
            fs::remove_dir_all(stage.base()).unwrap();
        }

        let removed = stage.store.remove_cached_model("org/mine").unwrap();
        assert!(removed.removed && removed.cache_bytes_removed > mine.length && !stage.store.holds(&mine));
        stage.store.collect_garbage(1, Duration::ZERO).unwrap();
        assert!(!stage.store.holds(&unused) && stage.store.holds(&came));
        let before = (!gone).then(|| all(&stage.base()));
        // The shared model goes too, whole: of its weights only what came from the origin was this store's.
        let removed = stage.store.remove_cached_model("org/shared").unwrap();
        assert!(removed.removed && removed.cache_bytes_removed > came.length && removed.cache_bytes_removed < 2 * LINKED || cfg!(not(unix)));
        for object in [&header, &tree, &shared, &came] {
            assert!(fs::symlink_metadata(stage.store.path(object).unwrap()).is_err());
        }
        assert_eq!((!gone).then(|| all(&stage.base())), before, "nothing of the shared folder goes");
    }
}

/// Materializing linked files into this store's own files (`Store::own` / `Store::own_objects`):
/// 1. Refuses cleanly when copying linked blobs would breach the model free-space floor (`share_disk`).
/// 2. Holds in-flight copied blobs against concurrent GC until `Owned::commit()` (after `update_ref`).
/// 3. Immediately reverts any blobs already copied when a multi-blob copy fails halfway.
#[test]
#[cfg(unix)]
fn owning_linked_blobs_respects_model_headroom_pins_against_gc_and_cleans_up_on_halfway_failure() {
    // 1. Model headroom refusal: `own` and `own_objects` must respect `models_leave()`.
    {
        let stage = Stage::new();
        let (a, b) = (stage.give(&large(21)), stage.give(&large(22)));
        stage.fetch(&[&a, &b]).unwrap();
        assert!(stage.store.is_link(&a.sha256) && stage.store.is_link(&b.sha256));

        let free = platform::durable::space(stage.store.root()).unwrap().free;
        // Leave enough free room for one linked blob, NOT for both together.
        let one_and_a_half = a.length + b.length / 2;
        stage.store.share_disk(free.saturating_sub(one_and_a_half), Duration::MAX, |_| true);
        let refused = stage.store.own_objects(&[a.clone(), b.clone()]);
        assert!(matches!(refused, Err(tensorfs::store::Error::Low { .. })), "expected Low for combined linked size");
        // Neither blob was copied before the refusal.
        assert!(stage.store.is_link(&a.sha256) && !stage.store.owns(&a));
        assert!(stage.store.is_link(&b.sha256) && !stage.store.owns(&b));

        // Direct `Store::own` also refuses when a single blob breaches `models_leave()`.
        let tighter = Stage::new();
        let single = tighter.give(&large(23));
        tighter.fetch(&[&single]).unwrap();
        let free = platform::durable::space(tighter.store.root()).unwrap().free;
        tighter.store.share_disk(free, Duration::MAX, |_| true);
        assert!(matches!(tighter.store.own(&single), Err(tensorfs::store::Error::Low { .. })));
        assert!(tighter.store.is_link(&single.sha256) && !tighter.store.owns(&single));
    }

    // 2. Concurrent GC protection: copied blobs stay pinned until `Owned::commit` (after `update_ref`).
    {
        let stage = Stage::new();
        let (a, b) = (stage.give(&large(24)), stage.give(&large(25)));
        let header = stage
            .store
            .put_bytes(&Header::new(vec![a.clone(), b.clone()], None, vec![], BTreeMap::new()).unwrap().to_cbor().unwrap())
            .unwrap();
        stage.fetch(&[&a, &b]).unwrap();
        assert!(stage.store.is_link(&a.sha256) && stage.store.is_link(&b.sha256));

        // Nothing references `header`, `a`, or `b` in any ref or use yet.
        let owned = stage.store.own_objects(&[header.clone(), a.clone(), b.clone()]).unwrap();
        assert!(stage.store.owns(&a) && stage.store.owns(&b) && stage.store.owns(&header));

        // Aggressive GC right before `update_ref` must NOT delete in-flight copied blobs or header.
        stage.store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(stage.store.owns(&a) && stage.store.owns(&b) && stage.store.owns(&header));

        let (tree, tree_pin) = stage
            .store
            .put_tree_pinned(&Tree::of("bf16", header.clone(), &BTreeMap::new()).unwrap())
            .unwrap();
        stage.store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(stage.store.owns(&tree));

        stage
            .store
            .update_ref("local/pinned", |_| {
                let mut m = Model::new("local/pinned");
                m.add_checkpoint(tree.clone());
                Some(m)
            })
            .unwrap();
        owned.commit();
        drop(tree_pin);

        fs::remove_dir_all(stage.base()).unwrap();
        stage.store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(stage.store.read(&a).unwrap() == large(24) && stage.store.read(&b).unwrap() == large(25));
    }

    // 3. Halfway failure cleanup: blobs copied before a later blob fails are reverted immediately.
    {
        let stage = Stage::new();
        let mut blobs = [stage.give(&large(26)), stage.give(&large(27))];
        blobs.sort();
        let [first, second] = blobs;
        stage.fetch(&[&first, &second]).unwrap();
        assert!(stage.store.is_link(&first.sha256) && stage.store.is_link(&second.sha256));

        // Corrupt `second` in the shared folder so `first` copies fine and `second` fails halfway.
        damage(&Store::shared(stage.base()).unwrap().path(&second).unwrap());
        assert!(stage.store.own_objects(&[first.clone(), second.clone()]).is_err());
        assert!(!stage.store.owns(&first), "first blob must not remain as an orphaned own file");
        assert!(stage.store.is_link(&first.sha256), "first blob is reverted back to its 0-byte link");
        assert!(!stage.store.owns(&second));

        // Dropping an uncommitted `Owned` guard after copying also reverts every newly copied file.
        let stage = Stage::new();
        let only = stage.give(&large(28));
        stage.fetch(&[&only]).unwrap();
        let owned = stage.store.own_objects(std::slice::from_ref(&only)).unwrap();
        assert!(stage.store.owns(&only));
        drop(owned);
        assert!(!stage.store.owns(&only) && stage.store.is_link(&only.sha256));

        // When `restore_link` cannot restore the symlink, fallback `discard` must respect active
        // `Hold`s / `StorePin`s / leases and only discard unheld blobs.
        let stage = Stage::new();
        let (held_blob, unheld_blob) = (stage.give(&large(29)), stage.give(&large(30)));
        stage.fetch(&[&held_blob, &unheld_blob]).unwrap();
        let owned = stage.store.own_objects(&[held_blob.clone(), unheld_blob.clone()]).unwrap();
        let external_hold = stage.store.hold(std::slice::from_ref(&held_blob)).unwrap();
        let tmp = stage.store.root().join("tmp");
        let tmp_aside = stage.store.root().join("tmp-aside");
        fs::rename(&tmp, &tmp_aside).unwrap();
        drop(owned);
        fs::rename(&tmp_aside, &tmp).unwrap();
        assert!(
            stage.store.owns(&held_blob) && stage.store.read(&held_blob).unwrap() == large(29),
            "active Hold must protect blob when restore_link fails and discard fallback runs"
        );
        assert!(
            !stage.store.owns(&unheld_blob) && !stage.store.holds(&unheld_blob),
            "unheld blob must still be discarded when restore_link fails"
        );
        drop(external_hold);
    }
}
