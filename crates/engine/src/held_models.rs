//! The models this machine's store holds, for Status: each local model (`local/<name>`) and
//! each Hub checkpoint it pulled (cached Hub refs), with what it weighs. A listing is read
//! again after model work, eviction, a changed model set or a substantial disk change, not
//! every status poll. A header alone is listed as partial until its whole closure is cached.
use crate::api::v1;
use crate::origin::Machine;
use crate::storage::{self, Store};
use std::{
    collections::{BTreeMap, HashMap},
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, atomic::{AtomicU64, Ordering}},
    time::SystemTime,
};
use tensorfs::format::{newest_first, Header, Model, ObjectRef, Tree, TABLE_INDEX_PATH};
use tensorfs::store::ReadOnlyStore;

#[derive(Clone, Default, PartialEq, Debug)]
pub(crate) struct Listing {
    pub models: Vec<v1::Model>,
    /// Every held model's bytes together, shared content counted once.
    pub bytes: u64,
}

/// A Hub checkpoint this machine pulled: `tree`, `model`'s `release` in `lane` (an empty
/// release: a checkpoint by hash). The store's ref of the model records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pulled {
    pub model: String,
    pub release: String,
    pub lane: String,
    pub tree: ObjectRef,
}

impl Pulled {
    /// Names the pull in the store: `model`'s ref, a cache TensorFS may expire. The tree
    /// must be here. One the ref already names writes nothing. A `local/` name is its owner's to give, never a pull's.
    pub(crate) fn record(&self, store: &Store) -> io::Result<()> {
        let held = store.get_ref(&self.model).map_err(storage::io_error)?;
        if held.as_ref().is_some_and(|model| entries(model).any(|(release, _, tree)| release == self.release && *tree == self.tree)) {
            return Ok(());
        }
        if storage::is_local(&self.model) {
            return Err(io::Error::new(io::ErrorKind::PermissionDenied, format!("{} names a model of this machine's own, not one of a Hub's", self.model)));
        }
        store
            .update_ref(&self.model, |old| {
                let mut model = old.unwrap_or_else(|| Model::new(&self.model));
                match self.release.is_empty() {
                    true => model.add_checkpoint(self.tree.clone()),
                    false => model.set_lane(&self.release, &self.lane, self.tree.clone()),
                }
                Some(model)
            })
            .map(drop)
            .map_err(storage::io_error)
    }

    /// The Hub checkpoint whose header is `header`, as this machine pulled it; None for one never
    /// pulled. Prefers the newest release / commit attaching `tables/index.json` when multiple
    /// commits share the same immutable `.cozytensors` header.
    pub(crate) fn of(store: &Store, header: &ObjectRef) -> io::Result<Option<Pulled>> {
        let mut fallback: Option<Pulled> = None;
        for model in store.refs_best_effort().map_err(storage::io_error)? {
            if model.name.starts_with("local/") {
                continue;
            }
            let releases = newest_first(model.releases.iter(), |r| r.version.as_str());
            let candidates = releases
                .into_iter()
                .flat_map(|r| {
                    r.lanes
                        .iter()
                        .map(move |(lane, tree)| (r.version.as_str(), Some(lane.as_str()), tree))
                })
                .chain(model.checkpoints.iter().rev().map(|tree| ("", None, tree)));
            for (release, lane, tree) in candidates {
                let Ok(parsed) = store.tree(tree) else {
                    continue;
                };
                if parsed.header().is_ok_and(|(_, h)| h == header) {
                    let has_tables = parsed
                        .repo_files()
                        .any(|(path, _)| path == TABLE_INDEX_PATH);
                    let lane = lane.map_or(parsed.lane, str::to_owned);
                    let found = Pulled {
                        model: model.name.clone(),
                        release: release.to_string(),
                        lane,
                        tree: tree.clone(),
                    };
                    if has_tables {
                        return Ok(Some(found));
                    }
                    if fallback.is_none() {
                        fallback = Some(found);
                    }
                }
            }
        }
        Ok(fallback)
    }
}

/// Each checkpoint `model` records: (its release, empty for none; its lane there; the checkpoint).
fn entries(model: &Model) -> impl Iterator<Item = (&str, Option<&str>, &ObjectRef)> {
    let released = model.releases.iter().flat_map(|r| r.lanes.iter().map(|(lane, tree)| (r.version.as_str(), Some(lane.as_str()), tree)));
    released.chain(model.checkpoints.iter().map(|tree| ("", None, tree)))
}

/// Each model's rows: model, release, lane, header, tree.
type Seen = Vec<(String, String, String, ObjectRef, ObjectRef)>;

#[derive(PartialEq, Eq)]
struct Stamp {
    free: u64,
    changed: u64,
    evicted: Option<SystemTime>,
}

static CHANGED: AtomicU64 = AtomicU64::new(0);
static LAST: Mutex<Option<(PathBuf, Seen, Stamp, Listing)>> = Mutex::new(None);

/// Refresh model metadata after completed, failed or canceled model work, not every progress tick.
pub(crate) fn changed() {
    CHANGED.fetch_add(1, Ordering::AcqRel);
}

/// A pull or import refreshes the final inventory even when it failed or was canceled.
pub(crate) struct ModelChange;

impl Drop for ModelChange {
    fn drop(&mut self) { changed(); }
}

/// What moves once the models held under `root` are to be read again.
pub(crate) fn news(root: &Path) -> (u64, u64) {
    (CHANGED.load(Ordering::Acquire), moved(root))
}

/// Where the disk under `root` stands, in hundredths of it free.
fn moved(root: &Path) -> u64 {
    platform::durable::space(root).map_or(0, |space| space.free / (space.total / 100).max(1))
}

/// `listing` with when each of its models was last read: its checkpoints' records of use in the store at `root`, which a run's opening
/// one touches (`Store::used`).
fn last_used(root: &Path, seen: &Seen, mut listing: Listing) -> Listing {
    let at = |object: &ObjectRef| {
        let at = std::fs::metadata(root.join("uses").join(&object.sha256)).and_then(|record| record.modified()).ok()?;
        Some(at.duration_since(SystemTime::UNIX_EPOCH).ok()?.as_millis() as i64)
    };
    for (name, _, _, header, tree) in seen {
        if let Some(model) = listing.models.iter_mut().find(|model| model.model == *name) {
            model.used_ms = [at(header), at(tree)].into_iter().flatten().fold(model.used_ms, i64::max);
        }
    }
    listing
}

/// `store`'s held models, and of what each lacks what `drive`, the machine's NFS drive, holds (cl-1282); none while it cannot be
/// read.
pub(crate) fn listing(store: &Store, drive: Option<&Arc<Machine>>) -> Listing {
    let root = store.root();
    if !root.join("format").is_file() {
        return Listing::default();
    }
    let changed = CHANGED.load(Ordering::Acquire);
    let read = ReadOnlyStore::open(root).map_err(storage::io_error).and_then(|ro| Ok((seen(&ro)?, ro)));
    let (now, ro) = match read {
        Ok(read) => read,
        Err(error) => {
            tracing::warn!("held models unreadable: {error}");
            return Listing::default();
        }
    };
    let evicted = std::fs::metadata(ro.root().join("uses").join(".evicted")).and_then(|m| m.modified()).ok();
    let stamp = Stamp { free: moved(root), changed, evicted };
    let mut last = LAST.lock().unwrap();
    if let Some((at, was, then, listing)) = last.as_ref() {
        if at == root && *was == now && *then == stamp {
            return last_used(root, was, listing.clone());
        }
    }
    let listing = list(Some(store), &ro, &now, drive).unwrap_or_else(|error| {
        tracing::warn!("held models unreadable: {error}");
        Listing::default()
    });
    let shown = last_used(root, &now, listing.clone());
    *last = Some((root.into(), now, stamp, listing));
    shown
}

/// The models in the store at `root`, only read, for a computer whose machine doesn't run: which parts of a partial one are here isn't
/// said (cl-1857).
pub fn held_models(root: &Path) -> Vec<v1::Model> {
    let read = || -> io::Result<Listing> {
        let ro = ReadOnlyStore::open(root).map_err(storage::io_error)?;
        let seen = seen(&ro)?;
        Ok(last_used(root, &seen, list(None, &ro, &seen, None)?))
    };
    read().map_or_else(|error| { tracing::warn!("held models unreadable: {error}"); vec![] }, |listing| listing.models)
}

fn ro_holds(ro: &ReadOnlyStore, obj: &ObjectRef) -> bool {
    ro.inner().blob_path(&obj.sha256).ok().is_some_and(|p| std::fs::metadata(p).is_ok_and(|m| m.len() == obj.length))
}

fn seen(ro: &ReadOnlyStore) -> std::io::Result<Seen> {
    let mut seen = Seen::new();
    let Ok(orgs) = std::fs::read_dir(ro.root().join("refs")) else { return Ok(seen) };
    for path in orgs.flatten().map(|e| e.path()).filter(|p| p.is_dir())
        .flat_map(|org| std::fs::read_dir(org).into_iter().flatten().flatten().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
    {
        let Some(model) = std::fs::read(&path).ok().and_then(|b| Model::from_json(&b).ok()) else { continue };
        for (release, lane, reference) in entries(&model) {
            let read = ro.inner().blob_path(&reference.sha256).map_err(|e| storage::io_error(e.into())).and_then(std::fs::read);
            let Some(tree) = read.ok().and_then(|bytes| Tree::from_json(&bytes).ok()) else { continue };
            let Ok((_, header)) = tree.header() else { continue };
            if ro_holds(ro, header) {
                seen.push((model.name.clone(), release.into(), lane.unwrap_or(&tree.lane).into(), header.clone(), reference.clone()));
            }
        }
    }
    seen.sort();
    Ok(seen)
}

fn list(store: Option<&Store>, ro: &ReadOnlyStore, seen: &Seen, drive: Option<&Arc<Machine>>) -> std::io::Result<Listing> {
    let mut closures: BTreeMap<&str, Vec<ObjectRef>> = BTreeMap::new();
    let mut holders: HashMap<ObjectRef, usize> = HashMap::new();
    let mut models: Vec<v1::Model> = vec![];
    for (model, release, lane, header, tree) in seen {
        let parsed = ro.inner().blob_path(&header.sha256).map_err(|e| storage::io_error(e.into()))
            .and_then(std::fs::read).ok().and_then(|b| Header::from_cbor(&b).ok());
        let mut closure: Vec<ObjectRef> = std::iter::once(header.clone()).chain(parsed.iter().flat_map(|h| h.objects().cloned())).collect();
        closure.sort(); closure.dedup();
        let bytes = closure.iter().map(|o| o.length).sum();
        let (held, absent): (Vec<ObjectRef>, Vec<ObjectRef>) = closure.into_iter().partition(|o| ro_holds(ro, o));
        let (complete, held_bytes) = (absent.is_empty(), held.iter().map(|o| o.length).sum());
        let near = |absent: &[ObjectRef]| drive.filter(|_| !absent.is_empty()).map_or(0, |drive| drive.near(absent));
        let drive_bytes = near(&absent);
        let components = store.zip(parsed.as_ref()).filter(|_| !complete).map_or(vec![], |(store, parsed)| {
            let files = storage::repo_files_of_id(store, &tree.id(), header);
            parsed.components().iter().map(|component| {
                let chunks = storage::chunks_with_tables(store, &header.sha256, parsed, files.as_ref(), std::slice::from_ref(&component.name)).objects;
                let absent: Vec<ObjectRef> = chunks.iter().filter(|o| !ro_holds(ro, o)).cloned().collect();
                let bytes = |objects: &[ObjectRef]| objects.iter().map(|o| o.length).sum();
                v1::ReadComponent { name: component.name.clone(), bytes: bytes(&chunks), missing: bytes(&absent), drive: near(&absent) }
            }).collect()
        });
        let entry = closures.entry(model).or_default();
        for object in held { if !entry.contains(&object) { entry.push(object); } }
        if models.last().is_none_or(|m| m.model != *model) {
            models.push(v1::Model { model: model.clone(), ..Default::default() });
        }
        let (precision, role) = parsed.as_ref().map_or_else(
            || (String::new(), "unknown".into()),
            |p| (crate::precision::Profile::of(p).family, p.model_role().to_owned()),
        );
        models.last_mut().expect("pushed").checkpoints.push(v1::Checkpoint {
            release: release.clone(),
            lane: lane.clone(),
            precision,
            manifest: header.id(),
            role,
            complete: Some(complete),
            tree: tree.id(),
            bytes,
            held_bytes,
            drive_bytes,
            components,
        });
    }
    for objects in closures.values() {
        for object in objects {
            *holders.entry(object.clone()).or_default() += 1;
        }
    }
    for model in &mut models {
        let objects = &closures[model.model.as_str()];
        model.total_bytes = objects.iter().map(|o| o.length).sum();
        model.unique_bytes = objects.iter().filter(|o| holders[*o] == 1).map(|o| o.length).sum();
    }
    Ok(Listing { models, bytes: holders.keys().map(|o| o.length).sum() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfs::format::{Header, Tree};

    #[test]
    fn header_only_partial_and_complete_downloads_are_distinct() {
        let root = tempfile::tempdir().unwrap();
        let mut writer = tensorfs::store::StoreWriter::open_exclusive(root.path()).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = writer.store().clone();
        let first = ObjectRef::of(b"first weights");
        let second = ObjectRef::of(b"second weights");
        let header = Header::new(vec![first.clone(), second.clone()], None, vec![], Default::default()).unwrap();
        let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let tree = store.put_tree(&Tree::of("bf16", header.clone(), &Default::default()).unwrap()).unwrap();
        store.update_ref("test/model", |_| {
            let mut model = Model::new("test/model");
            model.set_lane("1", "bf16", tree.clone());
            Some(model)
        }).unwrap();
        let before = listing(&store, None);
        assert_eq!(before.models[0].checkpoints[0].complete, Some(false));
        assert_eq!(before.bytes, header.length);

        // A failed/canceled pull may have left useful bytes. Its exit invalidates the cache
        // even when the object is much smaller than the disk-percentage threshold.
        let interrupted = || -> Result<(), ()> {
            let _inventory = ModelChange;
            store.put_bytes(b"first weights").unwrap();
            Err(())
        };
        assert!(interrupted().is_err());
        let partial = listing(&store, None);
        assert_eq!(partial.models[0].checkpoints[0].complete, Some(false));
        assert_eq!(partial.bytes, header.length + first.length);

        {
            let _inventory = ModelChange;
            store.put_bytes(b"second weights").unwrap();
        }
        let complete = listing(&store, None);
        assert_eq!(complete.models[0].checkpoints[0].complete, Some(true));
        assert_eq!(complete.bytes, header.length + first.length + second.length);
    }

    /// Of a checkpoint held in part it's said which parts are here: a call that reads one of them fetches nothing (cl-1763).
    #[test]
    fn a_checkpoint_held_in_part_says_which_parts() {
        use tensorfs::format::{Body, ClassRef, Component, Config, Dtype, Location, Tensor};
        let root = tempfile::tempdir().unwrap();
        let mut writer = tensorfs::store::StoreWriter::open_exclusive(root.path()).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = writer.store().clone();
        let here = store.put_bytes(&[1; 64]).unwrap();
        let away = ObjectRef::of(&[2; 64]);
        let part = |name: &str, chunk| Component {
            name: name.into(), class: ClassRef::new("diffusers", "0", "Model"), config: Config::new(), assets: BTreeMap::new(), config_file: None,
            tensors: vec![Tensor { key: "weight".into(), dtype: Dtype::BF16, shape: vec![4, 8], body: Body::Data(Location { chunk, offset: 0, length: 64 }) }],
        };
        let header = Header::new(vec![here, away.clone()], None, vec![part("prompt_upsampler", 0), part("transformer", 1)], Default::default()).unwrap();
        let header = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
        let tree = store.put_tree(&Tree::of("bf16", header, &Default::default()).unwrap()).unwrap();
        store.update_ref("test/parts", |_| {
            let mut model = Model::new("test/parts");
            model.set_lane("1", "bf16", tree.clone());
            Some(model)
        }).unwrap();
        let parts = || listing(&store, None).models[0].checkpoints[0].components.iter().map(|part| (part.name.clone(), part.bytes, part.missing)).collect::<Vec<_>>();
        assert_eq!(parts(), [("prompt_upsampler".to_owned(), 64, 0), ("transformer".to_owned(), 64, 64)]);
        {
            let _inventory = ModelChange;
            store.put_bytes(&[2; 64]).unwrap();
        }
        assert_eq!(parts(), [], "all of it is here");
    }

    /// A `local/` name is its owner's to give: no Hub's commit takes it, however the name is cased.
    #[test]
    fn a_pull_never_takes_a_local_name() {
        let root = tempfile::tempdir().unwrap();
        let mut writer = tensorfs::store::StoreWriter::open_exclusive(root.path()).unwrap();
        writer.complete_reconciliation(&Default::default(), &Default::default()).unwrap();
        let store = writer.store().clone();
        let header = store.put_bytes(&Header::new(vec![], None, vec![], Default::default()).unwrap().to_cbor().unwrap()).unwrap();
        let mine = storage::set_local(&store, "mine", &header, &Default::default(), "").unwrap();
        let theirs = store.put_tree(&Tree::of("bf16", header, &Default::default()).unwrap()).unwrap();
        let pulled = |model: &str, tree: &ObjectRef| Pulled { model: model.into(), release: String::new(), lane: String::new(), tree: tree.clone() };
        for name in ["local/mine", "Local/mine"] {
            assert!(pulled(name, &theirs).record(&store).is_err(), "{name}");
        }
        assert_eq!(storage::local(&store, "local/mine").unwrap().unwrap().tree, mine);
        // One naming what the owner already holds there changes nothing.
        pulled("local/mine", &mine).record(&store).unwrap();
        pulled("author/model", &theirs).record(&store).unwrap();
    }
}
