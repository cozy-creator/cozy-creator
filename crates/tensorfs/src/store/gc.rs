//! Single-writer GC (`tfs-315`, `tfs-316`): mark what live roots (in-process holds, [`super::StorePin`]
//! admission pins, durable [`super::StoreWriter`] leases, file roots, `local/` refs) and kept uses
//! reference, then unlink unmarked objects and snapshot folders directly — no `GRACE` delay or
//! `tmp/gc/` deferred unlink dance. A collection may first drop lanes least recently used first when
//! they free enough bytes; a lane is one checkpoint's uses dropped whole. Each drop and sweep that
//! frees bytes is logged, and any removal stamps `uses/.evicted` (`Store::evicted_at`).

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{self, Read};
use std::sync::PoisonError;
use std::time::{Duration, SystemTime};

use super::retention::{list, Use};
use super::{fail, invalid, is_digest, same_family, Error, Result, Store};
use crate::format::{self, is_header, Header, ObjectRef, Tree, HEADER_FORMAT, TREE_FORMAT};

/// What removing one local repository reference did to its cached objects.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemovedModel {
    pub removed: bool,
    /// Logical bytes unlinked from cache object paths; hardlinks may retain their storage.
    pub cache_bytes_removed: u64,
    /// Candidate bytes still held by readers, other references/uses, or file locks.
    pub retained_bytes: u64,
}

/// Exact verified custody retirement. Unrequested roots and readers always keep their bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RetiredObjects {
    pub removed: Vec<ObjectRef>,
    pub retained: Vec<ObjectRef>,
    pub removed_uses: Vec<String>,
}

/// Documents bigger than this are never read as trees or headers.
pub(super) const MAX_DOCUMENT: u64 = 256 << 20;

/// What one collection took.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Collected {
    /// The uses dropped, by name.
    pub uses: Vec<String>,
    /// The lanes dropped, for people.
    pub evicted: Vec<Evicted>,
    pub objects: u64,
    pub bytes: u64,
}

impl Collected {
    pub(super) fn add(&mut self, other: Collected) {
        self.uses.extend(other.uses);
        self.evicted.extend(other.evicted);
        (self.objects, self.bytes) = (self.objects + other.objects, self.bytes + other.bytes);
    }
}

/// One lane a collection dropped: its model as people name it, the bytes only it kept, and how
/// long it had gone unused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evicted {
    pub name: String,
    pub bytes: u64,
    pub idle: Duration,
}

/// What makes a collection: which models may go for it on a disk they share (`Store::goes`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum For {
    /// A person asked for it.
    Person,
    /// A model that comes.
    Model,
    /// Whatever else is written.
    Files,
}

/// What each digest is called (`Store::names`).
pub(super) type Names = HashMap<String, BTreeSet<String>>;

/// One checkpoint's uses together (`lanes`): last used when any of them was, kept by all.
pub(super) struct Lane<'a> {
    pub uses: Vec<&'a Use>,
    pub used: SystemTime,
    pub digests: BTreeSet<&'a str>,
}

impl Lane<'_> {
    /// All that the refs call it; none: a run's files.
    pub(super) fn names(&self, names: &Names) -> BTreeSet<String> {
        self.uses.iter().filter_map(|u| names.get(&u.name)).flatten().cloned().collect()
    }

    /// One of them, for people.
    pub(super) fn name(&self, names: &Names) -> String {
        self.names(names).pop_last().unwrap_or_else(|| format!("cache entry {}", &self.uses[0].name[..12]))
    }

    /// Whether a root of `digest` holds this lane: it names the lane, or an object no other lane
    /// keeps (`count`: how many lanes keep each). A reader of another checkpoint holds the objects
    /// the two share, and those stay, but not this lane: H3's renders held what it shares with
    /// Qwen-Image, so neither could go (valentino, 11-05).
    pub(crate) fn held_by(&self, digest: &str, count: &HashMap<&str, u32>) -> bool {
        self.uses.iter().any(|u| u.name == digest) || (self.digests.contains(digest) && count.get(digest) == Some(&1))
    }
}

/// How many lanes keep each digest.
pub(super) fn keepers<'a>(lanes: &[Lane<'a>]) -> HashMap<&'a str, u32> {
    let mut count: HashMap<&str, u32> = HashMap::new();
    for digest in lanes.iter().flat_map(|l| l.digests.iter().copied()) {
        *count.entry(digest).or_default() += 1;
    }
    count
}

/// `uses` as lanes: a use named by a digest another use keeps (a header its commit keeps, a
/// commit a snapshot keeps) is that one's lane; one that keeps only its own object (a run's input
/// or output) is its own, whatever model holds the same bytes. Least recently used first.
pub(super) fn lanes(uses: &[Use]) -> Vec<Lane<'_>> {
    let at: HashMap<&str, usize> = uses.iter().enumerate().map(|(i, u)| (u.name.as_str(), i)).collect();
    let mut parent: Vec<usize> = (0..uses.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    // A run's object equal to a model's file (H3's tokenizer, in the package run from source) made the model's whole lane
    // the run's, held by Engine while it keeps the run's objects (group-disk 43875722356).
    let alone = |u: &Use| u.digests.len() == 1 && u.digests.contains(&u.name);
    for (i, u) in uses.iter().enumerate() {
        for j in u.digests.iter().filter_map(|d| at.get(d.as_str()).copied()).filter(|&j| j == i || !alone(&uses[j])) {
            let (a, b) = (root(&mut parent, i), root(&mut parent, j));
            parent[a] = b;
        }
    }
    let mut lanes: HashMap<usize, Lane> = HashMap::new();
    for (i, u) in uses.iter().enumerate() {
        let lane = lanes.entry(root(&mut parent, i)).or_insert_with(|| Lane { uses: vec![], used: u.used, digests: BTreeSet::new() });
        lane.used = lane.used.max(u.used);
        lane.digests.extend(u.digests.iter().map(String::as_str));
        lane.uses.push(u);
    }
    let mut lanes: Vec<Lane> = lanes.into_values().collect();
    lanes.sort_by(|a, b| (a.used, &a.uses[0].name).cmp(&(b.used, &b.uses[0].name)));
    lanes
}

enum Document {
    Tree(Tree),
    Header(Header),
}

impl Store {
    /// Removes one model's ref and its direct checkpoint uses, then only its unshared cached
    /// objects. Live holds, external header files, other refs and other uses keep their bytes.
    /// A missing ref is a no-op. Origin stores cannot be changed through this operation.
    pub fn remove_cached_model(&self, name: &str) -> Result<RemovedModel> {
        if !self.cache {
            return Err(invalid(self.root(), "local removal requires a cache store"));
        }
        self.ensure_not_reconciling()?;
        let mut collections = self.gc_write();
        let Some(model) = self.get_ref(name)? else { return Ok(RemovedModel::default()) };
        let mut candidates = BTreeSet::new();
        let mut own_uses = BTreeSet::new();
        for object in model.roots() {
            own_uses.insert(object.sha256.clone());
            if let Some(Document::Tree(tree)) = self.document(object)? {
                own_uses.extend(tree.files.iter().filter(|(path, _)| is_header(path)).map(|(_, header)| header.sha256.clone()));
            }
            candidates.extend(self.closure(object)?);
        }
        // Read every keeper before changing metadata: an unreadable retention source fails
        // closed, but for a record of use, which then keeps only what it's named after. Cached
        // refs count here too, even though ordinary pressure GC may evict them.
        let mut keep: BTreeSet<String> = self.holders_except(Some(&model.name), true)?.into_keys().collect();
        keep.extend(self.leased_digests());
        let mut other_models = BTreeSet::new();
        for other in self.refs()?.into_iter().filter(|other| !other.name.eq_ignore_ascii_case(&model.name)) {
            for object in other.roots() {
                other_models.extend(self.closure(object)?.into_iter().map(|object| object.sha256));
            }
        }
        keep.extend(other_models.iter().cloned());
        // Removing one is no use of the others: when each was last used stays as it was.
        let uses = self.uses(&keep, false)?;
        let mut remove_uses = Vec::new();
        for used in uses {
            if own_uses.contains(&used.name) && !other_models.contains(&used.name) {
                remove_uses.push(used.name);
            } else {
                keep.insert(used.name);
                keep.extend(used.digests);
            }
        }
        self.remove_record(&self.ref_path(&model.name)?)?;
        for name in remove_uses {
            self.remove_record(&self.root.join("uses").join(name))?;
        }
        let mut removed = RemovedModel { removed: true, ..Default::default() };
        for object in candidates {
            let path = self.path(&object)?;
            let length = match fs::symlink_metadata(&path) {
                Ok(metadata) if metadata.is_file() => metadata.len(),
                Ok(metadata) if metadata.is_symlink() => 0,
                Ok(_) => continue,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(fail("stat", &path)(error)),
            };
            let discarded = if keep.contains(&object.sha256) { None } else { self.discard(&object.sha256)? };
            match discarded {
                Some(bytes) => removed.cache_bytes_removed += bytes,
                None => removed.retained_bytes += length,
            }
        }
        self.stamp_eviction()?;
        *collections += 1;
        Ok(removed)
    }

    /// Retire only caller-proven use keys and object candidates after their verified copy.
    /// A use named for an object is retained if it contains an unrequested digest, as are
    /// independent refs, header roots, live holds, authoritative peer requests and open file
    /// readers. Any other use asked for (a run's own of a tree) goes whatever it names: a file
    /// that's needed elsewhere has another, and would stay for good by this one. A use past the
    /// TTL keeps nothing: only a root kept it from the last collection, and what a root holds
    /// is retained above. A use naming candidates beside nothing but manifests listing only
    /// candidates (a machine's record of a run's held files, `[manifest, files]`) goes with
    /// them, its manifests too; one naming anything else keeps what it names.
    pub fn retire_objects(
        &self,
        objects: &[ObjectRef],
        owned_uses: &[String],
        authoritative_keep: &[ObjectRef],
    ) -> Result<RetiredObjects> {
        if !self.cache {
            return Err(invalid(
                self.root(),
                "custody retirement requires a cache store",
            ));
        }
        self.ensure_not_reconciling()?;
        let mut collections = self.gc_write();
        let candidates = objects
            .iter()
            .map(|object| object.sha256.clone())
            .collect::<BTreeSet<_>>();
        let requested = owned_uses.iter().cloned().collect::<BTreeSet<_>>();
        if requested.iter().any(|name| !is_digest(name)) {
            return Err(invalid(self.root(), "owned use has an invalid digest"));
        }
        let mut keep = self.holders()?.into_keys().collect::<BTreeSet<_>>();
        keep.extend(self.leased_digests());
        // Cached refs are independent registrations too; pressure GC's TTL does not confer
        // permission to erase them as part of another project's migration.
        for model in self.refs()? {
            for root in model.roots() {
                keep.extend(self.closure(root)?.into_iter().map(|object| object.sha256));
            }
        }
        for root in authoritative_keep {
            keep.extend(self.closure(root)?.into_iter().map(|object| object.sha256));
        }
        let (mut retired, mut failed) = (RetiredObjects::default(), None);
        let uses = self.uses(&BTreeSet::new(), false)?;
        let mut manifests = BTreeSet::new();
        for used in uses {
            let others: Vec<&String> = used.digests.iter().filter(|digest| !candidates.contains(*digest)).collect();
            let free = !keep.contains(&used.name) && used.digests.iter().all(|digest| !keep.contains(digest));
            let owned = requested.contains(&used.name) && !keep.contains(&used.name)
                && (!candidates.contains(&used.name) || free && others.is_empty());
            let listing = free && others.len() < used.digests.len() && !others.is_empty()
                && others.iter().all(|digest| self.lists_only(digest, &candidates));
            if owned || listing {
                self.remove_record(&self.root.join("uses").join(&used.name))?;
                if listing { manifests.extend(others.into_iter().cloned()); }
                retired.removed_uses.push(used.name);
            } else {
                keep.insert(used.name);
                keep.extend(used.digests);
            }
        }
        for object in objects {
            if keep.contains(&object.sha256) {
                retired.retained.push(object.clone());
                continue;
            }
            match fs::symlink_metadata(self.path(object)?) {
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Ok(metadata) if !metadata.is_file() && !metadata.is_symlink() => retired.retained.push(object.clone()),
                // What's left of a damaged one, of another length, goes too.
                _ => match self.discard(&object.sha256) {
                    Ok(Some(_)) => retired.removed.push(object.clone()),
                    Ok(None) => retired.retained.push(object.clone()),
                    Err(error) => {
                        failed.get_or_insert(error);
                        retired.retained.push(object.clone());
                    }
                },
            }
        }
        for manifest in manifests.into_iter().filter(|manifest| !keep.contains(manifest)) {
            let removed = self.discard(&manifest).unwrap_or_else(|error| {
                failed.get_or_insert(error);
                None
            });
            match removed {
                Some(length) => retired.removed.push(ObjectRef { sha256: manifest, length }),
                // A reader still has it, or it can't go: kept, said, for the caller to retire again.
                None => if let Ok(metadata) = fs::metadata(self.blob(&manifest)?) {
                    retired.retained.push(ObjectRef { sha256: manifest, length: metadata.len() });
                }
            }
        }
        // One that can't go keeps no other. Its path has its hash, which stays out of the log.
        match failed {
            Some(Error::Io { op, source, .. }) => tracing::warn!("tensorfs: not every file that nothing needs could be deleted: {op}: {source}"),
            Some(_) => tracing::warn!("tensorfs: not every file that nothing needs could be deleted"),
            None => {}
        }
        if !retired.removed.is_empty() {
            self.stamp_eviction()?;
        }
        *collections += 1;
        Ok(retired)
    }

    /// Whether `digest` is a small JSON document listing files by their digests (a tree, or a machine's manifest of a run's held
    /// files), every one of them in `files`.
    fn lists_only(&self, digest: &str, files: &BTreeSet<String>) -> bool {
        fn named(value: &serde_json::Value, found: &mut BTreeSet<String>) {
            match value {
                serde_json::Value::Object(map) => map.iter().for_each(|(key, value)| match (key.as_str(), value) {
                    ("sha256", serde_json::Value::String(digest)) => { found.insert(digest.trim_start_matches("sha256:").to_owned()); }
                    _ => named(value, found),
                }),
                serde_json::Value::Array(items) => items.iter().for_each(|item| named(item, found)),
                _ => {}
            }
        }
        let Ok(path) = self.blob(digest) else { return false };
        let Ok(bytes) = fs::read(&path) else { return false };
        if bytes.len() > 1 << 16 || bytes.first() != Some(&b'{') { return false; }
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return false };
        let mut found = BTreeSet::new();
        named(&value, &mut found);
        !found.is_empty() && found.is_subset(files)
    }

    /// What `root` keeps alive, each once: `root`, and for a tree its files and its header's
    /// chunks and assets; for a header, its chunks and assets.
    pub fn closure(&self, root: &ObjectRef) -> Result<Vec<ObjectRef>> {
        let mut reach = BTreeSet::from([root.clone()]);
        match self.document(root)? {
            Some(Document::Tree(tree)) => {
                for (path, file) in tree.files {
                    if is_header(&path) {
                        reach.extend(self.header_objects(&file)?);
                    }
                    reach.insert(file);
                }
            }
            Some(Document::Header(header)) => reach.extend(header.objects().cloned()),
            None => {}
        }
        Ok(reach.into_iter().collect())
    }

    /// The tree or header `object` is; `None` for any other object or an absent one. One of a
    /// kind this build cannot walk (another major) stops GC rather than sweep
    /// what it reaches.
    fn document(&self, object: &ObjectRef) -> Result<Option<Document>> {
        let path = self.path(object)?;
        let mut file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(fail("open", &path)(error)),
        };
        let length = file.metadata().map_err(fail("stat", &path))?.len();
        let mut first = [0u8];
        if length > MAX_DOCUMENT {
            return Ok(None);
        }
        match file.read_exact(&mut first) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(error) => return Err(fail("read", &path)(error)),
        }
        // A tree is a JSON object; a header a CBOR array.
        if first[0] != b'{' && !(0x85..=0x9f).contains(&first[0]) {
            return Ok(None);
        }
        let mut bytes = first.to_vec();
        file.read_to_end(&mut bytes).map_err(fail("read", &path))?;
        let unwalkable =
            |found: &str| Err(invalid(&path, format!("cannot walk a {found} document")));
        if first[0] == b'{' {
            return match Tree::from_json(&bytes) {
                Ok(tree) => Ok(Some(Document::Tree(tree))),
                Err(format::Error::Format { found, .. }) if same_family(&found, TREE_FORMAT) => {
                    unwalkable(&found)
                }
                Err(_) => Ok(None),
            };
        }
        match Header::from_cbor(&bytes) {
            Ok(header) => Ok(Some(Document::Header(header))),
            Err(format::Error::Format { found, .. }) if same_family(&found, HEADER_FORMAT) => {
                unwalkable(&found)
            }
            Err(_) => Ok(None),
        }
    }

    /// A header's chunks and assets; none when the header is absent.
    fn header_objects(&self, header: &ObjectRef) -> Result<Vec<ObjectRef>> {
        let path = self.path(header)?;
        match fs::read(&path) {
            Ok(bytes) => Header::from_cbor(&bytes)
                .map(|header| header.objects().cloned().collect())
                .map_err(|error| invalid(&path, error)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(vec![]),
            Err(error) => Err(fail("read", &path)(error)),
        }
    }

    /// Every object under `blobs/`: its length and when it was last written or reused. A link (`Store::link`) takes no room: 0.
    pub(super) fn objects(&self) -> Result<HashMap<String, (u64, SystemTime)>> {
        let mut objects = HashMap::new();
        for top in list(&self.root.join("blobs"))? {
            for shard in list(&top)? {
                for entry in list(&shard)? {
                    let Some(sha256) = entry.file_name().and_then(|n| n.to_str()) else {
                        continue;
                    };
                    let metadata = match fs::symlink_metadata(&entry) {
                        Ok(metadata) if (metadata.is_file() || metadata.is_symlink()) && is_digest(sha256) => metadata,
                        Ok(_) => continue,
                        Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                        Err(error) => return Err(fail("stat", &entry)(error)),
                    };
                    let modified = metadata.modified().map_err(fail("stat", &entry))?;
                    let length = if metadata.is_symlink() { 0 } else { metadata.len() };
                    objects.insert(sha256.to_owned(), (length, modified));
                }
            }
        }
        Ok(objects)
    }

    /// As `collect`, of the checkpoints only a guess brought (`Store::guess`) alone, least recently used first, as far
    /// as `need` asks: they go whether or not they free it all.
    pub(super) fn collect_guessed(&self, need: u64, room_for: For) -> Result<Collected> {
        self.ensure_not_reconciling()?;
        // With none, as on any store no guess has reached, there is nothing to walk for.
        if self.guesses().is_empty() {
            return Ok(Collected::default());
        }
        self.collect(need, Duration::ZERO, true, room_for)
    }

    /// The caller holds the collection fence for the whole mark and sweep.
    pub(super) fn collect(&self, need: u64, older_than: Duration, guessed_only: bool, room_for: For) -> Result<Collected> {
        self.ensure_not_reconciling()?;
        let mut marked = self.roots()?;
        marked.extend(self.leased_digests());
        let mut uses = self.uses(&marked, true)?;
        let objects = self.objects()?;
        let (dropped, lanes) =
            self.drop_uses(&mut uses, &marked, &objects, need, older_than, guessed_only, room_for)?;
        for kept in uses {
            marked.extend(kept.digests);
            marked.insert(kept.name);
        }
        let mut collected = Collected { uses: dropped.into_iter().collect(), evicted: lanes, ..Collected::default() };
        for sha256 in objects.keys().filter(|sha| !marked.contains(*sha)) {
            if let Some(length) = self.discard(sha256)? {
                collected.objects += 1;
                collected.bytes += length;
            }
        }
        for folder in list(&self.root.join("snapshots"))? {
            let name = folder.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if is_digest(name) && !marked.contains(name) {
                match fs::remove_dir_all(&folder) {
                    Err(e) if e.kind() != io::ErrorKind::NotFound => {
                        return Err(fail("remove", &folder)(e))
                    }
                    _ => {}
                }
            }
        }
        self.sweep_tmp()?;
        if collected.objects > 0 {
            self.stamp_eviction()?;
        }
        if collected.bytes > 0 {
            let evicted = collected.evicted.len();
            tracing::info!(
                "tensorfs: freed {} in {} objects ({evicted} models evicted, the rest unreferenced)",
                size(collected.bytes),
                collected.objects,
            );
        }
        Ok(collected)
    }

    /// Removes the lanes `need` asks for from the store and from `uses`, each logged. Least
    /// recently used unused for `older_than` go first, and only when, with unreferenced objects,
    /// they free `need` (`u64::MAX`: every one). A lane a root holds any of stays. What only a
    /// guess brought (`Store::guess`) goes before any a call read; `guessed_only`: those alone. `room_for`: which may go at all (`Store::goes`).
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn drop_uses(
        &self,
        uses: &mut Vec<Use>,
        roots: &BTreeSet<String>,
        objects: &HashMap<String, (u64, SystemTime)>,
        need: u64,
        older_than: Duration,
        guessed_only: bool,
        room_for: For,
    ) -> Result<(BTreeSet<String>, Vec<Evicted>)> {
        let none = (BTreeSet::new(), vec![]);
        let Some(since) = SystemTime::now().checked_sub(older_than).filter(|_| need > 0) else {
            return Ok(none);
        };
        let guessed = self.guesses();
        let names = self.names();
        let is_guess = |lane: &Lane<'_>| lane.digests.iter().any(|digest| guessed.contains(*digest));
        let mut lanes = lanes(uses);
        lanes.sort_by_key(|lane| !is_guess(lane));
        let mut count = keepers(&lanes);
        let length = |sha: &str| objects.get(sha).map_or(0, |(length, _)| *length);
        let orphan = |sha: &&String| !count.contains_key(sha.as_str()) && !roots.contains(*sha);
        let mut free: u64 = objects.keys().filter(orphan).map(|sha| length(sha)).sum();
        let mut plan = vec![];
        // A lane a root holds is in use (a running or queued call's): what it shares with one that
        // is held stays either way, as everything a root holds does.
        let in_use: Vec<bool> = lanes.iter().map(|l| {
            l.uses.iter().any(|u| roots.contains(&u.name)) || l.digests.iter().any(|d| count[d] == 1 && roots.contains(*d))
        }).collect();
        for (lane, held) in lanes.iter().zip(&in_use) {
            if free >= need {
                break;
            }
            if *held || lane.used > since || (guessed_only && !is_guess(lane)) || !self.goes(&lane.names(&names), lane.used, is_guess(lane), room_for) {
                continue;
            }
            let mut bytes = 0;
            for digest in &lane.digests {
                let n = count.get_mut(digest).expect("a lane counts what it keeps");
                *n -= 1;
                if *n == 0 && !roots.contains(*digest) && length(digest) > 0 {
                    bytes += length(digest);
                }
            }
            // One whose weights are links (`Store::link`) frees next to nothing, and all of it would be hashed again.
            if need != u64::MAX && bytes < need / 20 && lane.digests.iter().any(|digest| self.is_link(digest)) {
                lane.digests.iter().for_each(|digest| *count.get_mut(digest).expect("a lane counts what it keeps") += 1);
                continue;
            }
            free = free.saturating_add(bytes);
            plan.push((lane, bytes));
        }
        if free < need && need != u64::MAX && !guessed_only {
            return Ok(none);
        }
        // One that frees next to nothing, as another that stays has its weights too (a newer release), would go for nothing.
        if room_for == For::Model {
            let mut going: HashMap<&str, usize> = HashMap::new();
            plan.iter().flat_map(|(lane, _)| lane.digests.iter().copied()).for_each(|digest| *going.entry(digest).or_default() += 1);
            plan.retain(|(lane, bytes)| {
                let for_nothing = *bytes < need / 20 && free - bytes >= need && lane.digests.iter().all(|digest| going[digest] == 1);
                if for_nothing {
                    free -= bytes;
                }
                !for_nothing
            });
        }
        let mut dropped_lanes = vec![];
        for (lane, bytes) in &plan {
            for u in &lane.uses {
                self.remove_record(&self.root.join("uses").join(&u.name))?;
            }
            for digest in lane.digests.iter().filter(|digest| guessed.contains(**digest)) {
                let _ = fs::remove_file(self.root.join("uses").join(super::retention::GUESSED).join(digest));
            }
            let name = lane.name(&names);
            let idle = lane.used.elapsed().unwrap_or_default();
            let why = if need == u64::MAX { "explicit collection".into() } else { format!("the disk {} short", size(need)) };
            tracing::info!("tensorfs: evicted a model: {}, idle {} min, {why}", size(*bytes), idle.as_secs() / 60);
            dropped_lanes.push(Evicted { name, bytes: *bytes, idle });
        }
        let dropped: BTreeSet<String> = plan.iter().flat_map(|(lane, _)| lane.uses.iter().map(|u| u.name.clone())).collect();
        uses.retain(|u| !dropped.contains(&u.name));
        Ok((dropped, dropped_lanes))
    }

    /// Each model lane the refs name, `org/name@release lane`, by its commit's digest and its
    /// header's: what a use is, for people. One can have several names.
    pub(super) fn names(&self) -> Names {
        let mut names = Names::new();
        for model in self.refs().unwrap_or_default() {
            let lanes = model.releases.iter().flat_map(|r| r.lanes.iter().map(|(lane, tree)| (format!("{}@{} {lane}", model.name, r.version), tree)));
            for (name, tree) in lanes.chain(model.checkpoints.iter().map(|tree| (model.name.clone(), tree))) {
                if let Some(header) = self.tree(tree).ok().and_then(|t| t.header().ok().map(|(_, h)| h.sha256.clone())) {
                    names.entry(header).or_default().insert(name.clone());
                }
                names.entry(tree.sha256.clone()).or_default().insert(name);
            }
        }
        names
    }

    /// Directly unlinks `sha256` unless an open `Store::file()` reader still holds its shared lock. Of a link (`Store::link`) only the
    /// link goes, which frees nothing.
    pub(super) fn discard(&self, sha256: &str) -> Result<Option<u64>> {
        let blob = self.blob(sha256)?;
        if self.is_link(sha256) {
            fs::remove_file(&blob).map_err(fail("remove", &blob))?;
            return Ok(Some(0));
        }
        let file = match File::open(&blob) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(fail("open collection candidate", &blob)(error)),
        };
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => return Ok(None),
            Err(std::fs::TryLockError::Error(error)) => {
                return Err(fail("lock collection candidate", &blob)(error))
            }
        }
        let length = file.metadata().map_err(fail("stat", &blob))?.len();
        #[cfg(windows)]
        drop(file);
        let removed = match fs::remove_file(&blob) {
            Ok(()) => Ok(Some(length)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(fail("remove", &blob)(error)),
        };
        #[cfg(not(windows))]
        drop(file);
        removed
    }

    /// Removes inactive cut fetches' partials (`partial-*` and `.held` journals) under disk
    /// pressure; active partials owned by this single writer stay intact.
    pub(super) fn drop_partials(&self) -> Result<()> {
        self.ensure_not_reconciling()?;
        // Hold the leaf `active` lock across listing and unlinking so a concurrent `Store::partial`
        // cannot reopen a `partial-<sha256>` path mid-sweep.
        let active = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        let mut journals = Vec::new();
        let mut data = Vec::new();
        for entry in list(&self.root.join("tmp"))? {
            let Some(name) = entry.file_name().and_then(|n| n.to_str()) else { continue };
            let Some(rest) = name.strip_prefix("partial-") else { continue };
            let sha = rest.strip_suffix(".held").unwrap_or(rest);
            if active.partials.contains_key(sha) { continue; }
            if rest.ends_with(".held") { journals.push(entry); } else { data.push(entry); }
        }
        for entry in data {
            let _ = fs::remove_file(super::journal_path(&entry));
            let _ = fs::remove_file(&entry);
        }
        for journal in journals {
            let _ = fs::remove_file(&journal);
        }
        Ok(())
    }

    /// Sweeps abandoned staging debris (`put-*`, `record-*`, `*.tmp`) and corrupt/unjournaled
    /// orphan partials under `tmp/`, while preserving active partials (`live_partials` /
    /// in-process `active.partials`) AND valid resumable partial downloads (`partial-<sha256>`
    /// paired with a readable `.held` journal recording at least one valid in-bounds stretch).
    ///
    /// Valid resumable partials survive boot reconciliation when there is no disk pressure and
    /// are reclaimed only under disk pressure (`Store::drop_partials` / `WriterHandle::make_room`).
    ///
    /// Returns `(preserved_resumable_partials, swept_orphan_partials, swept_orphan_staging)`.
    pub(super) fn sweep_orphan_tmp(&self, live_partials: &BTreeSet<String>) -> Result<(usize, usize, usize)> {
        self.ensure_not_reconciling()?;
        // List `tmp/` before inspecting `active` so files tracked before creation are always seen.
        let entries = list(&self.root.join("tmp"))?;
        let (active_partials, active_temps) = {
            let a = self.active.lock().unwrap_or_else(PoisonError::into_inner);
            (a.partials.keys().cloned().collect::<BTreeSet<_>>(), a.temps.clone())
        };
        let (mut swept_partials, mut swept_staging) = (0, 0);
        let mut partial_data = Vec::new();
        let mut partial_journals = Vec::new();
        for entry in entries {
            let Some(name) = entry.file_name().and_then(|n| n.to_str()) else { continue };
            if let Some(rest) = name.strip_prefix("partial-") {
                if let Some(sha) = rest.strip_suffix(".held") {
                    if !live_partials.contains(sha) && !active_partials.contains(sha) {
                        partial_journals.push((sha.to_owned(), entry));
                    }
                } else if !live_partials.contains(rest) && !active_partials.contains(rest) {
                    partial_data.push((rest.to_owned(), entry));
                }
            } else if (name.starts_with("put-") || name.starts_with("record-") || name.ends_with(".tmp"))
                && !active_temps.contains(&entry)
                && fs::symlink_metadata(&entry).is_ok_and(|m| m.is_file())
            {
                if fs::remove_file(&entry).is_ok() { swept_staging += 1; }
            }
        }
        let mut preserved = BTreeSet::new();
        for (sha, entry) in partial_data {
            let jpath = super::journal_path(&entry);
            if is_digest(&sha) && is_valid_resumable_partial(&entry, &jpath) {
                preserved.insert(sha);
                continue;
            }
            let _ = fs::remove_file(&jpath);
            if fs::remove_file(&entry).is_ok() { swept_partials += 1; }
        }
        for (sha, journal) in partial_journals {
            if preserved.contains(&sha) { continue; }
            if fs::remove_file(&journal).is_ok() { swept_partials += 1; }
        }
        Ok((preserved.len(), swept_partials, swept_staging))
    }

    /// Removes abandoned `put-*` / `record-*` / staging temp files not owned by an active
    /// in-process op. Cut fetches' partials (`partial-*` and `.held` journals) survive until
    /// [`Store::drop_partials`] runs under disk pressure (tfs-311).
    pub(super) fn sweep_tmp(&self) -> Result<()> {
        // List `tmp/` BEFORE reading `active.temps`: `Store::temp` inserts the path into
        // `active.temps` before creating the file on disk, so any live temp file visible to
        // `list()` is guaranteed to appear in `active_temps` (no TOCTOU unlink of live puts).
        let entries = list(&self.root.join("tmp"))?;
        let active_temps = self.active.lock().unwrap_or_else(PoisonError::into_inner).temps.clone();
        for entry in entries {
            let Some(name) = entry.file_name().and_then(|n| n.to_str()) else { continue };
            if name.starts_with("partial-") || name.starts_with(".tensorfs-view-") {
                continue;
            }
            if active_temps.contains(&entry) {
                continue;
            }
            if fs::symlink_metadata(&entry).is_ok_and(|m| m.is_file()) {
                let _ = fs::remove_file(&entry);
            }
        }
        Ok(())
    }

    /// One-time v0.29.0 upgrade migration run when opening a writable store (`StoreWriter::open`):
    /// - Restores any content-verified stranded blobs in legacy `tmp/gc/<sha256>` back into
    ///   `blobs/<aa>/<bb>/<sha256>` when absent from `blobs/`, removes redundant/corrupt trash
    ///   entries, and removes the empty `tmp/gc/` directory so subsequent GC decides normally.
    /// - Removes the legacy `holds/` directory (`holds/gc.lock`, `holds/<pid>-<n>` flock files).
    pub(super) fn migrate_v029_layout(&self) -> Result<()> {
        self.migrate_legacy_gc_trash()?;
        self.remove_legacy_holds_dir()?;
        Ok(())
    }

    fn migrate_legacy_gc_trash(&self) -> Result<()> {
        let trash = self.root.join("tmp").join("gc");
        match fs::symlink_metadata(&trash) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(fail("stat", &trash)(error)),
        }
        let mut restored = 0usize;
        for entry in list(&trash)? {
            let meta = match fs::symlink_metadata(&entry) {
                Ok(meta) => meta,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(fail("stat", &entry)(error)),
            };
            if !meta.is_file() {
                tracing::warn!(
                    "tensorfs: skipping unexpected non-file entry {} in legacy tmp/gc/",
                    entry.display()
                );
                continue;
            }
            let Some(sha) = entry.file_name().and_then(|n| n.to_str()).filter(|s| is_digest(s)) else {
                tracing::warn!(
                    "tensorfs: removing non-digest file {} from legacy tmp/gc/",
                    entry.display()
                );
                let _ = fs::remove_file(&entry);
                continue;
            };
            let blob = self.blob(sha)?;
            match fs::symlink_metadata(&blob) {
                Ok(_) => {
                    let _ = fs::remove_file(&entry);
                    continue;
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(fail("stat", &blob)(error)),
            }
            let mut file = match File::open(&entry) {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(fail("open", &entry)(error)),
            };
            let actual = super::hash_file(&mut file, &entry)?;
            drop(file);
            if actual.sha256 != sha {
                tracing::warn!(
                    "tensorfs: removing corrupt legacy tmp/gc blob {} (expected {sha}, hashed {})",
                    entry.display(),
                    actual.sha256
                );
                let _ = fs::remove_file(&entry);
                continue;
            }
            let shard = blob.parent().expect("a blob has a shard");
            let created = !shard.is_dir();
            if created {
                platform::durable::create_dir_below(&self.root, shard).map_err(fail("create", shard))?;
            }
            match fs::rename(&entry, &blob) {
                Ok(()) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = fs::set_permissions(&blob, fs::Permissions::from_mode(0o444));
                    }
                    if self.flushes() {
                        if created {
                            let parent = shard.parent().expect("a shard has a parent");
                            super::sync_dir(parent.parent().expect("blobs/<aa> has a parent"))?;
                            super::sync_dir(parent)?;
                        }
                        super::sync_dir(shard)?;
                    }
                    restored += 1;
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(fail("restore", &blob)(error)),
            }
        }
        if restored > 0 {
            tracing::info!(
                "tensorfs: migrated v0.29.0 store {}: restored {restored} stranded blob(s) from tmp/gc/",
                self.root.display()
            );
        }
        match fs::remove_dir(&trash) {
            Ok(()) => {
                if self.flushes() {
                    let _ = super::sync_dir(&self.root.join("tmp"));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => {
                tracing::warn!(
                    "tensorfs: legacy tmp/gc directory {} not empty after migration: {error}",
                    trash.display()
                );
            }
        }
        Ok(())
    }

    fn remove_legacy_holds_dir(&self) -> Result<()> {
        let holds = self.root.join("holds");
        match fs::symlink_metadata(&holds) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(fail("stat", &holds)(error)),
        }
        match fs::remove_dir_all(&holds) {
            Ok(()) => {
                if self.flushes() {
                    let _ = super::sync_dir(&self.root);
                }
                tracing::info!(
                    "tensorfs: removed legacy v0.29.0 holds/ directory at {}",
                    holds.display()
                );
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => {
                if let Ok(entries) = list(&holds) {
                    for entry in entries {
                        let _ = fs::remove_file(&entry);
                    }
                    let _ = fs::remove_dir(&holds);
                }
                tracing::warn!(
                    "tensorfs: could not completely remove legacy holds/ directory {}: {error}",
                    holds.display()
                );
            }
        }
        Ok(())
    }
}

/// Whether `data_path` (`tmp/partial-<sha256>`) and `journal_path` (`tmp/partial-<sha256>.held`)
/// represent a valid resumable partial download with at least one verified in-bounds byte stretch.
/// Mirrors [`super::read_held`] by tolerating a single torn final line without trailing newline
/// after earlier flushed stretches, while rejecting missing, empty, unreadable, non-UTF-8,
/// malformed, or out-of-bounds journals.
fn is_valid_resumable_partial(data_path: &std::path::Path, journal_path: &std::path::Path) -> bool {
    let Ok(data_meta) = fs::symlink_metadata(data_path) else { return false };
    if !data_meta.is_file() || data_meta.len() == 0 {
        return false;
    }
    let data_len = data_meta.len();
    let Ok(journal_meta) = fs::symlink_metadata(journal_path) else { return false };
    if !journal_meta.is_file() || journal_meta.len() == 0 || journal_meta.len() > MAX_DOCUMENT {
        return false;
    }
    let Ok(text) = fs::read_to_string(journal_path) else { return false };
    let ends_with_newline = text.ends_with('\n');
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return false;
    }
    let mut valid_stretches = 0usize;
    for (idx, line) in lines.iter().enumerate() {
        let is_last = idx + 1 == lines.len();
        match parse_stretch_line(line, data_len) {
            Some(_) => valid_stretches += 1,
            None if is_last && !ends_with_newline => {}
            None => return false,
        }
    }
    valid_stretches > 0
}

fn parse_stretch_line(line: &str, data_len: u64) -> Option<(u64, u64)> {
    let (a, b) = line.split_once(' ')?;
    let start: u64 = a.parse().ok()?;
    let end: u64 = b.parse().ok()?;
    (start < end && end <= data_len).then_some((start, end))
}

/// Bytes for people: MiB to a tenth below a GiB, else GiB to a hundredth.
pub(super) fn size(bytes: u64) -> String {
    match bytes < 1 << 30 {
        true => format!("{:.1} MiB", bytes as f64 / (1u64 << 20) as f64),
        false => format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64),
    }
}

#[cfg(test)]
#[path = "removal_tests.rs"]
mod removal_tests;

#[cfg(test)]
mod drop_uses_tests {
    use super::*;

    #[test]
    fn drop_uses_does_not_count_root_pinned_shared_blob_as_freed() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());

        // Shared 64 KiB blob pinned by a live Hold (a root!).
        let shared = store.put_bytes(&vec![0xABu8; 64 << 10]).unwrap();
        let _hold = store.hold(std::slice::from_ref(&shared)).unwrap();

        // Two older lanes that both reference `shared` plus their own tiny headers.
        let h_a = store.put_bytes(b"header-lane-a").unwrap();
        let h_b = store.put_bytes(b"header-lane-b").unwrap();
        // A newer lane with a 32 KiB unrooted blob that CAN actually be freed.
        let h_c = store.put_bytes(b"header-lane-c").unwrap();
        let c_blob = store.put_bytes(&vec![0xCDu8; 32 << 10]).unwrap();

        store.used(&h_a.sha256, [&h_a, &shared]).unwrap();
        store.used(&h_b.sha256, [&h_b, &shared]).unwrap();
        store.used(&h_c.sha256, [&h_c, &c_blob]).unwrap();

        // Backdate uses in strict LRU order: A < B < C.
        let now = SystemTime::now();
        for (name, age_secs) in [(&h_a.sha256, 300u64), (&h_b.sha256, 200), (&h_c.sha256, 100)] {
            let p = store.root().join("uses").join(name);
            let f = fs::OpenOptions::new().write(true).open(&p).unwrap();
            f.set_modified(now - Duration::from_secs(age_secs)).unwrap();
        }

        // Request 32 KiB freed: lanes A and B cannot free `shared` because it is root-pinned,
        // so GC MUST NOT overcount `shared` and MUST proceed to evict lane C as well.
        let _gc = store.gc_write();
        let collected = store.collect(32 << 10, Duration::ZERO, false, For::Person).unwrap();

        assert!(
            collected.uses.contains(&h_c.sha256),
            "lane C must be evicted instead of stopping early by overcounting root-pinned shared blob; evicted uses={:?}",
            collected.uses
        );
        assert!(collected.bytes >= 32 << 10, "must actually free >= 32 KiB, freed {}", collected.bytes);
        assert!(store.holds(&shared), "root-pinned shared blob must remain intact");
        assert!(!store.holds(&c_blob), "evicted lane C's unrooted blob must be deleted");
    }
}

#[cfg(test)]
mod pin_gc_tests {
    use super::*;
    use std::io::Write as _;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn unpinned_put_is_collected_immediately_while_pinned_paths_survive_and_reclaim_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());

        let unpinned = store.put_bytes(b"ephemeral-unpinned-blob").unwrap();
        assert!(store.collect_garbage(u64::MAX, Duration::ZERO).unwrap().bytes >= unpinned.length);
        assert!(!store.holds(&unpinned));

        let b1 = vec![0x11u8; 16 << 10];
        let (o1, p1) = store.put_bytes_pinned(&b1).unwrap();
        let src_path = dir.path().join("src-file.bin");
        let b2 = vec![0x22u8; 24 << 10];
        fs::write(&src_path, &b2).unwrap();
        let (o2, p2) = store.put_file_pinned(&src_path, None).unwrap();
        let b3 = vec![0x33u8; 12 << 10];
        let mut admit = store.admit(None).unwrap();
        admit.write_all(&b3).unwrap();
        let (o3, p3) = admit.finish_pinned().unwrap();
        let b4 = vec![0x44u8; 20 << 10];
        let o4 = ObjectRef::of(&b4);
        let partial = store.partial(&o4).unwrap();
        partial.writer().write_at(0, &b4).unwrap();
        let p4 = partial.commit_pinned().unwrap();

        assert_eq!(store.room().unwrap().spare, 0, "pinned blobs must never count as spare");
        assert_eq!(store.collect_garbage(u64::MAX, Duration::ZERO).unwrap().objects, 0);
        let retired = store.retire_objects(&[o1.clone(), o2.clone(), o3.clone(), o4.clone()], &[], &[]).unwrap();
        assert!(retired.removed.is_empty() && retired.retained.len() == 4);
        for (obj, expected) in [(&o1, &b1), (&o2, &b2), (&o3, &b3), (&o4, &b4)] {
            assert_eq!(store.read(obj).unwrap(), *expected);
        }

        // Duplicate pin refcount + zero-gap absorb.
        let mut merged = store.pin_if_present(&o1).unwrap().expect("o1 must be present");
        drop(p1);
        assert_eq!(store.collect_garbage(u64::MAX, Duration::ZERO).unwrap().objects, 0);
        assert!(store.holds(&o1));
        for pin in [p2, p3, p4] { merged.absorb(pin); }
        assert_eq!(store.collect_garbage(u64::MAX, Duration::ZERO).unwrap().objects, 0);

        drop(merged);
        let freed = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert_eq!(freed.objects, 4);
        assert_eq!(freed.bytes, o1.length + o2.length + o3.length + o4.length);
        for obj in [&o1, &o2, &o3, &o4] { assert!(!store.holds(obj)); }
    }

    #[test]
    fn concurrent_pinned_admissions_and_partials_survive_aggressive_gc_storm() {
        struct StopOnDrop(Arc<AtomicBool>);
        impl Drop for StopOnDrop {
            fn drop(&mut self) { self.0.store(true, Ordering::Release); }
        }
        let dir = tempfile::tempdir().unwrap();
        let (_writer, store) = super::super::test_store(dir.path());
        let stop = Arc::new(AtomicBool::new(false));
        let gc_runs = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|s| {
            let _stop_guard = StopOnDrop(Arc::clone(&stop));
            for _ in 0..2 {
                let (st, stop_bg, gc_runs_bg) = (store.clone(), Arc::clone(&stop), Arc::clone(&gc_runs));
                s.spawn(move || {
                    while !stop_bg.load(Ordering::Acquire) {
                        let _ = st.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
                        let _ = st.room().unwrap();
                        gc_runs_bg.fetch_add(1, Ordering::Relaxed);
                        std::thread::sleep(Duration::from_micros(500));
                    }
                });
            }
            let writers: Vec<_> = (0..4u32).map(|tid| {
                let st = store.clone();
                s.spawn(move || {
                    for iter in 0..12u32 {
                        let payload = format!("tid={tid}:iter={iter}:{}", "x".repeat(4096)).into_bytes();
                        let expected = ObjectRef::of(&payload);
                        let (obj, pin) = match iter % 3 {
                            0 => st.put_pinned(payload.as_slice(), Some(&expected)).unwrap(),
                            1 => {
                                let mut a = st.admit(Some(&expected)).unwrap();
                                a.write_all(&payload).unwrap();
                                a.finish_pinned().unwrap()
                            }
                            _ => {
                                let p = st.partial(&expected).unwrap();
                                p.writer().write_at(0, &payload).unwrap();
                                (expected.clone(), p.commit_pinned().unwrap())
                            }
                        };
                        assert_eq!(obj, expected);
                        let repin = st.pin_if_present(&obj).unwrap().expect("pinned blob must be present");
                        assert_eq!(st.read(&obj).unwrap(), payload);
                        let hold = st.hold(std::slice::from_ref(&obj)).unwrap();
                        drop((pin, repin));
                        assert_eq!(st.read(&obj).unwrap(), payload);
                        drop(hold);
                    }
                })
            }).collect();
            for writer in writers { writer.join().unwrap(); }
        });

        assert!(gc_runs.load(Ordering::Relaxed) > 0);
        let _ = store.collect_garbage(u64::MAX, Duration::ZERO).unwrap();
        assert!(store.objects().unwrap().is_empty(), "all unrooted blobs must be reclaimed");
    }
}
