use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use crate::failure::{fail, Failure, Kind, Result};
use crate::fetch::{self, Fetcher, Hardware, Origin, VolumeOrigin, Want};
use crate::format::{Header, ObjectRef, Model, Tree};
use crate::store::Store;

use super::provider::from_native;
use super::{io_failure, Checkpoint, Endpoint, Download, Fetched, Ref};

/// What a reference names: the root object (a commit, or a bare header), and the release and
/// lane it resolved to (empty: none).
struct Root {
    object: ObjectRef,
    release: String,
    lane: String,
}

/// Share a downloader only inside one client's authority, origin, network policy
/// and runtime. The last handle dropping closes it. Never keep a stopped runtime alive.
type TransferKey = (String, bool, tokio::runtime::Id);
#[derive(Clone, Default)]
pub(super) struct Transfers {
    pool: Arc<Mutex<std::collections::HashMap<TransferKey, Weak<Fetcher>>>>,
    #[cfg(test)]
    write_back_gate: Arc<Mutex<Option<tokio::sync::watch::Receiver<bool>>>>,
}

#[cfg(test)]
impl Transfers {
    pub(super) fn set_write_back_gate(&self, gate: tokio::sync::watch::Receiver<bool>) {
        *self
            .write_back_gate
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(gate);
    }
}

#[derive(Clone)]
pub(super) struct Remote {
    pub transfers: Transfers,
    pub origin_key: String,
    pub store: Store,
    pub endpoint: Endpoint,
    pub mirror: Option<PathBuf>,
    pub offline: bool,
}

impl Remote {
    pub(crate) async fn fetch(&self, objects: &[ObjectRef], want: &Download<'_>) -> Result<Fetched> {
        let unique: BTreeMap<_, _> = objects.iter().map(|o| (&o.sha256, o.clone())).collect();
        let objects: Vec<_> = unique.into_values().collect();
        let _hold = self.store.hold(&objects)?;
        let total = objects.iter().map(|o| o.length).sum();
        if let Some(report) = want.progress {
            report(0, total)?;
        }
        if self.offline && self.mirror.is_none() {
            for object in &objects {
                if !self.store.reuse(object)? {
                    return fail(Kind::NotFound, format!("{} is not cached", object.id()));
                }
            }
            if let Some(report) = want.progress {
                report(total, total)?;
            }
            return Ok(Fetched {
                local: total,
                ..Fetched::default()
            });
        }
        let store = Arc::new(self.store.clone());
        let mirror = self
            .mirror
            .as_ref()
            .map(|p| VolumeOrigin::new(p, Duration::from_secs(24 * 60 * 60)));
        let (origin, volume): (Arc<dyn Origin>, _) = if self.offline {
            // A configured mirror is a local-files source, not permission to
            // contact the remote endpoint. Use the existing verified downloader
            // with a file-only origin and no network fallback.
            (Arc::new(mirror.expect("offline source has a mirror")), None)
        } else {
            (self.endpoint.inner.clone(), mirror)
        };
        // A canceled caller drops only its own waiters, including when
        // another operation has promoted the same transfer.
        let key = (self.origin_key.clone(), self.offline, tokio::runtime::Handle::current().id());
        let fetcher = {
            let mut pool = self.transfers.pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.retain(|_, f| f.strong_count() > 0);
            match pool.get(&key).and_then(Weak::upgrade) {
                Some(in_flight) => in_flight,
                None => {
                    let new = Arc::new(Fetcher::new(store, self.endpoint.transport.clone(), volume, fetch::Config::default()));
                    #[cfg(test)]
                    if let Some(gate) = self
                        .transfers
                        .write_back_gate
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone()
                    {
                        new.set_write_back_gate(gate);
                    }
                    pool.insert(key.clone(), Arc::downgrade(&new));
                    new
                }
            }
        };
        let result = {
            let progress = fetch::Progress::default();
            let selected = Want {
                priority: want.priority,
                progress: Some(&progress),
                ..Want::default()
            };
            let mut work = std::pin::pin!(fetcher.objects(&origin, &objects, &selected));
            let mut tick = tokio::time::interval(Duration::from_millis(250));
            loop {
                tokio::select! {
                    biased;
                    result = &mut work => break result.map_err(from_native)?,
                    _ = tick.tick(), if want.progress.is_some() => {
                        if let Some(report) = want.progress {
                            report(progress.done(), total)?;
                        }
                    }
                }
            }
        };
        // Detach background write-back settlement so a slow volume write-back
        // from another transfer never blocks a foreground request.
        let last = {
            let mut pool = self.transfers.pool.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if Arc::strong_count(&fetcher) == 1 {
                pool.remove(&key);
                true
            } else {
                false
            }
        };
        if last && !fetcher.is_settled() {
            tokio::spawn(async move {
                fetcher.settled().await;
            });
        }
        for object in &objects {
            if !self.store.reuse(object)? {
                return fail(Kind::NotFound, format!("{} still absent after fetch", object.id()));
            }
        }
        if let Some(report) = want.progress {
            report(total, total)?;
        }
        Ok(result)
    }

    /// What `reference` names: a bare object (`sha256:` model id), a commit by id, or its release
    /// and lane resolved once by the endpoint, for `hardware` when it names no lane (spec §7).
    /// Offline, or when the endpoint cannot be reached, the store's record of what it resolved.
    async fn root(&self, reference: &Ref, hardware: &Hardware) -> Result<Root> {
        let bare = |object| Root { object, release: String::new(), lane: String::new() };
        if let Some(hex) = reference.model_id.strip_prefix("sha256:") {
            return Ok(bare(self.object(hex).await?));
        }
        let (release, lane) = (reference.release.as_deref(), reference.lane.as_deref());
        if let Some(hex) = release.and_then(|r| r.strip_prefix("sha256:")) {
            return Ok(bare(self.object(hex).await?));
        }
        let recorded = || -> Result<Option<Root>> {
            let Some(model) = self.store.get_ref(&reference.model_id)? else { return Ok(None) };
            Ok(model.resolve(release, lane).ok().map(|(release, lane, object)| Root { object, release, lane: lane.unwrap_or_default() }))
        };
        if self.offline {
            // Local models always live in this store; offline mode checks the local cache's
            // recorded ref first before falling back to read-only inspection of any mirror.
            if let Some(found) = recorded()? {
                return Ok(found);
            }
            if reference.model_id.starts_with("local/") {
                return fail(Kind::NotFound, format!("{} is not cached", reference.model_id));
            }
            let Some(mirror) = &self.mirror else {
                return fail(Kind::NotFound, format!("{} is not cached", reference.model_id));
            };
            let Some(model) = Store::read_ref_in(mirror, &reference.model_id)? else {
                return fail(Kind::NotFound, format!("{} is not cached", reference.model_id));
            };
            let (release, lane, object) = model
                .resolve(release, lane)
                .map_err(|e| Failure { kind: Kind::NotFound, detail: e.to_string() })?;
            return Ok(Root { object, release, lane: lane.unwrap_or_default() });
        }
        match self.endpoint.inner.resolve(&reference.model_id, release, lane, hardware).await.map_err(from_native) {
            Ok(resolved) => {
                for reason in &resolved.reasons {
                    tracing::warn!("{reason}");
                }
                Ok(Root { object: resolved.checkpoint, release: resolved.release, lane: resolved.lane })
            }
            Err(error) if error.kind == Kind::Network => match recorded()? {
                Some(found) if self.store.reuse(&found.object)? => Ok(found),
                _ => Err(error),
            },
            Err(error) => Err(error),
        }
    }

    /// A bare object by digest: from the store, the offline mirror, or the endpoint.
    async fn object(&self, hex: &str) -> Result<ObjectRef> {
        let at = |length| ObjectRef { sha256: hex.to_owned(), length };
        let path = self.store.path(&at(0))?;
        match std::fs::metadata(&path) {
            Ok(metadata) => return Ok(at(metadata.len())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(io_failure(path.display(), error)),
        }
        if self.offline {
            let Some(mirror) = &self.mirror else {
                return fail(Kind::NotFound, format!("sha256:{hex} is not cached"));
            };
            let path = mirror.join(at(0).key());
            let metadata = std::fs::metadata(&path).map_err(|error| io_failure(path.display(), error))?;
            return Ok(at(metadata.len()));
        }
        let object = self.endpoint.inner.object(hex).await.map_err(from_native)?;
        object.ok_or_else(|| Failure { kind: Kind::NotFound, detail: format!("no object sha256:{hex}") })
    }

    /// Records what a remote resolution named, so the store resolves it again offline.
    fn remember(&self, reference: &Ref, root: &Root) -> Result<()> {
        if reference.model_id.starts_with("local/") || reference.model_id.starts_with("sha256:") {
            return Ok(());
        }
        self.store.update_ref(&reference.model_id, |old| {
            let mut model = old.unwrap_or_else(|| Model::new(&reference.model_id));
            match root.release.is_empty() || root.lane.is_empty() {
                true => model.add_checkpoint(root.object.clone()),
                false => model.set_lane(&root.release, &root.lane, root.object.clone()),
            }
            Some(model)
        })?;
        Ok(())
    }

    /// The commit (or bare header) `reference` names, opened: its header fetched.
    pub(crate) async fn open(&self, mut reference: Ref, hardware: &Hardware, priority: u64) -> Result<Checkpoint> {
        let want = Download { priority, ..Download::default() };
        let root = self.root(&reference, hardware).await?;
        let _root_hold = self.store.hold(std::slice::from_ref(&root.object))?;
        self.fetch(std::slice::from_ref(&root.object), &want).await?;
        let bytes = self.store.read(&root.object)?;
        let (tree, header, lane, mut extra) = match Tree::from_json(&bytes) {
            Ok(tree) => {
                let header = tree.header()?.1.clone();
                let extra = tree.repo_files().map(|(_, r)| r.clone()).collect();
                (Some(root.object.clone()), header, Some(tree.lane), extra)
            }
            Err(_) => {
                Header::from_cbor(&bytes)?;
                (None, root.object.clone(), None, Vec::new())
            }
        };
        let _metadata_hold = self.store.hold(std::slice::from_ref(&header))?;
        self.fetch(std::slice::from_ref(&header), &want).await?;
        let raw = match &tree {
            Some(tree) => {
                self.remember(&reference, &root)?;
                extra.push(tree.clone());
                self.store.at_checkpoint(tree)?
            }
            None => self.store.checkpoint(&header)?,
        };
        reference.release = (!root.release.is_empty()).then_some(root.release).or(reference.release);
        reference.lane = lane.filter(|l| !l.is_empty()).or(reference.lane);
        let named = (!reference.model_id.starts_with("sha256:")).then_some(reference);
        Checkpoint::managed(raw, named, tree, Some(self.clone()), extra, self.store.clone())
    }

    /// The commit `reference` names as a plain folder: its model files and header, and the
    /// objects `want` selects.
    pub(crate) async fn snapshot(&self, reference: &Ref, want: &Download<'_>, local_dir: Option<&Path>) -> Result<PathBuf> {
        let root = self.root(reference, &Hardware::default()).await?;
        let commit = root.object.clone();
        let _root_hold = self.store.hold(std::slice::from_ref(&commit))?;
        let metadata = Download { priority: want.priority, ..Download::default() };
        self.fetch(std::slice::from_ref(&commit), &metadata).await?;
        let tree = self.store.tree(&commit)?;
        let header = tree.header()?.1.clone();
        let _header_hold = self.store.hold(std::slice::from_ref(&header))?;
        self.fetch(std::slice::from_ref(&header), &metadata).await?;
        let payload = super::selection::objects(&self.store.at_checkpoint(&commit)?, &want.selection)?;
        let mut objects: Vec<_> = tree.repo_files().map(|(_, r)| r.clone()).collect();
        objects.extend(payload.iter().cloned());
        let _object_hold = self.store.hold(&objects)?;
        self.fetch(&objects, want).await?;
        self.remember(reference, &root)?;
        let identity = match &want.selection {
            super::Selection::All => commit.sha256.clone(),
            _ => crate::sha256::hex_digest(format!("{}:{:?}", commit.sha256, want.selection).as_bytes()),
        };
        let used = std::iter::once(&commit).chain(std::iter::once(&header)).chain(&objects);
        self.store.used(&identity, used)?;
        let dest = local_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.store.root().join("snapshots").join(identity));
        // The selected closure, not every payload that happens to be in the shared cache.
        self.store.write_folder(&tree, &dest, &payload)?;
        self.store.maintain(0)?;
        Ok(dest)
    }

    pub(crate) async fn file(
        &self,
        reference: &Ref,
        filename: &str,
        local_dir: Option<&Path>,
    ) -> Result<PathBuf> {
        let root = self.root(reference, &Hardware::default()).await?;
        let commit = root.object.clone();
        let _root_hold = self.store.hold(std::slice::from_ref(&commit))?;
        self.fetch(std::slice::from_ref(&commit), &Download::default())
            .await?;
        let tree = self.store.tree(&commit)?;
        let object = tree.files.get(filename).ok_or_else(|| Failure {
            kind: Kind::NotFound,
            detail: format!("no model file {filename:?}"),
        })?;
        let _object_hold = self.store.hold(std::slice::from_ref(object))?;
        self.fetch(std::slice::from_ref(object), &Download::default())
            .await?;
        self.remember(reference, &root)?;
        self.store.used(&commit.sha256, [&commit, object])?;
        let folder = local_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.store.root().join("snapshots").join(&commit.sha256));
        let dest = folder.join(filename);
        self.store.materialize(object, &dest)?;
        self.store.maintain(0)?;
        Ok(dest)
    }
}
