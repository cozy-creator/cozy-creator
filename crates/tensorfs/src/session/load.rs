//! An operation can wait, keep a pending ticket, or demand a purely local answer.
//! Opening the header, fetching payloads and verifying residency share one budget.
use super::{Checkpoint, Client, Download, Open, Selection};
use crate::failure::{fail, Failure, Kind, Result};
use crate::format::ObjectRef;
use crate::store::retention::Hold;
use std::{future::Future, sync::Arc, time::Instant};
use tokio::sync::watch;

/// A consumer chooses the operation's actual dependencies. Multiple selections
/// may overlap. The selected lane and header are resolved once per ticket.
#[derive(Clone, Debug)]
pub struct LoadPlan {
    pub source: String,
    pub options: Open,
    pub selections: Vec<Selection>,
    pub priority: u64,
}

impl LoadPlan {
    pub fn new(source: impl Into<String>, required: Selection) -> Self {
        Self {
            source: source.into(),
            options: Open::default(),
            selections: vec![required],
            priority: crate::fetch::BACKGROUND - 1,
        }
    }

    pub fn requiring(mut self, also: Selection) -> Self {
        self.selections.push(also);
        self
    }
}

/// A deadline bounds the caller's wait, not the lifetime of the underlying operation.
#[derive(Clone, Copy, Debug, Default)]
pub enum LoadPolicy {
    #[default]
    Wait,
    Deadline(Instant),
    Prefetch,
    Offline,
}

/// Completed and protected for the lifetime of this handle. The checkpoint
/// also retains the underlying file or overlay when the source isn't a CAS.
#[derive(Debug)]
pub struct Ready {
    checkpoint: Checkpoint,
    objects: Vec<ObjectRef>,
    _hold: Arc<Hold>,
}

impl Ready {
    pub fn checkpoint(&self) -> &Checkpoint {
        &self.checkpoint
    }
    pub fn objects(&self) -> &[ObjectRef] {
        &self.objects
    }
}

/// Payload bytes are unique across selections. Transferred bytes are a progress
/// estimate only. Only a completed Ready grants permission to start consuming.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadProgress {
    pub bytes_done: u64,
    pub bytes_total: Option<u64>,
}

#[derive(Debug)]
#[must_use = "only Ready may be consumed; keep the ticket to continue a pending load"]
pub enum LoadOutcome {
    Ready(Ready),
    Pending(LoadTicket),
    /// Known required objects missing in offline mode, deduplicated by digest.
    /// If the header itself is unavailable, open returns Kind::NotFound.
    Missing {
        manifest: ObjectRef,
        objects: Vec<ObjectRef>,
    },
}

/// Owns this caller's interest. Canceling or dropping it detaches only this
/// caller. Other callers sharing a transfer can finish independently.
#[derive(Debug)]
#[must_use = "dropping a load ticket cancels this caller's wait"]
pub struct LoadTicket {
    job: tokio::task::JoinHandle<Result<Ready>>,
    progress: watch::Receiver<LoadProgress>,
}

impl Drop for LoadTicket {
    fn drop(&mut self) {
        self.job.abort();
    }
}

impl LoadTicket {
    fn start(resolve: impl Future<Output = Result<Prepared>> + Send + 'static) -> Result<Self> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| Failure {
            kind: Kind::Unsupported,
            detail: "starting a load ticket requires an active Tokio runtime".into(),
        })?;
        let (tx, progress) = watch::channel(LoadProgress::default());
        let job = runtime.spawn(async move {
            let prepared = resolve.await?;
            let report = |done, total| {
                tx.send_replace(LoadProgress {
                    bytes_done: done,
                    bytes_total: Some(total),
                });
                Ok(())
            };
            prepared.materialize(Some(&report)).await
        });
        Ok(LoadTicket { job, progress })
    }

    pub fn progress(&self) -> LoadProgress {
        *self.progress.borrow()
    }

    pub fn subscribe(&self) -> watch::Receiver<LoadProgress> {
        self.progress.clone()
    }

    pub fn cancel(self) {
        self.job.abort();
    }

    pub async fn wait(mut self) -> Result<Ready> {
        (&mut self.job).await.map_err(join_error)?
    }

    /// Cancellation is local. On deadline the returned ticket follows the original
    /// transfer. No second submission is necessary.
    pub async fn wait_until(
        mut self,
        deadline: Instant,
        cancel: impl Future<Output = ()>,
    ) -> Result<LoadOutcome> {
        tokio::select! {
            biased;
            _ = cancel => fail(Kind::Conflict, "model load canceled by caller"),
            outcome = &mut self.job => Ok(LoadOutcome::Ready(outcome.map_err(join_error)??)),
            _ = tokio::time::sleep_until(deadline.into()) => Ok(LoadOutcome::Pending(self)),
        }
    }
}

fn join_error(err: tokio::task::JoinError) -> Failure {
    Failure {
        kind: Kind::Io,
        detail: format!("model load interrupted: {err}"),
    }
}

fn validate_selections(selections: &[Selection]) -> Result<()> {
    if selections.is_empty() {
        return fail(
            Kind::Invalid,
            "empty load plan; choose MetadataOnly to load only the header",
        );
    }
    for selection in selections {
        let empty = match selection {
            Selection::ExactComponents(names)
            | Selection::Components(names)
            | Selection::Tensors { keys: names, .. }
            | Selection::RepoFiles { paths: names }
            | Selection::Assets {
                names: Some(names), ..
            } => names.is_empty(),
            Selection::ComponentFilter {
                component,
                include: Some(patterns),
                ..
            } => component.is_empty() || patterns.is_empty(),
            Selection::ComponentFilter { component, .. } => component.is_empty(),
            _ => false,
        };
        if empty {
            return fail(
                Kind::Invalid,
                "empty selection; choose MetadataOnly for a header-only load",
            );
        }
    }
    Ok(())
}

impl Client {
    /// Start immediately, including metadata resolution. A returned ticket
    /// keeps the same source and access policy even if a release moves later.
    pub fn ensure(&self, plan: LoadPlan) -> Result<LoadTicket> {
        validate_selections(&plan.selections)?;
        let this = self.clone();
        LoadTicket::start(async move { this.resolve_load(plan).await })
    }

    /// A convenience for callers with a single wait policy. Use ensure() to
    /// watch progress or supply an external cancellation future.
    pub async fn load(&self, mut plan: LoadPlan, policy: LoadPolicy) -> Result<LoadOutcome> {
        validate_selections(&plan.selections)?;
        match policy {
            LoadPolicy::Wait => self
                .resolve_load(plan)
                .await?
                .materialize(None)
                .await
                .map(LoadOutcome::Ready),
            LoadPolicy::Deadline(end) => {
                self.ensure(plan)?
                    .wait_until(end, std::future::pending())
                    .await
            }
            LoadPolicy::Prefetch => {
                plan.priority = plan.priority.max(crate::fetch::BACKGROUND);
                self.ensure(plan).map(LoadOutcome::Pending)
            }
            LoadPolicy::Offline => {
                plan.options.local_files_only = true;
                let prepared = self.resolve_load(plan).await?;
                let mut missing = prepared.checkpoint.absent(&prepared.objects)?;
                // A local mirror can fill any subset without granting network access.
                // Its index is only a hint. The file-only downloader still verifies
                // each candidate before we can claim residency.
                if let Some(root) = self.config.mirror.as_ref().filter(|_| !missing.is_empty()) {
                    let mirror = crate::fetch::VolumeOrigin::new(root, std::time::Duration::ZERO);
                    let held = mirror.holds(&missing).await.ok_or_else(|| Failure {
                        kind: Kind::Io,
                        detail: format!("local mirror {} is not responding", root.display()),
                    })?;
                    let local = missing
                        .iter()
                        .zip(held)
                        .filter_map(|(o, present)| present.then(|| o.clone()))
                        .collect();
                    prepared
                        .checkpoint
                        .fetch_list(
                            local,
                            &Download {
                                priority: prepared.priority,
                                ..Download::default()
                            },
                        )
                        .await?;
                    missing = prepared.checkpoint.absent(&prepared.objects)?;
                }
                if !missing.is_empty() {
                    return Ok(LoadOutcome::Missing {
                        manifest: prepared.checkpoint.id().clone(),
                        objects: missing,
                    });
                }
                prepared.finish().map(LoadOutcome::Ready)
            }
        }
    }

    async fn resolve_load(&self, mut plan: LoadPlan) -> Result<Prepared> {
        validate_selections(&plan.selections)?;
        // Never let eager open turn a selected load into an all-model download.
        plan.options.lazy = true;
        let checkpoint = self
            .open_with_priority(&plan.source, &plan.options, plan.priority)
            .await?;
        checkpoint.prepare(&plan.selections, plan.priority)
    }
}

struct Prepared {
    checkpoint: Checkpoint,
    objects: Vec<ObjectRef>,
    hold: Arc<Hold>,
    priority: u64,
}

impl Checkpoint {
    fn prepare(&self, selections: &[Selection], priority: u64) -> Result<Prepared> {
        validate_selections(selections)?;
        let mut unique = std::collections::BTreeMap::new();
        for selection in selections {
            for obj in super::selection::objects(self.stored(), selection)? {
                if unique
                    .insert(obj.sha256.clone(), obj.length)
                    .is_some_and(|prior| prior != obj.length)
                {
                    return fail(
                        Kind::Integrity,
                        format!("inconsistent lengths for {}", obj.id()),
                    );
                }
            }
        }
        let objects: Vec<_> = unique
            .into_iter()
            .map(|(sha256, length)| ObjectRef { sha256, length })
            .collect();
        let hold = self.hold_selection(&objects)?;
        Ok(Prepared {
            checkpoint: self.clone(),
            objects,
            hold,
            priority,
        })
    }

    /// Start a cancellable load after inspecting this exact header. The
    /// resolution, origin and offline settings remain pinned to this handle.
    pub fn ensure_ticket(&self, selections: &[Selection]) -> Result<LoadTicket> {
        let checkpoint = self.clone();
        let selections = selections.to_vec();
        LoadTicket::start(
            async move { checkpoint.prepare(&selections, crate::fetch::BACKGROUND - 1) },
        )
    }

    /// The declarations may be derived from metadata inspected on this exact
    /// checkpoint. No catalog lookup is performed when satisfying this load.
    pub async fn ensure(&self, selections: &[Selection]) -> Result<Ready> {
        self.prepare(selections, crate::fetch::BACKGROUND - 1)?
            .materialize(None)
            .await
    }
}

impl Prepared {
    async fn materialize(self, progress: Option<&super::Progress<'_>>) -> Result<Ready> {
        let want = Download {
            priority: self.priority,
            progress,
            ..Download::default()
        };
        self.checkpoint
            .fetch_list(self.objects.clone(), &want)
            .await?;
        self.finish()
    }
    fn finish(self) -> Result<Ready> {
        if let Some(missing) = self.checkpoint.absent(&self.objects)?.first() {
            return fail(
                Kind::NotFound,
                format!("{} is still absent after materialization", missing.id()),
            );
        }
        Ok(Ready {
            checkpoint: self.checkpoint,
            objects: self.objects,
            _hold: self.hold,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;
    use std::path::Path;

    struct Fixture {
        _dir: tempfile::TempDir,
        client: Client,
        name: String,
        weights: Vec<u8>,
        tokenizer: Vec<u8>,
    }

    fn client(cache: &Path, endpoint: &str) -> Client {
        Client::new(Config {
            cache_dir: cache.into(),
            endpoint: endpoint.into(),
            mirror: None,
            token: None,
            ca_der: None,
        })
        .unwrap()
    }

    fn fixture() -> Fixture {
        let dir = tempfile::tempdir().unwrap();
        let (header, weights, tokenizer) = crate::store::file::tests::fixture();
        let root = dir.path().join("origin");
        let (_origin_w, origin) = crate::store::test_store(&root);
        origin.put_bytes(&weights).unwrap();
        origin.put_bytes(&tokenizer).unwrap();
        let name = dir.path().join("model.cozytensors");
        std::fs::write(&name, header.to_cbor().unwrap()).unwrap();
        let client = client(&dir.path().join("cache"), root.to_str().unwrap());
        Fixture {
            _dir: dir,
            client,
            name: name.to_string_lossy().into_owned(),
            weights,
            tokenizer,
        }
    }

    fn token() -> Selection {
        Selection::Assets {
            component: "model".into(),
            names: Some(vec!["tokenizer.json".into()]),
        }
    }

    #[tokio::test]
    async fn offline_lists_all_missing_then_wait_recovers_only_the_declared_objects() {
        let f = fixture();
        let all = LoadPlan::new(&f.name, Selection::ExactComponents(vec!["model".into()]))
            .requiring(token());
        let only_token = LoadPlan::new(&f.name, token());
        let LoadOutcome::Missing { objects, .. } = f
            .client
            .load(all.clone(), LoadPolicy::Offline)
            .await
            .unwrap()
        else {
            panic!("cold store reported ready")
        };
        assert_eq!(objects.len(), 2);
        assert!(objects.contains(&ObjectRef::of(&f.tokenizer)));
        assert!(objects.contains(&ObjectRef::of(&f.weights)));
        assert!(!f.client.store.holds(&ObjectRef::of(&f.tokenizer)));
        let LoadOutcome::Ready(ready) = f
            .client
            .load(only_token.clone(), LoadPolicy::Wait)
            .await
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(ready.objects(), &[ObjectRef::of(&f.tokenizer)]);
        assert_eq!(
            ready
                .checkpoint()
                .component("model")
                .unwrap()
                .asset("tokenizer.json")
                .unwrap(),
            f.tokenizer
        );
        assert!(!f.client.store.holds(&ObjectRef::of(&f.weights)));
        assert!(
            !f.client.store.root().join("holds").exists(),
            "single-writer store must never create holds/ directory"
        );
        let pid = std::process::id();
        assert!(
            f.client
                .store
                .holders_except(None, false)
                .unwrap()
                .get(&ObjectRef::of(&f.tokenizer).sha256)
                .is_some_and(|pids| pids.contains(&pid)),
            "Ready must hold a live in-process Hold"
        );
        drop(ready);
        assert!(
            !f.client
                .store
                .holders_except(None, false)
                .unwrap()
                .get(&ObjectRef::of(&f.tokenizer).sha256)
                .is_some_and(|pids| pids.contains(&pid)),
            "dropping Ready must release its in-process Hold"
        );
        let LoadOutcome::Missing { objects, .. } =
            f.client.load(all, LoadPolicy::Offline).await.unwrap()
        else {
            panic!()
        };
        assert_eq!(objects, [ObjectRef::of(&f.weights)]);
        assert!(matches!(
            f.client
                .load(only_token, LoadPolicy::Offline)
                .await
                .unwrap(),
            LoadOutcome::Ready(_)
        ));
    }

    #[tokio::test]
    async fn offline_can_verify_a_partial_local_mirror_without_visiting_the_origin() {
        let f = fixture();
        // The origin holds both objects. Only one of them is on the mirror.
        let mirror_dir = f._dir.path().join("mirror");
        let (_mirror_w, mirror) = crate::store::test_store(&mirror_dir);
        mirror.put_bytes(&f.tokenizer).unwrap();
        let client = Client::new(Config {
            cache_dir: f._dir.path().join("offline-cache"),
            endpoint: f.client.config.endpoint.clone(),
            mirror: Some(mirror_dir),
            token: None,
            ca_der: None,
        })
        .unwrap();
        let plan = LoadPlan::new(&f.name, Selection::All);
        let LoadOutcome::Missing { objects, .. } = client
            .load(plan.clone(), LoadPolicy::Offline)
            .await
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(objects, vec![ObjectRef::of(&f.weights)]);
        assert!(client.store.holds(&ObjectRef::of(&f.tokenizer)));
        assert!(!client.store.holds(&ObjectRef::of(&f.weights)));
        mirror.put_bytes(&f.weights).unwrap();
        assert!(matches!(
            client.load(plan, LoadPolicy::Offline).await.unwrap(),
            LoadOutcome::Ready(_)
        ));
    }

    #[tokio::test]
    async fn wait_is_exact_and_prefetch_deadline_keeps_a_followable_ticket() {
        let f = fixture();
        let plan = LoadPlan::new(&f.name, Selection::All);
        let LoadOutcome::Pending(mut ticket) = f
            .client
            .load(plan.clone(), LoadPolicy::Prefetch)
            .await
            .unwrap()
        else {
            panic!()
        };
        let result = ticket
            .wait_until(Instant::now(), std::future::pending())
            .await
            .unwrap();
        let LoadOutcome::Pending(t) = result else {
            panic!("deadline must retain a pending transfer")
        };
        ticket = t;
        let progress = ticket.subscribe();
        let ready = ticket.wait().await.unwrap();
        let bytes = (f.weights.len() + f.tokenizer.len()) as u64;
        assert_eq!(progress.borrow().bytes_total, Some(bytes));
        assert_eq!(progress.borrow().bytes_done, bytes);
        assert_eq!(ready.objects().len(), 2);
        let end = Instant::now() + std::time::Duration::from_secs(30);
        assert!(matches!(
            f.client
                .load(plan, LoadPolicy::Deadline(end))
                .await
                .unwrap(),
            LoadOutcome::Ready(_)
        ));
    }

    #[tokio::test]
    async fn ticket_planned_from_the_open_header_never_resolves_a_moved_source() {
        let f = fixture();
        let checkpoint = f.client.open(&f.name, &Open::default()).await.unwrap();
        let header = checkpoint.id().clone();
        // The app inspected the header and the source disappeared before admission.
        std::fs::remove_file(&f.name).unwrap();
        let ticket = checkpoint.ensure_ticket(&[token()]).unwrap();
        drop(checkpoint);
        let ready = ticket.wait().await.unwrap();
        assert_eq!(ready.checkpoint().id(), &header);
        assert_eq!(ready.objects(), &[ObjectRef::of(&f.tokenizer)]);
        assert!(!f.client.store.holds(&ObjectRef::of(&f.weights)));
        assert!(ready
            .checkpoint()
            .ensure_ticket(&[])
            .unwrap()
            .wait()
            .await
            .is_err());
    }

    #[tokio::test]
    async fn cancellation_detaches_one_waiter_and_another_finishes() {
        let f = fixture();
        let plan = LoadPlan::new(&f.name, Selection::All);
        let kept = f.client.ensure(plan.clone()).unwrap();
        let canceled = f.client.ensure(plan).unwrap();
        assert!(canceled
            .wait_until(
                Instant::now() + std::time::Duration::from_secs(30),
                std::future::ready(())
            )
            .await
            .unwrap_err()
            .detail
            .contains("canceled"));
        assert_eq!(kept.wait().await.unwrap().objects().len(), 2);
    }

    #[tokio::test]
    async fn late_missing_chunk_and_asset_are_repaired_once_and_offline_stays_local() {
        let f = fixture();
        let checkpoint = f.client.open(&f.name, &Open::default()).await.unwrap();
        let model = checkpoint.component("model").unwrap();
        assert_eq!(model.asset("tokenizer.json").unwrap(), f.tokenizer);
        assert!(!f.client.store.holds(&ObjectRef::of(&f.weights)));
        assert_eq!(model.read_decoded("weight").unwrap(), f.weights);
        let path = f.client.store.path(&ObjectRef::of(&f.tokenizer)).unwrap();
        std::fs::remove_file(&path).unwrap();
        let offline = f
            .client
            .open(
                &f.name,
                &Open {
                    local_files_only: true,
                    ..Open::default()
                },
            )
            .await
            .unwrap();
        assert!(offline
            .component("model")
            .unwrap()
            .asset("tokenizer.json")
            .is_err());
        assert!(!path.exists());
        assert_eq!(model.asset("tokenizer.json").unwrap(), f.tokenizer);
        assert_eq!(std::fs::read(&path).unwrap(), f.tokenizer);
    }

    #[tokio::test]
    async fn invalid_selections_fail_before_fetching_a_valid_prefix() {
        let f = fixture();
        for choice in [
            Selection::ExactComponents(vec![]),
            Selection::Components(vec![]),
            Selection::Tensors {
                component: "model".into(),
                keys: vec![],
            },
            Selection::Assets {
                component: "model".into(),
                names: Some(vec![]),
            },
            Selection::ExactComponents(vec!["model".into(), "ghost".into()]),
            Selection::Assets {
                component: "model".into(),
                names: Some(vec!["unknown".into()]),
            },
        ] {
            assert!(f
                .client
                .load(
                    LoadPlan::new(&f.name, token()).requiring(choice),
                    LoadPolicy::Wait
                )
                .await
                .is_err());
        }
        assert!(!f.client.store.holds(&ObjectRef::of(&f.tokenizer)));
        assert!(!f.client.store.holds(&ObjectRef::of(&f.weights)));
    }

    #[tokio::test]
    async fn offline_wrong_length_header_fails_integrity_without_unlinking_leased_blob() {
        let f = fixture();
        let x = ObjectRef::of(&f.weights);

        // Caller A loads and pins valid blob X via Ready.
        let LoadOutcome::Ready(ready) = f
            .client
            .load(
                LoadPlan::new(
                    &f.name,
                    Selection::Tensors {
                        component: "model".into(),
                        keys: vec!["weight".into()],
                    },
                ),
                LoadPolicy::Wait,
            )
            .await
            .unwrap()
        else {
            panic!("expected Ready for valid blob")
        };
        assert!(f.client.store.holds(&x));
        assert!(
            f.client
                .store
                .holders_except(None, false)
                .unwrap()
                .contains_key(&x.sha256)
        );

        // Caller B presents a bad header citing (X.sha256, L + 1) in offline mode.
        let (mut bad_header, _, _) = crate::store::file::tests::fixture();
        bad_header.chunks[0].length = x.length + 1;
        let bad_path = f._dir.path().join("bad-length.cozytensors");
        std::fs::write(&bad_path, bad_header.to_cbor().unwrap()).unwrap();

        let err = f
            .client
            .load(
                LoadPlan::new(
                    bad_path.to_string_lossy(),
                    Selection::Tensors {
                        component: "model".into(),
                        keys: vec!["weight".into()],
                    },
                ),
                LoadPolicy::Offline,
            )
            .await
            .unwrap_err();
        assert_eq!(err.kind, Kind::Integrity);
        assert!(f.client.store.holds(&x), "valid leased blob X must remain intact");
        assert_eq!(
            ready
                .checkpoint()
                .component("model")
                .unwrap()
                .read_decoded("weight")
                .unwrap(),
            f.weights
        );
    }

    #[tokio::test]
    async fn offline_cached_named_model_and_local_ref_work_with_readonly_blob_only_mirror() {
        #[cfg(unix)]
        struct RestorePerms(Vec<std::path::PathBuf>);
        #[cfg(unix)]
        impl Drop for RestorePerms {
            fn drop(&mut self) {
                use std::os::unix::fs::PermissionsExt;
                for path in self.0.iter().rev() {
                    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755));
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (header, weights, tokenizer) = crate::store::file::tests::fixture();
        let weights_ref = ObjectRef::of(&weights);

        let seed_cache = |cache_dir: &Path| {
            let (_w, store) = crate::store::test_store(cache_dir);
            let header_ref = store.put_bytes(&header.to_cbor().unwrap()).unwrap();
            store.put_bytes(&tokenizer).unwrap();
            let tree_doc =
                crate::format::Tree::of("f32", header_ref, &std::collections::BTreeMap::new())
                    .unwrap();
            let tree_ref = store.put_tree(&tree_doc).unwrap();
            store
                .update_ref("org/model", |_| {
                    let mut model = crate::format::Model::new("org/model");
                    model.set_lane("1.0.0", "f32", tree_ref.clone());
                    Some(model)
                })
                .unwrap();
            store
                .update_ref("local/my-model", |_| {
                    let mut model = crate::format::Model::new("local/my-model");
                    model.add_checkpoint(tree_ref.clone());
                    Some(model)
                })
                .unwrap();
        };

        // Case 1: blob-only read-only mirror containing ONLY blobs/<weights> (no refs/, no format).
        let cache_1 = dir.path().join("cache-1");
        seed_cache(&cache_1);
        let mirror_dir = dir.path().join("mirror");
        let mirror_blob = mirror_dir.join(weights_ref.key());
        std::fs::create_dir_all(mirror_blob.parent().unwrap()).unwrap();
        std::fs::write(&mirror_blob, &weights).unwrap();

        #[cfg(unix)]
        let _restore_mirror = {
            use std::os::unix::fs::PermissionsExt;
            let shard_b = mirror_blob.parent().unwrap().to_path_buf();
            let shard_a = shard_b.parent().unwrap().to_path_buf();
            let blobs_dir = shard_a.parent().unwrap().to_path_buf();
            std::fs::set_permissions(&mirror_blob, std::fs::Permissions::from_mode(0o444))
                .unwrap();
            let dirs = vec![shard_b, shard_a, blobs_dir, mirror_dir.clone()];
            for d in &dirs {
                std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o555)).unwrap();
            }
            RestorePerms(dirs)
        };

        let client_1 = Client::new(Config {
            cache_dir: cache_1,
            endpoint: "https://example.invalid".into(),
            mirror: Some(mirror_dir.clone()),
            token: None,
            ca_der: None,
        })
        .unwrap();

        let LoadOutcome::Ready(ready) = client_1
            .load(LoadPlan::new("org/model@1.0.0", Selection::All), LoadPolicy::Offline)
            .await
            .unwrap()
        else {
            panic!("expected Ready from cached ref + read-only blob mirror")
        };
        assert_eq!(
            ready
                .checkpoint()
                .component("model")
                .unwrap()
                .read_decoded("weight")
                .unwrap(),
            weights
        );
        assert!(!mirror_dir.join("format").exists(), "mirror must not be mutated");
        assert!(!mirror_dir.join("refs").exists(), "mirror must not be mutated");

        // local/ models also resolve from the local store even when a read-only mirror is set.
        let LoadOutcome::Ready(local_ready) = client_1
            .load(LoadPlan::new("local/my-model", Selection::All), LoadPolicy::Offline)
            .await
            .unwrap()
        else {
            panic!("expected Ready for local/ model with read-only mirror")
        };
        assert_eq!(
            local_ready
                .checkpoint()
                .component("model")
                .unwrap()
                .asset("tokenizer.json")
                .unwrap(),
            tokenizer
        );

        // Case 2: empty read-only mirror returns Missing { objects: [weights] } with zero writes.
        let cache_2 = dir.path().join("cache-2");
        seed_cache(&cache_2);
        let empty_mirror = dir.path().join("empty-mirror");
        std::fs::create_dir_all(&empty_mirror).unwrap();
        #[cfg(unix)]
        let _restore_empty = {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&empty_mirror, std::fs::Permissions::from_mode(0o555))
                .unwrap();
            RestorePerms(vec![empty_mirror.clone()])
        };

        let client_2 = Client::new(Config {
            cache_dir: cache_2,
            endpoint: "https://example.invalid".into(),
            mirror: Some(empty_mirror.clone()),
            token: None,
            ca_der: None,
        })
        .unwrap();

        let LoadOutcome::Missing { objects, .. } = client_2
            .load(LoadPlan::new("org/model@1.0.0", Selection::All), LoadPolicy::Offline)
            .await
            .unwrap()
        else {
            panic!("expected Missing when weights are absent from both cache and mirror")
        };
        assert_eq!(objects, vec![weights_ref]);
        assert!(!empty_mirror.join("format").exists());
        assert!(!empty_mirror.join("refs").exists());
    }

    #[tokio::test]
    async fn foreground_deadline_load_does_not_block_on_slow_volume_write_back() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let f = fixture();
        let mirror_dir = f._dir.path().join("mirror");
        std::fs::create_dir_all(&mirror_dir).unwrap();

        // Since tfs-309 / TV-8, directory/file origins carry no Hub publicity declaration and
        // never write back to shared volumes; serve the fixture over a loopback HTTP origin
        // emitting `Cache-Control: public` so real volume write-backs are exercised.
        let weights_obj = ObjectRef::of(&f.weights);
        let tokenizer_obj = ObjectRef::of(&f.tokenizer);
        let blobs = Arc::new(std::collections::HashMap::from([
            (weights_obj.sha256.clone(), f.weights.clone()),
            (tokenizer_obj.sha256.clone(), f.tokenizer.clone()),
        ]));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_base = format!("http://{}", listener.local_addr().unwrap());
        let _local_origin = crate::fetch::policy::declare_local_for_test(&origin_base);

        let srv_blobs = Arc::clone(&blobs);
        let server = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let blobs = Arc::clone(&srv_blobs);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = match sock.read(&mut buf).await {
                        Ok(n) if n > 0 => n,
                        _ => return,
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first = req.lines().next().unwrap_or("");
                    let path = first
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("")
                        .split('?')
                        .next()
                        .unwrap_or("");
                    let sha = path.rsplit('/').next().unwrap_or("");
                    let Some(data) = blobs.get(sha) else {
                        let _ = sock
                            .write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await;
                        return;
                    };
                    let range = req.lines().find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim().eq_ignore_ascii_case("range").then(|| v.trim())
                    });
                    if let Some(spec) = range.and_then(|r| r.strip_prefix("bytes=")) {
                        let (a, b) = spec.split_once('-').unwrap();
                        let start: usize = a.parse().unwrap();
                        let end: usize = b.parse::<usize>().unwrap().min(data.len() - 1);
                        let slice = &data[start..=end];
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\nCache-Control: public, max-age=300\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len(),
                            slice.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(slice).await;
                    } else {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nCache-Control: public, max-age=300\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            data.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(data).await;
                    }
                });
            }
        });

        let client = Client::new(Config {
            cache_dir: f._dir.path().join("wb-cache"),
            endpoint: origin_base,
            mirror: Some(mirror_dir.clone()),
            token: None,
            ca_der: None,
        })
        .unwrap();

        // Hold all volume write-backs open so any synchronous `settled().await` would block
        // past the foreground deadline.
        let (release_wb, wb_gate) = tokio::sync::watch::channel(false);
        client.transfers.set_write_back_gate(wb_gate);

        // Background Prefetch downloads weights and leaves a slow write-back in flight.
        let prefetch_plan = LoadPlan::new(
            &f.name,
            Selection::Tensors {
                component: "model".into(),
                keys: vec!["weight".into()],
            },
        );
        let LoadOutcome::Pending(prefetch_ticket) = client
            .load(prefetch_plan, LoadPolicy::Prefetch)
            .await
            .unwrap()
        else {
            panic!("expected Pending ticket from Prefetch")
        };
        let _prefetched = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            prefetch_ticket.wait(),
        )
        .await
        .expect("prefetch must not block on slow volume write-back")
        .unwrap();

        // Small foreground Deadline request must complete Ready immediately while write-back is
        // still blocked on `release_wb`.
        let deadline = Instant::now() + std::time::Duration::from_millis(500);
        let LoadOutcome::Ready(ready) = client
            .load(LoadPlan::new(&f.name, token()), LoadPolicy::Deadline(deadline))
            .await
            .unwrap()
        else {
            panic!("foreground Deadline load blocked on slow volume write-back")
        };
        assert_eq!(
            ready
                .checkpoint()
                .component("model")
                .unwrap()
                .asset("tokenizer.json")
                .unwrap(),
            f.tokenizer
        );
        assert!(
            release_wb.receiver_count() > 1,
            "detached write-back settlement must still be pending before gate release"
        );

        // Release the write-back gate and verify all detached background tasks settle cleanly.
        let _ = release_wb.send(true);
        drop(ready);
        drop(_prefetched);
        drop(client);
        tokio::time::timeout(std::time::Duration::from_secs(2), release_wb.closed())
            .await
            .expect("detached background write-back settlement must finish cleanly");
        assert!(
            mirror_dir.join(weights_obj.key()).exists(),
            "public prefetched weights must land on mirror volume after write-back gate releases"
        );
        assert!(
            mirror_dir.join(tokenizer_obj.key()).exists(),
            "public foreground asset must land on mirror volume after write-back gate releases"
        );
        server.abort();
    }

    #[tokio::test]
    async fn empty_load_plan_fails_immediately_even_with_expired_deadline() {
        let f = fixture();
        let mut empty = LoadPlan::new(&f.name, Selection::All);
        empty.selections.clear();

        let err = f.client.ensure(empty.clone()).unwrap_err();
        assert_eq!(err.kind, Kind::Invalid);

        let err = f
            .client
            .load(empty.clone(), LoadPolicy::Deadline(Instant::now()))
            .await
            .unwrap_err();
        assert_eq!(err.kind, Kind::Invalid);

        let err = f
            .client
            .load(empty, LoadPolicy::Prefetch)
            .await
            .unwrap_err();
        assert_eq!(err.kind, Kind::Invalid);

        let empty_choice = LoadPlan::new(&f.name, Selection::ExactComponents(vec![]));
        let err = f
            .client
            .load(empty_choice, LoadPolicy::Deadline(Instant::now()))
            .await
            .unwrap_err();
        assert_eq!(err.kind, Kind::Invalid);
    }
}
