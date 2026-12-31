//! The `ComputeMachine` abstraction behind [`crate::link::Link`]:
//! - [`RemoteMachine`]: pinned-TLS HTTP/2 control + HTTP/1.1 bulk lanes via `machine_client`.
//! - [`InProcessMachine`]: direct in-process adapter over `cozy_runtime::in_process::InProcessMachine`
//!   (no TLS, HTTP, or Cozy-Cap framing), ready for Slice 2 to run `local` in-process.
use std::{
    future::Future,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use api::{ids::Digest, machine as v1};
use api::machine::capability::MlDsa65Keypair;
use futures_util::{Stream, StreamExt as _, TryStreamExt as _};
use tokio::io::{AsyncReadExt as _, AsyncSeekExt as _};

use crate::{
    lanes::{self, Leg, Ranged},
    link::{LANES, LinkError},
    machine_client::{Auth, Bulk, Error as MachineError, Machine, Output, OutputAt, Preview},
    store,
};

/// What an upload reads from its file at a time on a remote bulk lane.
const FRAME: usize = 64 << 10;

/// Boxed, `Send` future returned by object-safe [`ComputeMachine`] methods.
pub(crate) type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Boxed, `Send` stream returned by [`ComputeMachine`] streaming methods.
pub(crate) type MachineStream<T> = Pin<Box<dyn Stream<Item = Result<T, MachineError>> + Send>>;

/// Options for single-object upload (`ComputeMachine::write_object` / `Link::write`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WriteOptions {
    pub(crate) lanes: usize,
    pub(crate) part: u64,
    /// Speculative background prefetch upload that must not reset a rental's idle clock.
    pub(crate) background: bool,
}

/// Transport-agnostic contract between Calcifer and any compute machine (remote pinned-TLS
/// Engine or in-process local engine).
pub(crate) trait ComputeMachine: Send + Sync + 'static {
    /// Stable identifier for this machine instance (used e.g. to cache private-storage probes).
    fn identity(&self) -> String;

    /// Ends the connection to a remote machine, every view of it included, and answers a last one ([`Machine::cut`]).
    fn cut(&self) -> Option<Arc<dyn ComputeMachine>> {
        None
    }

    /// Returns a view of this machine scoped to a local private project workspace.
    fn with_private(&self, scope: crate::private_io::Scope) -> Arc<dyn ComputeMachine>;

    /// Returns a view of this machine scoped to an encrypted project's remote worker vault
    /// (`Cozy-Project-Scope`). No-op on local in-process machines.
    fn with_project_scope(
        &self,
        scope: Option<crate::project::vault::ProjectWorkerScope>,
    ) -> Arc<dyn ComputeMachine>;

    /// The machine for work of a project, with what it opens its files with there, if the machine keeps them.
    fn with_store(&self, store: crate::hosted::Store) -> Arc<dyn ComputeMachine>;

    /// The machine as the rental that it is.
    fn rented(&self, rented: crate::hosted::Rented) -> Arc<dyn ComputeMachine>;

    /// Verifies that the machine can protect private project execution storage.
    fn probe_private(&self) -> BoxFuture<'_, Result<(), MachineError>>;

    /// Notifies the local machine that project `id`'s folder is gone.
    fn project_gone<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), MachineError>>;

    /// Notifies the local machine that a project's vault view is gone.
    fn project_gone_at<'a>(&'a self, gone: &'a v1::ViewGone) -> BoxFuture<'a, Result<(), MachineError>>;

    /// Seals and closes the currently selected private project workspace.
    fn close_private(&self) -> BoxFuture<'_, Result<(), MachineError>>;

    /// Submits a batch of runs (plus inline carried objects), optionally opening the event stream
    /// for `batch.follow` in the same call. Requires a [`crate::placement::Placed`] proof minted by
    /// `placement` so no dispatch path can skip the encrypted-project peer trust rule.
    fn submit_batch<'a>(
        &'a self,
        placed: &'a crate::placement::Placed,
        batch: &'a v1::RunBatch,
    ) -> BoxFuture<'a, Result<(Vec<Result<v1::RunState, MachineError>>, Option<MachineStream<v1::RunEvent>>), MachineError>>;

    /// Submits a machine update run (`POST /v1/runs`).
    fn submit_update<'a>(&'a self, run: &'a v1::RunRequest) -> BoxFuture<'a, Result<v1::RunState, MachineError>>;

    /// Follows a run's event log after `after`.
    fn events<'a>(&'a self, id: &'a str, after: u64) -> BoxFuture<'a, Result<MachineStream<v1::RunEvent>, MachineError>>;

    /// Keeps the GPU of run `id`'s project free for its next ask, until it's dropped (`path::HOLD`).
    fn hold<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<MachineStream<()>, MachineError>>;

    /// Replaces the upcoming jobs list (`PUT /v1/upcoming`).
    fn upcoming<'a>(&'a self, list: &'a v1::Upcoming) -> BoxFuture<'a, Result<(), MachineError>>;

    /// Replaces the prepare demand list (`PUT /v1/prepare`).
    fn prepare<'a>(&'a self, list: &'a v1::Prepare) -> BoxFuture<'a, Result<(), MachineError>>;

    /// Lists runs newest-first before `before`, up to `limit`.
    fn runs(&self, before: u64, limit: u32) -> BoxFuture<'_, Result<v1::RunList, MachineError>>;

    /// Fetches the machine's current status snapshot.
    fn status(&self) -> BoxFuture<'_, Result<v1::StatusFrame, MachineError>>;

    /// Streams status frames whenever the machine's state changes.
    fn watch(&self) -> BoxFuture<'_, Result<MachineStream<v1::StatusFrame>, MachineError>>;

    /// Renews a rental's idle clock and returns the updated status frame.
    fn keepalive(&self) -> BoxFuture<'_, Result<v1::StatusFrame, MachineError>>;

    /// Halts speculative load-ahead and terminates idle GPU executors/daemons without restarting.
    fn evict(&self) -> BoxFuture<'_, Result<v1::Evicted, MachineError>>;

    /// Deterministically replays the active boot of `Engine::NodeScheduler`'s WAL (`cl-1443`).
    fn scheduler_replay(&self, from_seq: Option<u64>) -> BoxFuture<'_, Result<v1::SchedulerReplayReport, MachineError>>;

    /// Removes a cached model from the machine's store.
    fn remove_model<'a>(&'a self, asked: &'a v1::RemoveModel) -> BoxFuture<'a, Result<v1::RemovedModel, MachineError>>;

    /// Reads the newest `lines` whole lines (0: all) of `log`, optionally filtered from `since_ms`.
    fn read_log<'a>(&'a self, log: &'a str, lines: u64, since_ms: Option<i64>) -> BoxFuture<'a, Result<Vec<u8>, MachineError>>;

    /// Follows `log` starting from `lines` or cursor `after`.
    fn follow_log<'a>(
        &'a self,
        log: &'a str,
        lines: u64,
        after: Option<&'a str>,
    ) -> BoxFuture<'a, Result<MachineStream<v1::LogLines>, MachineError>>;

    /// Streams GPU gauge readings once per second while followed.
    fn follow_gpus(&self) -> BoxFuture<'_, Result<MachineStream<v1::GpuUse>, MachineError>>;

    /// Returns the run's newest preview, or `None` while it has none.
    fn preview<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<Option<Preview>, MachineError>>;

    /// Requests cancellation of run `id`.
    fn cancel<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<v1::RunState, MachineError>>;

    /// Purges a terminal run's artifacts, blobs, staging/scratch, and journal rows on remote machines.
    fn purge_artifacts<'a>(&'a self, _id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(async { Ok(()) })
    }

    /// The selected project's files that this computer's machine holds go, but for those a run may use since `since_ms`, as those `gone` (by hash) were
    /// deleted for good; whether any of what's over was kept.
    fn clear_private(&self, _since_ms: i64, _gone: Vec<String>) -> BoxFuture<'_, Result<bool, MachineError>> {
        Box::pin(async { Ok(false) })
    }

    /// Marks exported outputs as durably saved on the client (`POST /v1/outputs/saved`) so
    /// disk-pressure reclaim may evict saved outputs while never evicting unsaved ones.
    fn mark_outputs_saved<'a>(
        &'a self,
        _req: &'a v1::SavedOutputsRequest,
    ) -> BoxFuture<'a, Result<v1::SavedOutputsResponse, MachineError>> {
        Box::pin(async { Ok(v1::SavedOutputsResponse::default()) })
    }

    /// Locks a remote worker vault scope (`POST /v1/vault-scopes/{scope}/lock`), flushing
    /// `journal.sealed`, dropping its SQLite handle, and zeroizing its key from RAM. This computer's runs `cancel` end there.
    fn lock_vault_scope<'a>(&'a self, _scope: &'a str, _cancel: &'a [String]) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(async { Ok(()) })
    }

    /// Creates or extends a remote artifact lease (`POST /v1/artifacts/lease`).
    fn lease_artifact<'a>(
        &'a self,
        req: &'a v1::ArtifactLeaseRequest,
    ) -> BoxFuture<'a, Result<v1::ArtifactLease, MachineError>>;

    /// Explicitly releases a remote artifact lease early (`DELETE /v1/artifacts/lease/{id}`).
    fn release_artifact_lease<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), MachineError>>;

    /// Queries held byte ranges for a single object digest.
    fn held<'a>(&'a self, digest: &'a str) -> BoxFuture<'a, Result<v1::Ranges, MachineError>>;

    /// Queries held byte ranges for multiple object digests in one call.
    fn held_many<'a>(&'a self, digests: &'a [String]) -> BoxFuture<'a, Result<Vec<v1::HeldObject>, MachineError>>;

    /// Lands multiple whole objects in one call, returning what the machine holds of each in order.
    fn write_many(&self, objects: Vec<(Digest, u64, PathBuf)>, background: bool) -> BoxFuture<'_, Result<Vec<v1::Ranges>, LinkError>>;

    /// Lands a single object from `path`, reporting progress `(landed_bytes, optional_bytes_per_sec)`.
    fn write_object<'a>(
        &'a self,
        digest: &'a Digest,
        length: u64,
        path: &'a Path,
        held: v1::Ranges,
        options: WriteOptions,
        progress: &'a mut (dyn FnMut(u64, Option<f64>) + Send),
    ) -> BoxFuture<'a, Result<(), LinkError>>;

    /// Gives the output `digest` a second name, `dest`, on a machine that keeps it on this computer. False: `read_output` has it.
    fn link_output<'a>(&'a self, _target: &'a OutputAt, _digest: &'a str, _dest: &'a Path) -> BoxFuture<'a, Result<bool, MachineError>> {
        Box::pin(async { Ok(false) })
    }

    /// Reads `[range.0, range.1)` (or all when `range.1 <= range.0`) of an output at revision `rev`
    /// (0: newest). `lane` and `fresh` are hints for multi-lane HTTP transports.
    fn read_output<'a>(
        &'a self,
        lane: usize,
        fresh: bool,
        target: &'a OutputAt,
        range: (u64, u64),
        rev: u64,
    ) -> BoxFuture<'a, Result<Output, MachineError>>;
}

/// Remote machine backed by `machine_client::Machine` (pinned-TLS HTTP/2 control + HTTP/1.1 bulk lanes).
#[derive(Clone)]
pub(crate) struct RemoteMachine {
    machine: Machine,
    /// The bulk lanes, kept across transfers: a project's many small files reuse connections.
    lanes: Arc<Mutex<Vec<Option<Bulk>>>>,
}

impl RemoteMachine {
    pub(crate) fn new(
        endpoint: &store::Endpoint,
        key: MlDsa65Keypair,
        is_rental: bool,
        scratch_secret: Option<Arc<project_vault::wrap::ScratchVaultSecret>>,
    ) -> Result<Self, LinkError> {
        let auth = Auth::Key {
            key: Arc::new(key),
            pin: endpoint.pin,
            legacy_rental_worker: is_rental.then(|| endpoint.worker_id.clone()),
        };
        let mut machine =
            Machine::with_addresses(&endpoint.address, &endpoint.addresses, endpoint.pin, auth)?;
        if let Some(secret) = scratch_secret {
            machine = machine.with_scratch_secret(secret);
        }
        Ok(Self {
            machine,
            lanes: Arc::new(Mutex::new(vec![None; LANES])),
        })
    }

    /// Bulk lane `i`, connected again when `fresh`.
    fn lane(&self, i: usize, fresh: bool) -> Option<Bulk> {
        let mut lanes = self.lanes.lock().unwrap_or_else(|e| e.into_inner());
        if fresh || lanes[i].is_none() {
            lanes[i] = self.machine.bulk().ok();
        }
        lanes[i].clone()
    }
}

impl ComputeMachine for RemoteMachine {
    fn identity(&self) -> String {
        self.machine.identity()
    }

    fn cut(&self) -> Option<Arc<dyn ComputeMachine>> {
        Some(Arc::new(Self { machine: self.machine.cut(), lanes: Arc::new(Mutex::new(vec![None; LANES])) }))
    }

    fn with_private(&self, scope: crate::private_io::Scope) -> Arc<dyn ComputeMachine> {
        Arc::new(Self {
            machine: self.machine.with_private(scope),
            lanes: Arc::new(Mutex::new(vec![None; LANES])),
        })
    }

    fn with_project_scope(
        &self,
        scope: Option<crate::project::vault::ProjectWorkerScope>,
    ) -> Arc<dyn ComputeMachine> {
        Arc::new(Self {
            machine: self.machine.with_project_scope(scope),
            lanes: Arc::new(Mutex::new(vec![None; LANES])),
        })
    }

    fn with_store(&self, store: crate::hosted::Store) -> Arc<dyn ComputeMachine> {
        Arc::new(Self { machine: self.machine.with_store(store), lanes: Arc::new(Mutex::new(vec![None; LANES])) })
    }

    fn rented(&self, rented: crate::hosted::Rented) -> Arc<dyn ComputeMachine> {
        Arc::new(Self { machine: self.machine.rented(rented), lanes: Arc::new(Mutex::new(vec![None; LANES])) })
    }

    fn probe_private(&self) -> BoxFuture<'_, Result<(), MachineError>> {
        Box::pin(self.machine.probe_private())
    }

    fn project_gone<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(self.machine.project_gone(id))
    }

    fn project_gone_at<'a>(&'a self, gone: &'a v1::ViewGone) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(self.machine.project_gone_at(gone))
    }

    fn close_private(&self) -> BoxFuture<'_, Result<(), MachineError>> {
        Box::pin(self.machine.close_private())
    }

    fn submit_batch<'a>(
        &'a self,
        _placed: &'a crate::placement::Placed,
        batch: &'a v1::RunBatch,
    ) -> BoxFuture<'a, Result<(Vec<Result<v1::RunState, MachineError>>, Option<MachineStream<v1::RunEvent>>), MachineError>> {
        Box::pin(async move {
            let (answers, events) = self.machine.submit_batch(batch).await?;
            Ok((answers, events.map(|stream| stream as MachineStream<v1::RunEvent>)))
        })
    }

    fn submit_update<'a>(&'a self, run: &'a v1::RunRequest) -> BoxFuture<'a, Result<v1::RunState, MachineError>> {
        Box::pin(self.machine.submit(run))
    }

    fn events<'a>(&'a self, id: &'a str, after: u64) -> BoxFuture<'a, Result<MachineStream<v1::RunEvent>, MachineError>> {
        Box::pin(async move {
            let stream = self.machine.events(id, after).await?;
            Ok(Box::pin(stream) as MachineStream<v1::RunEvent>)
        })
    }

    fn hold<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<MachineStream<()>, MachineError>> {
        Box::pin(async move { Ok(Box::pin(self.machine.hold(id).await?) as MachineStream<()>) })
    }

    fn upcoming<'a>(&'a self, list: &'a v1::Upcoming) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(self.machine.upcoming(list))
    }

    fn prepare<'a>(&'a self, list: &'a v1::Prepare) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(self.machine.prepare(list))
    }

    fn runs(&self, before: u64, limit: u32) -> BoxFuture<'_, Result<v1::RunList, MachineError>> {
        Box::pin(self.machine.runs(before, limit))
    }

    fn status(&self) -> BoxFuture<'_, Result<v1::StatusFrame, MachineError>> {
        Box::pin(self.machine.status())
    }

    fn watch(&self) -> BoxFuture<'_, Result<MachineStream<v1::StatusFrame>, MachineError>> {
        Box::pin(async move {
            let stream = self.machine.watch().await?;
            Ok(Box::pin(stream) as MachineStream<v1::StatusFrame>)
        })
    }

    fn keepalive(&self) -> BoxFuture<'_, Result<v1::StatusFrame, MachineError>> {
        Box::pin(self.machine.keepalive())
    }

    fn evict(&self) -> BoxFuture<'_, Result<v1::Evicted, MachineError>> {
        Box::pin(self.machine.evict())
    }

    fn scheduler_replay(&self, from_seq: Option<u64>) -> BoxFuture<'_, Result<v1::SchedulerReplayReport, MachineError>> {
        Box::pin(self.machine.scheduler_replay(from_seq))
    }

    fn remove_model<'a>(&'a self, asked: &'a v1::RemoveModel) -> BoxFuture<'a, Result<v1::RemovedModel, MachineError>> {
        Box::pin(self.machine.remove_model(asked))
    }

    fn read_log<'a>(&'a self, log: &'a str, lines: u64, since_ms: Option<i64>) -> BoxFuture<'a, Result<Vec<u8>, MachineError>> {
        Box::pin(async move { Ok(self.machine.log(log, lines, since_ms).await?.to_vec()) })
    }

    fn follow_log<'a>(
        &'a self,
        log: &'a str,
        lines: u64,
        after: Option<&'a str>,
    ) -> BoxFuture<'a, Result<MachineStream<v1::LogLines>, MachineError>> {
        Box::pin(async move {
            let stream = self.machine.follow_log(log, lines, after).await?;
            Ok(Box::pin(stream) as MachineStream<v1::LogLines>)
        })
    }

    fn follow_gpus(&self) -> BoxFuture<'_, Result<MachineStream<v1::GpuUse>, MachineError>> {
        Box::pin(async move {
            let stream = self.machine.follow_gpus().await?;
            Ok(Box::pin(stream) as MachineStream<v1::GpuUse>)
        })
    }

    fn preview<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<Option<Preview>, MachineError>> {
        Box::pin(self.machine.preview(id))
    }

    fn cancel<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<v1::RunState, MachineError>> {
        Box::pin(self.machine.cancel(id))
    }

    fn purge_artifacts<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(self.machine.purge_artifacts(id))
    }

    fn mark_outputs_saved<'a>(
        &'a self,
        req: &'a v1::SavedOutputsRequest,
    ) -> BoxFuture<'a, Result<v1::SavedOutputsResponse, MachineError>> {
        Box::pin(self.machine.mark_outputs_saved(req))
    }

    fn lock_vault_scope<'a>(&'a self, scope: &'a str, cancel: &'a [String]) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(async move { self.machine.lock_vault_scope(scope, cancel).await.map(|_| ()) })
    }

    fn lease_artifact<'a>(
        &'a self,
        req: &'a v1::ArtifactLeaseRequest,
    ) -> BoxFuture<'a, Result<v1::ArtifactLease, MachineError>> {
        Box::pin(self.machine.lease_artifact(req))
    }

    fn release_artifact_lease<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(self.machine.release_artifact_lease(id))
    }

    fn held<'a>(&'a self, digest: &'a str) -> BoxFuture<'a, Result<v1::Ranges, MachineError>> {
        Box::pin(self.machine.held(digest))
    }

    fn held_many<'a>(&'a self, digests: &'a [String]) -> BoxFuture<'a, Result<Vec<v1::HeldObject>, MachineError>> {
        Box::pin(self.machine.held_many(digests))
    }

    fn write_many(&self, objects: Vec<(Digest, u64, PathBuf)>, background: bool) -> BoxFuture<'_, Result<Vec<v1::Ranges>, LinkError>> {
        Box::pin(async move {
            let names: Vec<String> = objects.iter().map(|(digest, ..)| digest.to_string()).collect();
            let framed: Vec<(Vec<u8>, u64, PathBuf)> = (objects.into_iter())
                .map(|(digest, length, path)| {
                    let mut line = serde_json::to_vec(&v1::ObjectHeader { digest: digest.to_string(), length }).unwrap_or_default();
                    line.push(b'\n');
                    (line, length, path)
                })
                .collect();
            let total: u64 = framed.iter().map(|(line, length, _)| line.len() as u64 + length).sum();
            let (mut broke, mut openings) = (false, 0);
            let held = loop {
                let lane = self.lane(0, broke).ok_or_else(|| LinkError::Unreachable("no connection to the machine".into()))?;
                let body = futures_util::stream::iter(framed.clone()).then(|(line, length, path)| async move {
                    let data = tokio::fs::read(&path).await?;
                    if data.len() as u64 != length {
                        return Err(std::io::Error::other(format!("{} changed: {} bytes, not {length}", path.display(), data.len())));
                    }
                    Ok::<_, std::io::Error>(bytes::Bytes::from([line, data].concat()))
                });
                match lane.put_objects(total, reqwest::Body::wrap_stream(body), background).await {
                    Ok(answer) => break answer,
                    Err(MachineError::Transport(_)) if !broke => {
                        broke = true;
                        // A project the machine has closed is open again once anything is asked in it.
                        let _ = self.machine.held_many(&[]).await;
                    }
                    Err(MachineError::Opened(_)) if openings < crate::machine_client::OPENINGS => openings += 1,
                    Err(err) => return Err(err.into()),
                }
            };
            if held.len() != names.len() || held.iter().zip(&names).any(|(h, n)| h.digest != *n) {
                return Err(LinkError::Unanswered("the machine answered for other objects than sent".into()));
            }
            Ok(held.into_iter().map(|h| h.ranges).collect())
        })
    }

    fn write_object<'a>(
        &'a self,
        digest: &'a Digest,
        length: u64,
        path: &'a Path,
        mut held: v1::Ranges,
        options: WriteOptions,
        progress: &'a mut (dyn FnMut(u64, Option<f64>) + Send),
    ) -> BoxFuture<'a, Result<(), LinkError>> {
        Box::pin(async move {
            let WriteOptions { lanes: flights, part: most, background } = options;
            let name = digest.to_string();
            // An empty object's ranges are empty whether the machine holds it or not, and it has no
            // parts: it goes as one empty PUT, which a machine that holds it answers at once.
            if length == 0 {
                let unreachable = || LinkError::Unreachable("no connection to the machine".into());
                let lane = self.lane(0, false).ok_or_else(unreachable)?;
                lane.put(&name, (0, 0, 0), Vec::new(), background).await?;
                progress(0, None);
                return Ok(());
            }
            if v1::held_bytes(&held) >= length {
                return Ok(());
            }
            let (from, started) = (v1::held_bytes(&held), Instant::now());
            let rate = |now: u64| {
                let seconds = started.elapsed().as_secs_f64().max(1e-3);
                Some(now.saturating_sub(from) as f64 / seconds)
            };
            progress(from, None);
            // The most the machine has said it holds, by its stream or a part's answer.
            let landed = Arc::new(AtomicU64::new(from));
            let mut unanswered = false;
            loop {
                let before = v1::held_bytes(&held);
                let parts = lanes::parts(&held, length, flights, most);
                let sent = lanes::transfer(parts, flights, |leg| {
                    let lane = self.lane(leg.lane, leg.fresh);
                    put(lane, name.clone(), path.to_owned(), length, leg, landed.clone(), background)
                });
                let tell = async {
                    // The machine says what it holds as bytes land; a machine that cannot say so is
                    // heard only through its parts' answers.
                    if let Ok(held) = self.machine.follow_held(&name, length).await {
                        let mut held = std::pin::pin!(held);
                        while let Some(Ok(now)) = held.next().await {
                            let now = landed.fetch_max(now, Ordering::Relaxed).max(now);
                            progress(now, rate(now));
                        }
                    }
                    std::future::pending::<()>().await
                };
                let sent = tokio::select! {
                    sent = sent => sent,
                    () = tell => unreachable!("it tells until the parts end"),
                };
                // A part answered with the whole object held: it is stored, with no HEAD to ask.
                let mut now = landed.load(Ordering::Relaxed);
                if now < length {
                    held = self.machine.held(&name).await?;
                    now = v1::held_bytes(&held);
                }
                if now >= length {
                    progress(length, rate(length));
                    return Ok(());
                }
                match sent {
                    Err(Ranged::Stop(e)) => return Err(e),
                    Err(Ranged::Again(message)) if now == before => {
                        return Err(LinkError::Unanswered(message));
                    }
                    // Every byte went and no answer came, as when the machine has closed the project and says so before it has read them.
                    // Asked what it holds, it's open again.
                    _ if now == before && !std::mem::replace(&mut unanswered, true) => {}
                    _ if now == before => {
                        return Err(LinkError::Unanswered(format!(
                            "the machine holds {now} of the {length} bytes of {digest} and took no more"
                        )));
                    }
                    _ => unanswered = false,
                }
            }
        })
    }

    fn read_output<'a>(
        &'a self,
        lane: usize,
        fresh: bool,
        target: &'a OutputAt,
        range: (u64, u64),
        rev: u64,
    ) -> BoxFuture<'a, Result<Output, MachineError>> {
        Box::pin(async move {
            // Whole-file reads of small outputs (`range == (0, 0)`) and tiny probes (e.g. 1-byte
            // existence checks) ride the already-warm HTTP/2 control connection when not retrying
            // on a fresh lane, avoiding a cold bulk-lane TCP + TLS 1.3 handshake.
            if !fresh && (range.1 <= range.0 || range.1 - range.0 <= 64) {
                return self.machine.get_output(target, range, rev).await;
            }
            let lane = self.lane(lane, fresh).ok_or_else(|| MachineError::Unreachable("no connection to the machine".into()))?;
            lane.get(target, range, rev).await
        })
    }
}

/// Lands one part from `path` on `lane`, moving `leg.at` past each byte handed to it and `landed`
/// to what the machine answers it holds.
async fn put(
    lane: Option<Bulk>,
    digest: String,
    path: PathBuf,
    total: u64,
    leg: Leg,
    landed: Arc<AtomicU64>,
    background: bool,
) -> Result<(), Ranged<LinkError>> {
    let lane = lane.ok_or_else(|| Ranged::Again("no connection to the machine".into()))?;
    let unreadable = |e: std::io::Error| {
        Ranged::Stop(LinkError::Refused {
            code: "input_unreadable".into(),
            message: format!("{}: {e}", path.display()),
            remedy: None,
            next: vec![],
        })
    };
    let mut file = tokio::fs::File::open(&path).await.map_err(unreadable)?;
    file.seek(std::io::SeekFrom::Start(leg.first))
        .await
        .map_err(unreadable)?;
    let length = leg.end - leg.first;
    let at = leg.at.clone();
    let body = tokio_util::io::ReaderStream::with_capacity(file.take(length), FRAME)
        .inspect_ok(move |bytes| {
            at.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        });
    match lane
        .put(&digest, (leg.first, length, total), reqwest::Body::wrap_stream(body), background)
        .await
    {
        Ok(held) => {
            landed.fetch_max(v1::held_bytes(&held), Ordering::Relaxed);
            Ok(())
        }
        Err(MachineError::Opened(message)) => {
            leg.at.store(leg.first, Ordering::Relaxed);
            Err(Ranged::Again(message))
        }
        Err(e) => match LinkError::from(e) {
            LinkError::Unreachable(message) | LinkError::Unanswered(message) | LinkError::Held(message) => {
                Err(Ranged::Again(message))
            }
            e => Err(Ranged::Stop(e)),
        },
    }
}

/// In-process local machine backed directly by [`cozy_runtime::in_process::InProcessMachine`].
#[derive(Clone)]
pub(crate) struct InProcessMachine {
    inner: cozy_runtime::in_process::InProcessMachine,
}

impl InProcessMachine {
    pub(crate) fn new(inner: cozy_runtime::in_process::InProcessMachine) -> Self {
        Self { inner }
    }
}

fn map_in_process_error(error: cozy_runtime::in_process::InProcessError) -> MachineError {
    MachineError::Refused {
        status: error.status,
        error: Box::new(error.error),
    }
}

fn map_in_process_stream<T: 'static>(
    stream: cozy_runtime::in_process::InProcessStream<T>,
) -> MachineStream<T> {
    Box::pin(stream.map_err(map_in_process_error))
}

impl ComputeMachine for InProcessMachine {
    fn identity(&self) -> String {
        self.inner.identity()
    }

    fn with_private(&self, scope: crate::private_io::Scope) -> Arc<dyn ComputeMachine> {
        let token = scope.token().to_owned();
        Arc::new(Self {
            inner: self.inner.with_private(scope.storage, token),
        })
    }

    fn with_project_scope(
        &self,
        _scope: Option<crate::project::vault::ProjectWorkerScope>,
    ) -> Arc<dyn ComputeMachine> {
        Arc::new(self.clone())
    }

    fn with_store(&self, _store: crate::hosted::Store) -> Arc<dyn ComputeMachine> {
        Arc::new(self.clone())
    }

    fn rented(&self, _rented: crate::hosted::Rented) -> Arc<dyn ComputeMachine> {
        Arc::new(self.clone())
    }

    fn probe_private(&self) -> BoxFuture<'_, Result<(), MachineError>> {
        Box::pin(async move { self.inner.probe_private().await.map_err(map_in_process_error) })
    }

    fn project_gone<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(async move { self.inner.project_gone(id).await.map_err(map_in_process_error) })
    }

    fn project_gone_at<'a>(&'a self, gone: &'a v1::ViewGone) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(async move { self.inner.project_gone_at(gone.clone()).await.map_err(map_in_process_error) })
    }

    fn close_private(&self) -> BoxFuture<'_, Result<(), MachineError>> {
        Box::pin(async move { self.inner.close_private().await.map_err(map_in_process_error) })
    }

    fn clear_private(&self, since_ms: i64, gone: Vec<String>) -> BoxFuture<'_, Result<bool, MachineError>> {
        Box::pin(async move { self.inner.clear_private(since_ms, gone).await.map_err(map_in_process_error) })
    }

    fn submit_batch<'a>(
        &'a self,
        _placed: &'a crate::placement::Placed,
        batch: &'a v1::RunBatch,
    ) -> BoxFuture<'a, Result<(Vec<Result<v1::RunState, MachineError>>, Option<MachineStream<v1::RunEvent>>), MachineError>> {
        let batch = batch.clone();
        Box::pin(async move {
            let (answers, events) = self.inner.submit_batch(batch).await.map_err(map_in_process_error)?;
            let answers = answers
                .into_iter()
                .map(|answer| answer.map_err(map_in_process_error))
                .collect();
            Ok((answers, events.map(map_in_process_stream)))
        })
    }

    fn submit_update<'a>(&'a self, run: &'a v1::RunRequest) -> BoxFuture<'a, Result<v1::RunState, MachineError>> {
        let run = run.clone();
        Box::pin(async move { self.inner.update(run).await.map_err(map_in_process_error) })
    }

    fn events<'a>(&'a self, id: &'a str, after: u64) -> BoxFuture<'a, Result<MachineStream<v1::RunEvent>, MachineError>> {
        Box::pin(async move {
            let stream = self.inner.events(id, after).await.map_err(map_in_process_error)?;
            Ok(map_in_process_stream(stream))
        })
    }

    fn hold<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<MachineStream<()>, MachineError>> {
        Box::pin(async move { Ok(map_in_process_stream(self.inner.hold(id).await.map_err(map_in_process_error)?)) })
    }

    fn upcoming<'a>(&'a self, list: &'a v1::Upcoming) -> BoxFuture<'a, Result<(), MachineError>> {
        let list = list.clone();
        Box::pin(async move { self.inner.upcoming(list).await.map_err(map_in_process_error) })
    }

    fn prepare<'a>(&'a self, list: &'a v1::Prepare) -> BoxFuture<'a, Result<(), MachineError>> {
        let list = list.clone();
        Box::pin(async move { self.inner.prepare(list).await.map_err(map_in_process_error) })
    }

    fn runs(&self, before: u64, limit: u32) -> BoxFuture<'_, Result<v1::RunList, MachineError>> {
        Box::pin(async move { self.inner.runs(before, limit).await.map_err(map_in_process_error) })
    }

    fn status(&self) -> BoxFuture<'_, Result<v1::StatusFrame, MachineError>> {
        Box::pin(async move { self.inner.status().await.map_err(map_in_process_error) })
    }

    fn watch(&self) -> BoxFuture<'_, Result<MachineStream<v1::StatusFrame>, MachineError>> {
        Box::pin(async move {
            let stream = self.inner.watch().await.map_err(map_in_process_error)?;
            Ok(map_in_process_stream(stream))
        })
    }

    fn keepalive(&self) -> BoxFuture<'_, Result<v1::StatusFrame, MachineError>> {
        Box::pin(async move { self.inner.keepalive().await.map_err(map_in_process_error) })
    }

    fn evict(&self) -> BoxFuture<'_, Result<v1::Evicted, MachineError>> {
        Box::pin(async move { self.inner.evict().await.map_err(map_in_process_error) })
    }

    fn scheduler_replay(&self, from_seq: Option<u64>) -> BoxFuture<'_, Result<v1::SchedulerReplayReport, MachineError>> {
        Box::pin(async move { self.inner.scheduler_replay(from_seq).await.map_err(map_in_process_error) })
    }

    fn remove_model<'a>(&'a self, asked: &'a v1::RemoveModel) -> BoxFuture<'a, Result<v1::RemovedModel, MachineError>> {
        let asked = asked.clone();
        Box::pin(async move { self.inner.remove_model(asked).await.map_err(map_in_process_error) })
    }

    fn read_log<'a>(&'a self, log: &'a str, lines: u64, since_ms: Option<i64>) -> BoxFuture<'a, Result<Vec<u8>, MachineError>> {
        Box::pin(async move { self.inner.read_log(log, lines, since_ms).await.map_err(map_in_process_error) })
    }

    fn follow_log<'a>(
        &'a self,
        log: &'a str,
        lines: u64,
        after: Option<&'a str>,
    ) -> BoxFuture<'a, Result<MachineStream<v1::LogLines>, MachineError>> {
        Box::pin(async move {
            let stream = self.inner.follow_log(log, lines, after).await.map_err(map_in_process_error)?;
            Ok(map_in_process_stream(stream))
        })
    }

    fn follow_gpus(&self) -> BoxFuture<'_, Result<MachineStream<v1::GpuUse>, MachineError>> {
        Box::pin(async move {
            let stream = self.inner.follow_gpus().await.map_err(map_in_process_error)?;
            Ok(map_in_process_stream(stream))
        })
    }

    fn preview<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<Option<Preview>, MachineError>> {
        Box::pin(async move {
            let preview = self.inner.preview(id).await.map_err(map_in_process_error)?;
            Ok(preview.map(|p| Preview {
                tag: p.tag,
                step: p.step,
                media_type: p.media_type,
                body: p.body,
            }))
        })
    }

    fn cancel<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<v1::RunState, MachineError>> {
        Box::pin(async move { self.inner.cancel(id).await.map_err(map_in_process_error) })
    }

    fn purge_artifacts<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(async move { self.inner.purge_artifacts(id).await.map_err(map_in_process_error) })
    }

    fn lease_artifact<'a>(
        &'a self,
        req: &'a v1::ArtifactLeaseRequest,
    ) -> BoxFuture<'a, Result<v1::ArtifactLease, MachineError>> {
        let req = req.clone();
        Box::pin(async move { self.inner.lease_artifact(req).await.map_err(map_in_process_error) })
    }

    fn release_artifact_lease<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
        Box::pin(async move {
            self.inner
                .release_artifact_lease(id)
                .await
                .map_err(map_in_process_error)
        })
    }

    fn held<'a>(&'a self, digest: &'a str) -> BoxFuture<'a, Result<v1::Ranges, MachineError>> {
        Box::pin(async move {
            let held = self
                .inner
                .held_many(&[digest.to_owned()])
                .await
                .map_err(map_in_process_error)?;
            held.into_iter()
                .next()
                .map(|object| object.ranges)
                .ok_or_else(|| MachineError::Answer("the machine answered for no object".into()))
        })
    }

    fn held_many<'a>(&'a self, digests: &'a [String]) -> BoxFuture<'a, Result<Vec<v1::HeldObject>, MachineError>> {
        Box::pin(async move { self.inner.held_many(digests).await.map_err(map_in_process_error) })
    }

    fn write_many(&self, objects: Vec<(Digest, u64, PathBuf)>, background: bool) -> BoxFuture<'_, Result<Vec<v1::Ranges>, LinkError>> {
        Box::pin(async move {
            let names: Vec<String> = objects.iter().map(|(digest, ..)| digest.to_string()).collect();
            let items: Vec<(String, u64, PathBuf)> = objects
                .into_iter()
                .map(|(digest, length, path)| (digest.to_string(), length, path))
                .collect();
            let held = self
                .inner
                .put_objects_with_background(items, background)
                .await
                .map_err(|e| LinkError::from(map_in_process_error(e)))?;
            if held.len() != names.len() || held.iter().zip(&names).any(|(h, n)| h.digest != *n) {
                return Err(LinkError::Unanswered("the machine answered for other objects than sent".into()));
            }
            Ok(held.into_iter().map(|h| h.ranges).collect())
        })
    }

    fn write_object<'a>(
        &'a self,
        digest: &'a Digest,
        length: u64,
        path: &'a Path,
        held: v1::Ranges,
        options: WriteOptions,
        progress: &'a mut (dyn FnMut(u64, Option<f64>) + Send),
    ) -> BoxFuture<'a, Result<(), LinkError>> {
        Box::pin(async move {
            if length > 0 && v1::held_bytes(&held) >= length {
                return Ok(());
            }
            let name = digest.to_string();
            self.inner
                .write_object_with_background(&name, length, path, options.background, progress)
                .await
                .map_err(|e| LinkError::from(map_in_process_error(e)))
        })
    }

    fn link_output<'a>(&'a self, target: &'a OutputAt, digest: &'a str, dest: &'a Path) -> BoxFuture<'a, Result<bool, MachineError>> {
        let target = in_process_target(target);
        Box::pin(async move { self.inner.link_output(&target, digest, dest).await.map_err(map_in_process_error) })
    }

    fn read_output<'a>(
        &'a self,
        _lane: usize,
        _fresh: bool,
        target: &'a OutputAt,
        range: (u64, u64),
        rev: u64,
    ) -> BoxFuture<'a, Result<Output, MachineError>> {
        let target = in_process_target(target);
        Box::pin(async move {
            let output = self
                .inner
                .read_output(&target, range, rev)
                .await
                .map_err(map_in_process_error)?;
            Ok(into_output(output))
        })
    }
}

fn in_process_target(target: &OutputAt) -> cozy_runtime::in_process::OutputTarget {
    cozy_runtime::in_process::OutputTarget {
        run: target.run.as_str().to_owned(),
        output: target.output.clone(),
        index: target.index,
        member: target.member.clone(),
    }
}

fn into_output(output: cozy_runtime::in_process::InProcessOutput) -> Output {
    Output {
        rev: output.rev,
        length: output.length,
        range: output.range,
        media_type: output.media_type,
        body: Box::pin(output.body.map_err(map_in_process_error)),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::link::Link;

    pub(crate) struct FakeMachine {
        id: String,
        /// Its status says it serves, with a GPU: it is quoted, so runs are placed on it.
        serves: bool,
        pub(crate) told: Arc<Told>,
    }

    /// What it heard: of views that are gone, and which runs it was sent and told to cancel. While it's `away` it answers neither the first nor
    /// what its status is.
    #[derive(Default)]
    pub(crate) struct Told {
        pub(crate) gone: std::sync::Mutex<Vec<v1::ViewGone>>,
        pub(crate) sent: std::sync::Mutex<Vec<String>>,
        pub(crate) canceled: std::sync::Mutex<Vec<String>>,
        /// The runs whose project it keeps a GPU for, by the id each was sent under, and how often it was asked to.
        pub(crate) holds: Arc<std::sync::Mutex<Vec<String>>>,
        pub(crate) held: std::sync::atomic::AtomicUsize,
        pub(crate) away: tokio::sync::watch::Sender<bool>,
        /// How often it was told that it isn't idle.
        pub(crate) kept: std::sync::atomic::AtomicUsize,
        /// The requests it was sent, each admission by itself.
        pub(crate) asked: std::sync::Mutex<Vec<Vec<v1::RunRequest>>>,
        /// How one run ended there, by the id it was sent under.
        pub(crate) ends: std::sync::Mutex<std::collections::BTreeMap<String, v1::Outcome>>,
        /// How each other run ended there. None: they go on.
        pub(crate) ended: std::sync::Mutex<Option<v1::Outcome>>,
        /// What the next reads of an output get, one each: its length, and its bytes as they are sent. One whose sender goes breaks off.
        pub(crate) sends: std::sync::Mutex<std::collections::VecDeque<(u64, tokio::sync::mpsc::UnboundedReceiver<bytes::Bytes>)>>,
        /// The bytes of what a run of it made, by the run's id here and the output's name; any other's are the same few.
        pub(crate) made: std::sync::Mutex<std::collections::BTreeMap<(String, String), bytes::Bytes>>,
        /// Those of them whose line is slow: only their first byte comes until they're taken off this.
        pub(crate) slow: tokio::sync::watch::Sender<std::collections::BTreeSet<(String, String)>>,
    }

    impl Told {
        async fn back(&self) {
            let _ = self.away.subscribe().wait_for(|away| !away).await;
        }
    }

    impl FakeMachine {
        pub(crate) fn new(id: &str) -> Self {
            Self { id: id.into(), serves: false, told: Arc::default() }
        }

        pub(crate) fn serving(id: &str) -> Self {
            Self { id: id.into(), serves: true, told: Arc::default() }
        }

        fn frame(&self) -> v1::StatusFrame {
            let node = v1::NodeStatus { worker_id: self.id.clone(), ..Default::default() };
            if !self.serves {
                return v1::StatusFrame { node, ..Default::default() };
            }
            v1::StatusFrame {
                node: v1::NodeStatus { phase: v1::NodePhase::Ready, version: api::release().into(), capabilities: vec![v1::node_cap::OBJECTS_BATCH.into()], ..node },
                gpus: vec![v1::Gpu { name: "NVIDIA H100".into(), memory_bytes: 80 << 30, ..Default::default() }],
                serving_gpus: 1,
                queue: Some(vec![]),
                files_memory_bytes: Some(1 << 30),
                swap: Some(v1::Swap::Off),
                ..Default::default()
            }
        }
    }

    /// As a machine finds it: it hashes what it's sent.
    fn damaged(digest: &Digest, path: &Path) -> bool { std::fs::read(path).is_ok_and(|bytes| Digest::of(&bytes) != *digest) }

    impl ComputeMachine for FakeMachine {
        fn with_store(&self, _store: crate::hosted::Store) -> Arc<dyn ComputeMachine> {
            Arc::new(Self { id: self.id.clone(), serves: self.serves, told: self.told.clone() })
        }

        fn rented(&self, _rented: crate::hosted::Rented) -> Arc<dyn ComputeMachine> {
            Arc::new(Self { id: self.id.clone(), serves: self.serves, told: self.told.clone() })
        }

        fn identity(&self) -> String {
            self.id.clone()
        }

        fn with_private(&self, scope: crate::private_io::Scope) -> Arc<dyn ComputeMachine> {
            Arc::new(Self {
                id: format!("{}?project={}", self.id, scope.storage.project_id),
                serves: self.serves,
                told: self.told.clone(),
            })
        }

        fn with_project_scope(
            &self,
            scope: Option<crate::project::vault::ProjectWorkerScope>,
        ) -> Arc<dyn ComputeMachine> {
            use sha2::Digest as _;
            match scope {
                Some(scope) => {
                    let fake_spki: [u8; 32] = sha2::Sha256::digest(self.id.as_bytes()).into();
                    let scope_id = scope.scope_id_for_worker(&fake_spki).unwrap_or_default();
                    Arc::new(Self {
                        id: format!("{}?scope={scope_id}", self.id),
                        serves: self.serves,
                        told: self.told.clone(),
                    })
                }
                None => Arc::new(Self { id: self.id.clone(), serves: self.serves, told: self.told.clone() }),
            }
        }

        fn probe_private(&self) -> BoxFuture<'_, Result<(), MachineError>> {
            Box::pin(async { Ok(()) })
        }

        fn project_gone<'a>(&'a self, _id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
            Box::pin(async { Ok(()) })
        }

        fn project_gone_at<'a>(&'a self, gone: &'a v1::ViewGone) -> BoxFuture<'a, Result<(), MachineError>> {
            Box::pin(async {
                self.told.back().await;
                self.told.gone.lock().unwrap().push(gone.clone());
                Ok(())
            })
        }

        fn close_private(&self) -> BoxFuture<'_, Result<(), MachineError>> {
            Box::pin(async { Ok(()) })
        }

        fn submit_batch<'a>(
            &'a self,
            _placed: &'a crate::placement::Placed,
            batch: &'a v1::RunBatch,
        ) -> BoxFuture<'a, Result<(Vec<Result<v1::RunState, MachineError>>, Option<MachineStream<v1::RunEvent>>), MachineError>> {
            self.told.sent.lock().unwrap().extend(batch.runs.iter().map(|run| run.id.clone()));
            self.told.asked.lock().unwrap().push(batch.runs.clone());
            let states = batch
                .runs
                .iter()
                .map(|r| {
                    Ok(v1::RunState {
                        id: r.id.clone(),
                        state: "queued".into(),
                        ..Default::default()
                    })
                })
                .collect();
            Box::pin(async move { Ok((states, None)) })
        }

        fn submit_update<'a>(&'a self, run: &'a v1::RunRequest) -> BoxFuture<'a, Result<v1::RunState, MachineError>> {
            let id = run.id.clone();
            Box::pin(async move {
                Ok(v1::RunState {
                    id,
                    state: "queued".into(),
                    ..Default::default()
                })
            })
        }

        fn events<'a>(&'a self, id: &'a str, _after: u64) -> BoxFuture<'a, Result<MachineStream<v1::RunEvent>, MachineError>> {
            let id = id.to_owned();
            Box::pin(async move {
                let own = self.told.ends.lock().unwrap().get(&id).cloned();
                let first = v1::RunEvent {
                    sequence: 0,
                    at_ms: 0,
                    event: v1::Event::State(v1::RunState {
                        id,
                        state: "running".into(),
                        ..Default::default()
                    }),
                };
                let end = own.or_else(|| self.told.ended.lock().unwrap().clone()).map(|outcome| v1::RunEvent { sequence: 1, at_ms: 0, event: v1::Event::Outcome(outcome) });
                Ok(Box::pin(futures_util::stream::iter(std::iter::once(first).chain(end).map(Ok))) as MachineStream<v1::RunEvent>)
            })
        }

        fn hold<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<MachineStream<()>, MachineError>> {
            struct Kept(Arc<std::sync::Mutex<Vec<String>>>, String);
            impl Drop for Kept {
                fn drop(&mut self) { self.0.lock().unwrap().retain(|id| *id != self.1) }
            }
            self.told.held.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.told.holds.lock().unwrap().push(id.to_owned());
            let kept = Kept(self.told.holds.clone(), id.to_owned());
            Box::pin(async move {
                Ok(Box::pin(futures_util::stream::poll_fn(move |_| {
                    let _kept = &kept;
                    std::task::Poll::Pending
                })) as MachineStream<()>)
            })
        }

        fn upcoming<'a>(&'a self, _list: &'a v1::Upcoming) -> BoxFuture<'a, Result<(), MachineError>> {
            Box::pin(async { Ok(()) })
        }

        fn prepare<'a>(&'a self, _list: &'a v1::Prepare) -> BoxFuture<'a, Result<(), MachineError>> {
            Box::pin(async { Ok(()) })
        }

        fn runs(&self, _before: u64, _limit: u32) -> BoxFuture<'_, Result<v1::RunList, MachineError>> {
            Box::pin(async { Ok(v1::RunList::default()) })
        }

        fn status(&self) -> BoxFuture<'_, Result<v1::StatusFrame, MachineError>> {
            let frame = self.frame();
            Box::pin(async move {
                self.told.back().await;
                Ok(frame)
            })
        }

        fn watch(&self) -> BoxFuture<'_, Result<MachineStream<v1::StatusFrame>, MachineError>> {
            let frame = self.frame();
            Box::pin(async move {
                Ok(Box::pin(futures_util::stream::iter(vec![Ok(frame)])) as MachineStream<v1::StatusFrame>)
            })
        }

        fn keepalive(&self) -> BoxFuture<'_, Result<v1::StatusFrame, MachineError>> {
            self.told.kept.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.status()
        }

        fn evict(&self) -> BoxFuture<'_, Result<v1::Evicted, MachineError>> {
            Box::pin(async { Ok(v1::Evicted::default()) })
        }

        fn scheduler_replay(&self, _from_seq: Option<u64>) -> BoxFuture<'_, Result<v1::SchedulerReplayReport, MachineError>> {
            Box::pin(async { Ok(v1::SchedulerReplayReport { hash_matches: true, ..Default::default() }) })
        }

        fn remove_model<'a>(&'a self, asked: &'a v1::RemoveModel) -> BoxFuture<'a, Result<v1::RemovedModel, MachineError>> {
            let model = asked.model.clone();
            Box::pin(async move {
                Ok(v1::RemovedModel {
                    model,
                    removed: true,
                    cache_bytes_removed: 0,
                    retained_bytes: 0,
                })
            })
        }

        fn read_log<'a>(&'a self, _log: &'a str, _lines: u64, _since_ms: Option<i64>) -> BoxFuture<'a, Result<Vec<u8>, MachineError>> {
            Box::pin(async { Ok(b"line1\n".to_vec()) })
        }

        fn follow_log<'a>(
            &'a self,
            _log: &'a str,
            _lines: u64,
            _after: Option<&'a str>,
        ) -> BoxFuture<'a, Result<MachineStream<v1::LogLines>, MachineError>> {
            Box::pin(async { Ok(Box::pin(futures_util::stream::empty()) as MachineStream<v1::LogLines>) })
        }

        fn follow_gpus(&self) -> BoxFuture<'_, Result<MachineStream<v1::GpuUse>, MachineError>> {
            Box::pin(async { Ok(Box::pin(futures_util::stream::empty()) as MachineStream<v1::GpuUse>) })
        }

        fn preview<'a>(&'a self, _id: &'a str) -> BoxFuture<'a, Result<Option<Preview>, MachineError>> {
            Box::pin(async { Ok(None) })
        }

        fn cancel<'a>(&'a self, id: &'a str) -> BoxFuture<'a, Result<v1::RunState, MachineError>> {
            self.told.canceled.lock().unwrap().push(id.to_owned());
            let id = id.to_owned();
            Box::pin(async move {
                Ok(v1::RunState {
                    id,
                    state: "canceled".into(),
                    ..Default::default()
                })
            })
        }

        fn lease_artifact<'a>(
            &'a self,
            req: &'a v1::ArtifactLeaseRequest,
        ) -> BoxFuture<'a, Result<v1::ArtifactLease, MachineError>> {
            let id = req.lease_id.clone().unwrap_or_else(|| "lease-fake".into());
            let artifact = req
                .artifact
                .clone()
                .unwrap_or_else(|| format!("artifact:sha256:{}", "0".repeat(64)));
            let digest = artifact.strip_prefix("artifact:").unwrap_or(&artifact).to_owned();
            Box::pin(async move {
                Ok(v1::ArtifactLease {
                    id,
                    artifact,
                    digest,
                    length: 0,
                    expires_at_ms: store::now_ms() + 900_000,
                })
            })
        }

        fn release_artifact_lease<'a>(&'a self, _id: &'a str) -> BoxFuture<'a, Result<(), MachineError>> {
            Box::pin(async { Ok(()) })
        }

        fn held<'a>(&'a self, _digest: &'a str) -> BoxFuture<'a, Result<v1::Ranges, MachineError>> {
            Box::pin(async { Ok(vec![(0, 128)]) })
        }

        fn held_many<'a>(&'a self, digests: &'a [String]) -> BoxFuture<'a, Result<Vec<v1::HeldObject>, MachineError>> {
            let held = digests
                .iter()
                .map(|digest| v1::HeldObject {
                    digest: digest.clone(),
                    ranges: vec![(0, 64)],
                })
                .collect();
            Box::pin(async move { Ok(held) })
        }

        fn write_many(&self, objects: Vec<(Digest, u64, PathBuf)>, _background: bool) -> BoxFuture<'_, Result<Vec<v1::Ranges>, LinkError>> {
            // One that went since is no answer, as reading it fails (`RemoteMachine`).
            if objects.iter().any(|(.., path)| !path.exists()) {
                return Box::pin(async { Err(LinkError::Unanswered("a file to send is gone".into())) });
            }
            let ranges = objects.into_iter().map(|(digest, length, path)| if damaged(&digest, &path) { vec![] } else { vec![(0, length)] }).collect();
            Box::pin(async move { Ok(ranges) })
        }

        fn write_object<'a>(
            &'a self,
            digest: &'a Digest,
            length: u64,
            path: &'a Path,
            _held: v1::Ranges,
            _options: WriteOptions,
            progress: &'a mut (dyn FnMut(u64, Option<f64>) + Send),
        ) -> BoxFuture<'a, Result<(), LinkError>> {
            if damaged(digest, path) {
                let refused = LinkError::Refused { code: "object_digest_mismatch".into(), message: "not that object".into(), remedy: None, next: vec![] };
                return Box::pin(async { Err(refused) });
            }
            progress(length, None);
            Box::pin(async { Ok(()) })
        }

        fn read_output<'a>(
            &'a self,
            _lane: usize,
            _fresh: bool,
            target: &'a OutputAt,
            range: (u64, u64),
            rev: u64,
        ) -> BoxFuture<'a, Result<Output, MachineError>> {
            if let Some((length, sent)) = self.told.sends.lock().unwrap().pop_front() {
                let body = futures_util::stream::unfold(sent, |mut sent| async move { sent.recv().await.map(|bytes| (Ok(bytes), sent)) });
                let sent = Output { rev: rev.max(1), length, range: (0, length), media_type: "application/octet-stream".into(), body: Box::pin(body) };
                return Box::pin(async move { Ok(sent) });
            }
            let asked = (target.run.as_str().to_owned(), target.output.clone());
            let made = self.told.made.lock().unwrap().get(&asked).cloned();
            let slow = self.told.slow.subscribe();
            let slowly = slow.borrow().contains(&asked);
            assert!(made.is_none() || rev == 1, "a run's first revision here is asked for as {rev}");
            let payload = made.unwrap_or_else(|| bytes::Bytes::from_static(b"output-bytes"));
            let length = payload.len() as u64;
            let end = if range.1 > range.0 { range.1.min(length) } else { length };
            let start = range.0.min(end);
            let slice = payload.slice(start as usize..end as usize);
            let first = if slowly { slice.slice(..slice.len().min(1)) } else { slice.clone() };
            let rest = slice.slice(first.len()..);
            let later = futures_util::stream::iter(slowly.then_some(rest)).then(move |rest| {
                let (mut slow, asked) = (slow.clone(), asked.clone());
                async move {
                    let _ = slow.wait_for(|slow| !slow.contains(&asked)).await;
                    rest
                }
            });
            Box::pin(async move {
                Ok(Output {
                    rev: rev.max(1),
                    length,
                    range: (start, end),
                    media_type: "application/octet-stream".into(),
                    body: Box::pin(futures_util::stream::iter([first]).chain(later).map(Ok)),
                })
            })
        }
    }

    #[tokio::test]
    async fn link_dispatches_through_compute_machine_trait() {
        let link = Link::from_machine(Arc::new(FakeMachine::new("in-process://fake")));
        assert_eq!(link.worker(), "in-process://fake");
        assert_eq!(link.status().await.unwrap().node.worker_id, "in-process://fake");

        let sent = store::Sent::for_test("run-1");
        let (state, _events) = link.attach(&sent, 0).await.unwrap();
        assert_eq!(state.id, "run-1");
        assert_eq!(state.state, "running");

        let canceled = link.cancel(&sent).await.unwrap();
        assert_eq!(canceled.state, "canceled");

        let target = OutputAt {
            run: sent,
            output: "image".into(),
            index: 0,
            member: String::new(),
        };
        let mut output = link.read_output(0, false, &target, (0, 6), 1).await.unwrap();
        assert_eq!(output.range, (0, 6));
        let chunk = output.body.next().await.unwrap().unwrap();
        assert_eq!(&chunk[..], b"output");
    }

    #[test]
    fn in_process_error_maps_to_machine_and_link_errors() {
        let no_run = cozy_runtime::in_process::InProcessError::new(
            api::error::Error::not_found("run_not_found", "missing"),
        );
        assert!(matches!(LinkError::from(map_in_process_error(no_run)), LinkError::NoRun));

        let moved = cozy_runtime::in_process::InProcessError::with_status(
            412,
            api::error::Error::conflict("output_revision_moved", "moved"),
        );
        assert!(matches!(
            map_in_process_error(moved),
            MachineError::Refused { status: 412, .. }
        ));

        let internal = cozy_runtime::in_process::InProcessError::new(
            api::error::Error::internal("boom", "broken"),
        );
        assert!(matches!(
            LinkError::from(map_in_process_error(internal)),
            LinkError::Broken { ref code, .. } if code == "boom"
        ));
    }
}
