//! One machine's handle behind [`crate::compute_machine::ComputeMachine`]:
//! - Remote machines use [`crate::compute_machine::RemoteMachine`] (pinned-TLS HTTP/2 control +
//!   HTTP/1.1 bulk lanes via `machine_client`).
//! - In-process local machines use [`crate::compute_machine::InProcessMachine`] directly against
//!   `cozy_runtime::in_process::InProcessMachine`.
use std::{
    path::Path,
    pin::Pin,
    sync::Arc,
};

use api::{ids::Digest, machine as v1};
use api::machine::capability::MlDsa65Keypair;
use futures_util::{Stream, StreamExt as _, TryStreamExt as _};

use crate::{
    compute_machine::{ComputeMachine, InProcessMachine, RemoteMachine},
    machine_client::{Auth, Error, Machine, Output, OutputAt, Preview},
    store,
};

/// A remote machine's bulk lanes, each its own HTTP/1.1 connections: output reads use them all, an
/// upload `UPLOAD_LANES` of them.
pub(crate) const LANES: usize = 8;
/// Parts of a run's upload in flight side by side, each on its own connection.
pub(crate) const UPLOAD_LANES: usize = 4;
/// The most one part of a run's upload carries.
pub(crate) const PART: u64 = 64 << 20;

#[derive(Clone, Debug, thiserror::Error)]
pub(crate) enum LinkError {
    /// The machine answered that it has no record of the run (`run_not_found`).
    #[error("the machine has no record of the run")]
    NoRun,
    #[error("the machine has no such run")]
    NotFound,
    /// A refusal the same request cannot change: the machine will not take it.
    #[error("the machine refused it ({code}): {message}")]
    Refused { code: String, message: String, remedy: Option<String>, next: Vec<String> },
    /// The machine released itself (a rental's idle end): it is gone.
    #[error("the machine released itself: {0}")]
    Released(String),
    /// The machine does not admit the key (yet).
    #[error("the machine does not admit this key: {0}")]
    Unauthorized(String),
    /// No connection to it could be made: refused, reset or timed out while connecting, or TLS
    /// that failed. Try again.
    #[error("{0}")]
    Unreachable(String),
    /// Connected, but its answer broke off or was not one (a stream that ended, a 5xx): a busy
    /// machine, not an unreachable one. Ask again.
    #[error("{0}")]
    Unanswered(String),
    /// Another program has a file open that the machine needs, said in the machine's words. Ask again.
    #[error("{0}")]
    Held(String),
    /// Its disk, or that of the run's project, has no room for what it was sent, said in its words. Ask again: there may be soon.
    #[error("{0}")]
    Full(String),
    /// It answered with an internal failure of its own: its bug, not its being busy.
    #[error("{code}: {message}")]
    Broken { code: String, message: String },
}

impl From<Error> for LinkError {
    fn from(e: Error) -> Self {
        match e {
            Error::Refused { status: 404, error } if error.code == "run_not_found" => LinkError::NoRun,
            Error::Refused { status: 404, .. } => LinkError::NotFound,
            Error::Refused { error, .. } if error.code == "machine_released" => {
                LinkError::Released(error.into_message())
            }
            Error::Refused { status: 401, error } => LinkError::Unauthorized(error.into_message()),
            Error::Refused { status, error } if status < 500 => {
                let error = error.into_inner();
                LinkError::Refused {
                    code: error.code,
                    message: error.message,
                    remedy: error.remedy,
                    next: error.next,
                }
            }
            Error::Refused { error, .. } if error.kind == api::error::Kind::Internal => {
                let error = error.into_inner();
                LinkError::Broken { code: error.code, message: error.message }
            }
            Error::Refused { error, .. } if error.code == "file_held" => LinkError::Held(error.into_message()),
            Error::Refused { error, .. } if error.code == "machine_disk_full" => LinkError::Full(error.into_message()),
            Error::Refused { error, .. } => {
                LinkError::Unanswered(format!("{}: {}", error.code, error.message))
            }
            Error::Unreachable(message) => LinkError::Unreachable(message),
            Error::Transport(message) | Error::Opened(message) | Error::Answer(message) => LinkError::Unanswered(message),
        }
    }
}

/// What a machine streams: a run's events after its cursor, or its Status frames.
pub(crate) type Live<T> = Pin<Box<dyn Stream<Item = Result<T, LinkError>> + Send>>;

#[derive(Clone)]
pub(crate) struct Link {
    machine: Arc<dyn ComputeMachine>,
}

impl Link {
    /// The remote machine at `endpoint`, connected on first use and again whenever it breaks.
    /// `is_rental` is true ONLY for Hub rentals (allowing legacy `worker_id` caps when a v0.29.0
    /// rental lacks `FINGERPRINT_AUTH_V1`); peers and home machines always use `sha256:<pin>`.
    pub(crate) fn new(
        endpoint: &store::Endpoint,
        key: MlDsa65Keypair,
        is_rental: bool,
        scratch_secret: Option<Arc<project_vault::wrap::ScratchVaultSecret>>,
    ) -> Result<Self, LinkError> {
        Ok(Self::from_machine(Arc::new(RemoteMachine::new(
            endpoint,
            key,
            is_rental,
            scratch_secret,
        )?)))
    }

    /// A `Link` backed by any [`ComputeMachine`] implementation.
    pub(crate) fn from_machine(machine: Arc<dyn ComputeMachine>) -> Self {
        Self { machine }
    }

    /// An in-process `Link` backed directly by a local engine instance.
    pub(crate) fn in_process(machine: cozy_runtime::in_process::InProcessMachine) -> Self {
        Self::from_machine(Arc::new(InProcessMachine::new(machine)))
    }

    pub(crate) fn with_private(&self, scope: crate::private_io::Scope) -> Self {
        Self { machine: self.machine.with_private(scope) }
    }

    pub(crate) fn with_project_scope(
        &self,
        scope: Option<crate::project::vault::ProjectWorkerScope>,
    ) -> Self {
        Self { machine: self.machine.with_project_scope(scope) }
    }

    /// The link for work of a project, with what it opens its files with on a machine that keeps them.
    pub(crate) fn with_store(&self, store: crate::hosted::Store) -> Self {
        Self { machine: self.machine.with_store(store) }
    }

    /// This link to a rental, which has to stay the same machine if it's one that does.
    pub(crate) fn rented(&self, rented: crate::hosted::Rented) -> Self {
        Self { machine: self.machine.rented(rented) }
    }

    /// Ends this connection and every copy of it: no call goes out, and its streams end. Answers a last one, signed with the same key.
    pub(crate) fn cut(&self) -> Option<Self> {
        Some(Self { machine: self.machine.cut()? })
    }

    pub(crate) fn worker(&self) -> String {
        self.machine.identity()
    }

    pub(crate) async fn probe_private(&self) -> Result<(), LinkError> {
        self.machine.probe_private().await.map_err(LinkError::from)
    }

    pub(crate) async fn project_gone(&self, id: &str) -> Result<(), LinkError> {
        self.machine.project_gone(id).await.map_err(LinkError::from)
    }

    pub(crate) async fn project_gone_at(&self, gone: &v1::ViewGone) -> Result<(), LinkError> {
        self.machine.project_gone_at(gone).await.map_err(LinkError::from)
    }

    pub(crate) async fn close_private(&self) -> Result<(), LinkError> {
        self.machine.close_private().await.map_err(LinkError::from)
    }

    pub(crate) async fn clear_private(&self, since_ms: i64, gone: Vec<String>) -> Result<bool, LinkError> {
        self.machine.clear_private(since_ms, gone).await.map_err(LinkError::from)
    }

    /// Gives the output `digest` a second name, `dest`, where its machine can (`ComputeMachine::link_output`).
    pub(crate) async fn link_output(&self, target: &OutputAt, digest: &str, dest: &std::path::Path) -> bool {
        self.machine.link_output(target, digest, dest).await.unwrap_or(false)
    }

    /// Reads `[range.0, range.1)` (or all when `range.1 <= range.0`) of an output at revision `rev`
    /// (0: its newest). `lane` and `fresh` are connection-pool hints for remote bulk lanes.
    pub(crate) async fn read_output(
        &self,
        lane: usize,
        fresh: bool,
        target: &OutputAt,
        range: (u64, u64),
        rev: u64,
    ) -> Result<Output, Error> {
        self.machine.read_output(lane, fresh, target, range, rev % ::api::calcifer::goes::REVISIONS).await
    }

    /// Sends `runs` as one admission (`POST /v1/runs/batch`; one run is a batch of one), with `objects` they read: each one's
    /// state, the machine's acceptance, in their order. The same id and spec again answer the run as it is; another spec is
    /// `run_id_conflict`. The answer goes on with the events of run `follow` from its start, as `events(follow, 0)` reads them
    /// (cl-1172): one round trip admits and follows it. None for the events from a machine that answers the batch alone.
    pub(crate) async fn admit(
        &self,
        placed: &crate::placement::Placed,
        runs: Vec<(store::Sent, v1::RunSpec)>,
        follow: &store::Sent,
        objects: Vec<v1::CarriedObject>,
    ) -> Result<(Vec<Result<v1::RunState, LinkError>>, Option<Live<v1::RunEvent>>), LinkError> {
        let runs = runs.into_iter().map(|(id, spec)| v1::RunRequest { id: id.as_str().to_owned(), spec }).collect();
        let batch = v1::RunBatch { runs, follow: follow.as_str().to_owned(), objects };
        let (answers, events) = self.machine.submit_batch(placed, &batch).await?;
        let events: Option<Live<v1::RunEvent>> = events.map(|events| Box::pin(events.map_err(LinkError::from)) as Live<v1::RunEvent>);
        Ok((answers.into_iter().map(|answer| answer.map_err(LinkError::from)).collect(), events))
    }

    /// Sends an update (`POST /v1/runs`): what every Engine takes, as it reaches a machine on another minor (`Machines::current`).
    pub(crate) async fn update(&self, id: store::Sent, spec: v1::RunSpec) -> Result<v1::RunState, LinkError> {
        Ok(self.machine.submit_update(&v1::RunRequest { id: id.as_str().to_owned(), spec }).await?)
    }

    /// The run's log after `after`: its state first, then its events until its outcome. Closing
    /// it never cancels.
    pub(crate) async fn events(&self, id: &store::Sent, after: u64) -> Result<Live<v1::RunEvent>, LinkError> {
        Ok(Box::pin(self.machine.events(id.as_str(), after).await?.map_err(LinkError::from)))
    }

    /// Keeps the GPU of run `id`'s project free for its next ask, until it's dropped (`path::HOLD`).
    pub(crate) async fn hold(&self, id: &store::Sent) -> Result<Live<()>, LinkError> {
        Ok(Box::pin(self.machine.hold(id.as_str()).await?.map_err(LinkError::from)))
    }

    /// This key's upcoming jobs there, nearest first (cl-967).
    pub(crate) async fn upcoming(&self, list: &v1::Upcoming) -> Result<(), LinkError> {
        Ok(self.machine.upcoming(list).await?)
    }

    /// What this key expects demand for there with no job yet (cl-967).
    pub(crate) async fn prepare(&self, list: &v1::Prepare) -> Result<(), LinkError> {
        Ok(self.machine.prepare(list).await?)
    }

    /// The runs this key reads, newest first, before the run numbered `before` (0: the newest).
    pub(crate) async fn runs(&self, before: u64, limit: u32) -> Result<v1::RunList, LinkError> {
        Ok(self.machine.runs(before, limit).await?)
    }

    /// Attaches to the run: its state, and its events after `after`. `NoRun` when the machine
    /// never received it.
    pub(crate) async fn attach(
        &self,
        id: &store::Sent,
        after: u64,
    ) -> Result<(v1::RunState, Live<v1::RunEvent>), LinkError> {
        let mut events = self.events(id, after).await?;
        match events.next().await {
            Some(Ok(v1::RunEvent {
                event: v1::Event::State(state),
                ..
            })) => Ok((state, events)),
            Some(Err(e)) => Err(e),
            _ => Err(LinkError::Unanswered(
                "the machine's stream did not open with the run's state".into(),
            )),
        }
    }

    /// The machine's whole picture now.
    pub(crate) async fn status(&self) -> Result<v1::StatusFrame, LinkError> {
        Ok(self.machine.status().await?)
    }

    /// The machine's picture, then again whenever it changes.
    pub(crate) async fn watch(&self) -> Result<Live<v1::StatusFrame>, LinkError> {
        Ok(Box::pin(self.machine.watch().await?.map_err(LinkError::from)))
    }

    /// Starts a rental's idle clock over; answers the picture with its new deadline.
    pub(crate) async fn keepalive(&self) -> Result<v1::StatusFrame, LinkError> {
        Ok(self.machine.keepalive().await?)
    }

    /// Halts speculative load-ahead and terminates idle GPU executors/daemons (`POST /v1/evict`).
    pub(crate) async fn evict(&self) -> Result<v1::Evicted, LinkError> {
        Ok(self.machine.evict().await?)
    }

    /// Deterministically replays the active boot of `Engine::NodeScheduler`'s WAL (`GET /v1/scheduler/replay`).
    pub(crate) async fn scheduler_replay(&self, from_seq: Option<u64>) -> Result<v1::SchedulerReplayReport, LinkError> {
        Ok(self.machine.scheduler_replay(from_seq).await?)
    }

    pub(crate) async fn remove_model(&self, asked: &v1::RemoveModel) -> Result<v1::RemovedModel, LinkError> {
        Ok(self.machine.remove_model(asked).await?)
    }

    /// The identity frame the machine at `address` gives anyone who reaches it: its worker id,
    /// boot and version.
    pub(crate) async fn identity(address: &str, pin: [u8; 32]) -> Result<v1::StatusFrame, LinkError> {
        Ok(Machine::new(address, pin, Auth::None)?.status().await?)
    }

    /// The newest `lines` whole lines (0: all) of a log the machine keeps.
    pub(crate) async fn read_log(&self, log: &str, lines: u64, since_ms: Option<i64>) -> Result<Vec<u8>, LinkError> {
        Ok(self.machine.read_log(log, lines, since_ms).await?)
    }

    /// A log's lines as `read_log` reads them, or those after `after` (a batch's place), then
    /// each batch as the machine appends it.
    pub(crate) async fn follow_log(
        &self,
        log: &str,
        lines: u64,
        after: Option<&str>,
    ) -> Result<Live<v1::LogLines>, LinkError> {
        let lines = self.machine.follow_log(log, lines, after).await?;
        Ok(Box::pin(lines.map_err(LinkError::from)))
    }

    /// Its GPUs' readings, once a second while followed (cl-1100).
    pub(crate) async fn follow_gpus(&self) -> Result<Live<v1::GpuUse>, LinkError> {
        let readings = self.machine.follow_gpus().await?;
        Ok(Box::pin(readings.map_err(LinkError::from)))
    }

    /// The run's newest preview; none while it has none. Asking keeps the machine making them.
    pub(crate) async fn preview(&self, id: &store::Sent) -> Result<Option<Preview>, LinkError> {
        Ok(self.machine.preview(id.as_str()).await?)
    }

    /// Asks the machine to cancel the run. A machine that never received it records it canceled,
    /// so a late send of it is answered with that.
    pub(crate) async fn cancel(&self, id: &store::Sent) -> Result<v1::RunState, LinkError> {
        Ok(self.machine.cancel(id.as_str()).await?)
    }

    /// Asks a remote machine to immediately purge a terminal run's artifacts, blobs,
    /// staging/scratch, and journal rows once all outputs have landed locally.
    pub(crate) async fn purge_artifacts(&self, id: &store::Sent) -> Result<(), LinkError> {
        Ok(self.machine.purge_artifacts(id.as_str()).await?)
    }

    /// Marks exported outputs as durably saved on the client (`POST /v1/outputs/saved`) so
    /// disk-pressure reclaim may evict saved outputs while never evicting unsaved ones.
    pub(crate) async fn mark_outputs_saved(
        &self,
        req: &v1::SavedOutputsRequest,
    ) -> Result<v1::SavedOutputsResponse, LinkError> {
        Ok(self.machine.mark_outputs_saved(req).await?)
    }

    /// Locks a remote worker vault scope (`POST /v1/vault-scopes/{scope}/lock`), and ends this computer's runs `cancel` there.
    pub(crate) async fn lock_vault_scope(&self, scope: &str, cancel: &[String]) -> Result<(), LinkError> {
        Ok(self.machine.lock_vault_scope(scope, cancel).await?)
    }

    /// Creates or extends a remote artifact lease (`POST /v1/artifacts/lease`).
    pub(crate) async fn lease_artifact(
        &self,
        req: &v1::ArtifactLeaseRequest,
    ) -> Result<v1::ArtifactLease, LinkError> {
        Ok(self.machine.lease_artifact(req).await?)
    }

    /// Explicitly releases a remote artifact lease early (`DELETE /v1/artifacts/lease/{id}`).
    pub(crate) async fn release_artifact_lease(&self, id: &str) -> Result<(), LinkError> {
        Ok(self.machine.release_artifact_lease(id).await?)
    }

    /// How many bytes of the object the machine holds for this signer.
    pub(crate) async fn held(&self, digest: &Digest, length: u64) -> Result<u64, LinkError> {
        let held = self.machine.held(&digest.to_string()).await?;
        Ok(v1::held_bytes(&held).min(length))
    }

    /// What the machine holds of each of `digests`, asked in one round trip.
    pub(crate) async fn held_many(&self, digests: &[Digest]) -> Result<Vec<v1::Ranges>, LinkError> {
        let names: Vec<String> = digests.iter().map(Digest::to_string).collect();
        let held = self.machine.held_many(&names).await?;
        if held.len() != names.len() || held.iter().zip(&names).any(|(h, n)| h.digest != *n) {
            let other = "the machine answered for other objects than asked";
            return Err(LinkError::Unanswered(other.into()));
        }
        Ok(held.into_iter().map(|h| h.ranges).collect())
    }

    /// Lands `objects` (each its digest, length and the file it is), whole, in one call: what the
    /// machine holds of each after, in their order.
    pub(crate) async fn write_many(
        &self,
        objects: Vec<(Digest, u64, std::path::PathBuf)>,
        background: bool,
    ) -> Result<Vec<v1::Ranges>, LinkError> {
        self.machine.write_many(objects, background).await
    }

    /// Uploads the object at `path`, reporting landed bytes and optional rate to `progress`.
    pub(crate) async fn write(
        &self,
        digest: &Digest,
        length: u64,
        path: &Path,
        held: v1::Ranges,
        options: crate::compute_machine::WriteOptions,
        mut progress: impl FnMut(u64, Option<f64>) + Send,
    ) -> Result<(), LinkError> {
        self.machine
            .write_object(digest, length, path, held, options, &mut progress)
            .await
    }
}
