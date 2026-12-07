//! Direct in-process handle to a running TensorD instance (no TLS, HTTP, or Cozy-Cap framing).
//!
//! Calcifer's `InProcessMachine` adapter wraps [`InProcessMachine`] behind `trait ComputeMachine`
//! so local work executes in the same persistent Rust process as Calcifer while remote/rental
//! machines continue speaking pinned-TLS HTTP/2.
use std::{
    io::Read as _,
    path::{Path, PathBuf},
    pin::Pin,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ::api::{error::Error, machine as v1};
use bytes::Bytes;
use futures_util::{Stream, StreamExt as _};
use platform::tail as logs;
use tokio::io::AsyncReadExt as _;

use crate::{
    api::{
        auth::VerifiedActor,
        http::{blocking, followed, from_offset, open_gauges, received, run_id},
        machine_runs, machine_status, machine_update, MachineIdentity,
    },
    runs::{actor_id, OutputSnapshot, Runs},
};

/// A typed refusal returned by an in-process machine call, preserving HTTP status equivalents
/// (such as 412 for a moved output revision or 416 for an unsatisfiable byte range) alongside the
/// canonical [`api::error::Error`] envelope.
#[derive(Clone, Debug)]
pub struct InProcessError {
    pub status: u16,
    pub error: Error,
}

impl InProcessError {
    pub fn new(error: Error) -> Self {
        let status = error.kind.http_status();
        Self { status, error }
    }

    pub fn with_status(status: u16, error: Error) -> Self {
        Self { status, error }
    }
}

impl From<Error> for InProcessError {
    fn from(error: Error) -> Self {
        Self::new(error)
    }
}

impl std::fmt::Display for InProcessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.error.code, self.status, self.error.message)
    }
}

impl std::error::Error for InProcessError {}

/// A run's newest preview returned directly from memory.
pub struct InProcessPreview {
    pub tag: String,
    pub step: String,
    pub media_type: String,
    pub body: Bytes,
}

/// One output of a run to read in-process.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OutputTarget {
    pub run: String,
    pub output: String,
    /// A list item's 1-based index; 0 for a single output.
    pub index: u32,
    /// One file of a tree output, by its manifest path; empty for the manifest or single file.
    pub member: String,
}

/// A streamed byte range of an output at a pinned revision.
pub struct InProcessOutput {
    pub rev: u64,
    pub length: u64,
    pub range: (u64, u64),
    pub media_type: String,
    pub body: Pin<Box<dyn Stream<Item = Result<Bytes, InProcessError>> + Send>>,
}

/// A stream of typed items produced by an in-process TensorD instance.
pub type InProcessStream<T> = Pin<Box<dyn Stream<Item = Result<T, InProcessError>> + Send>>;

/// Direct in-process handle to a local TensorD's [`MachineIdentity`] and [`Runs`].
#[derive(Clone)]
pub struct InProcessMachine {
    identity: Arc<MachineIdentity>,
    runs: Arc<Runs>,
    actor: VerifiedActor,
    private: Option<(v1::LocalPrivateStorage, String)>,
}

const READ_CHUNK: usize = 64 << 10;
/// Largest per-object size accepted by `put_objects` (matches `api::http::BATCHED_EACH`).
const BATCHED_EACH: u64 = 64 << 20;

impl InProcessMachine {
    /// Wraps a running TensorD's identity and runs table for the local owner controller whose
    /// Ed25519 verifying key bytes are `actor_public_key`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(
        identity: Arc<MachineIdentity>,
        runs: Arc<Runs>,
        actor_public_key: [u8; 32],
    ) -> Self {
        Self {
            identity,
            runs,
            actor: VerifiedActor { public_key: actor_public_key, owner: true },
            private: None,
        }
    }

    /// Stable identifier for this in-process machine instance.
    pub fn identity(&self) -> String {
        format!("in-process://{}", self.identity.authority.worker_id)
    }

    /// Returns a handle scoped to a local private project workspace.
    pub fn with_private(&self, storage: v1::LocalPrivateStorage, token: String) -> Self {
        Self {
            private: Some((storage, token)),
            ..self.clone()
        }
    }

    async fn ensure_private(&self) -> Result<Option<v1::LocalPrivateStorage>, InProcessError> {
        let Some((descriptor, token)) = &self.private else {
            return Ok(None);
        };
        if !self.identity.lifecycle.is_local() {
            return Err(Error::forbidden(
                "local_private_only",
                "private filesystem execution is supported only by this computer's local machine",
            )
            .into());
        }
        let checked = descriptor.clone();
        let token = token.clone();
        let actor = actor_id(self.actor);
        let fresh = tokio::task::spawn_blocking(move || {
            crate::private_io::register(&checked, &token, &actor)
        })
        .await
        .map_err(|_| Error::internal("private_storage_stopped", "private workspace verification stopped"))?
        .map_err(|_| Error::forbidden("private_storage_proof", "the private workspace is locked or its proof is invalid"))?;
        if fresh {
            let runs = self.runs.clone();
            let scope = descriptor.clone();
            tokio::task::spawn_blocking(move || {
                crate::private_io::within(Some(scope.clone()), || {
                    runs.service.engine.reconcile()?;
                    crate::runs::resume_private(&runs, &scope.project_id)
                })
            })
            .await
            .map_err(|_| Error::internal("private_storage_stopped", "private workspace recovery stopped"))?
            .map_err(|_| Error::conflict("private_storage_recovery", "private execution recovery requires the unlocked project"))?;
        }
        Ok(Some(descriptor.clone()))
    }

    async fn scoped<T, F>(&self, work: F) -> Result<T, InProcessError>
    where
        F: std::future::Future<Output = Result<T, InProcessError>>,
    {
        let scope = self.ensure_private().await?;
        crate::private_io::request_optional(scope, work).await
    }

    /// Verifies that the local machine can protect private project execution storage.
    pub async fn probe_private(&self) -> Result<(), InProcessError> {
        if !self.identity.lifecycle.is_local() {
            return Err(Error::forbidden(
                "local_private_only",
                "private filesystem execution is supported only by this computer's local machine",
            )
            .into());
        }
        self.ensure_private().await?.ok_or_else(|| {
            Error::forbidden("private_storage_scope", "no private workspace was selected")
        })?;
        Ok(())
    }

    /// Notifies the local machine that project `project`'s folder is gone.
    pub async fn project_gone(&self, project: &str) -> Result<(), InProcessError> {
        if !self.identity.lifecycle.is_local() {
            return Err(Error::forbidden(
                "local_private_only",
                "only this computer's local machine runs its projects",
            )
            .into());
        }
        let project = project.to_owned();
        let actor = actor_id(self.actor);
        blocking(&self.runs, move |runs| {
            runs.service.engine.forget_project(&project, &actor).map_err(|error| match error.kind() {
                std::io::ErrorKind::AlreadyExists => Error::conflict("project_present", error.to_string()),
                _ => Error::conflict("private_storage_busy", error.to_string()),
            })?;
            if let Some(pool) = runs.service.pool() {
                if let Err(error) = pool.close_project_namespace(&project) {
                    tracing::warn!("a project whose folder is gone: its executors: {error}");
                }
            }
            Ok(())
        })
        .await?;
        Ok(())
    }

    /// Retires runs and executors belonging to a vault view that was locked/removed.
    pub async fn project_gone_at(&self, view: &Path) -> Result<(), InProcessError> {
        if !self.identity.lifecycle.is_local() {
            return Err(Error::forbidden(
                "local_private_only",
                "only this computer's local machine runs its projects",
            )
            .into());
        }
        let view = view.to_owned();
        let actor = actor_id(self.actor);
        blocking(&self.runs, move |runs| {
            let projects = runs
                .service
                .engine
                .projects_at(&view)
                .map_err(|error| Error::conflict("private_storage_busy", error.to_string()))?;
            for project in projects {
                if let Some(pool) = runs.service.pool() {
                    pool.close_project_namespace(&project).map_err(|error| {
                        tracing::warn!("a vault view a lock ended: its executors: {error}");
                        Error::conflict(
                            "private_storage_busy",
                            "the project's executors there didn't close; asked again",
                        )
                    })?;
                }
                runs.service.engine.end_project(&project, &actor, &view).map_err(|error| match error.kind() {
                    std::io::ErrorKind::AlreadyExists => Error::conflict("project_present", error.to_string()),
                    _ => Error::conflict("private_storage_busy", error.to_string()),
                })?;
            }
            crate::private_io::forget_births(&view);
            Ok(())
        })
        .await?;
        Ok(())
    }

    /// Seals and closes the selected private workspace.
    pub async fn close_private(&self) -> Result<(), InProcessError> {
        let descriptor = self.ensure_private().await?.ok_or_else(|| {
            Error::forbidden("private_storage_scope", "no private workspace was selected")
        })?;
        let actor = actor_id(self.actor);
        crate::private_io::request_optional(Some(descriptor.clone()), async move {
            blocking(&self.runs, move |runs| {
                runs.service.engine.assert_private_idle(&descriptor.project_id).map_err(|_| {
                    Error::conflict(
                        "private_storage_busy",
                        "private execution or output finalization is still active",
                    )
                })?;
                if let Some(pool) = runs.service.pool() {
                    pool.close_private_namespace(&descriptor).map_err(|_| {
                        Error::conflict("private_storage_busy", "a private executor is still exiting")
                    })?;
                }
                runs.service.engine.close_private_storage(&descriptor.project_id).map_err(|_| {
                    Error::conflict("private_storage_busy", "private output custody is still active")
                })?;
                crate::private_io::close(&descriptor, &actor).map_err(|_| {
                    Error::conflict("private_storage_busy", "private input/output handles are still in use")
                })
            })
            .await
            .map_err(InProcessError::from)
        })
        .await
    }

    /// Submits a batch of runs (plus inline carried objects), optionally opening the event stream
    /// for `batch.follow` in the same call.
    pub async fn submit_batch(
        &self,
        mut batch: v1::RunBatch,
    ) -> Result<(Vec<Result<v1::RunState, InProcessError>>, Option<InProcessStream<v1::RunEvent>>), InProcessError> {
        self.scoped(async move {
            for request in &batch.runs {
                run_id(&request.id)?;
            }
            let follow = batch.runs.iter().position(|run| run.id == batch.follow);
            let followed_id = std::mem::take(&mut batch.follow);
            let admitted = self.identity.lifecycle.admit()?;
            let actor = self.actor;
            let carried = std::mem::take(&mut batch.objects);
            let accepted = blocking(&self.runs, move |runs| {
                for object in carried {
                    runs.objects.carried(&actor_id(actor), &object.digest, &object.data)?;
                }
                runs.accept(actor, batch.runs)
            })
            .await?;
            drop(admitted);
            let answers: Vec<Result<v1::RunState, InProcessError>> = accepted
                .into_iter()
                .map(|admitted| match admitted {
                    Ok((_, state)) => Ok(state),
                    Err(error) => Err(InProcessError::from(error)),
                })
                .collect();
            if !follow.is_some_and(|at| answers[at].is_ok()) {
                return Ok((answers, None));
            }
            let events = match machine_runs::follow(self.runs.clone(), actor, followed_id, 0, None).await {
                Ok(events) => events,
                Err(_) => return Ok((answers, None)),
            };
            let stream: InProcessStream<v1::RunEvent> = Box::pin(followed(
                &self.identity,
                received(events).map(|item| item.map_err(InProcessError::from)),
            ));
            Ok((answers, Some(stream)))
        })
        .await
    }

    /// Submits a machine update run.
    pub async fn update(&self, request: v1::RunRequest) -> Result<v1::RunState, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "private_storage_operation",
                "this operation is not part of private project execution",
            )
            .into());
        }
        run_id(&request.id)?;
        if request.spec.kind != v1::RunKind::Update {
            return Err(Error::validation(
                "invalid_kind",
                format!("work is sent to POST {}", v1::path::RUNS_BATCH),
            )
            .into());
        }
        let (_, state) = machine_update::submit(
            self.identity.clone(),
            self.runs.clone(),
            self.actor,
            request,
        )
        .await?;
        Ok(state)
    }

    /// Follows a run's event log after `after`.
    pub async fn events(&self, id: &str, after: u64) -> Result<InProcessStream<v1::RunEvent>, InProcessError> {
        let id = id.to_owned();
        self.scoped(async move {
            let (identity, actor, owned) = (self.identity.clone(), self.actor, id.clone());
            if blocking(&self.runs, move |runs| machine_update::owns(&identity, runs, actor, &owned)).await? {
                let events = machine_update::events(self.identity.clone(), id, after).await?;
                let stream: InProcessStream<v1::RunEvent> = Box::pin(followed(
                    &self.identity,
                    events.map(|item| item.map_err(InProcessError::from)),
                ));
                return Ok(stream);
            }
            let events = machine_runs::follow(self.runs.clone(), self.actor, id, after, None).await?;
            let stream: InProcessStream<v1::RunEvent> = Box::pin(followed(
                &self.identity,
                received(events).map(|item| item.map_err(InProcessError::from)),
            ));
            Ok(stream)
        })
        .await
    }

    /// Replaces the upcoming jobs list.
    pub async fn upcoming(&self, list: v1::Upcoming) -> Result<(), InProcessError> {
        self.listed(crate::ahead::UPCOMING, list.jobs).await
    }

    /// Replaces the prepare demand list.
    pub async fn prepare(&self, list: v1::Prepare) -> Result<(), InProcessError> {
        self.listed(crate::ahead::PREPARE, list.items).await
    }

    async fn listed(&self, prefix: &'static str, items: Vec<v1::Predicted>) -> Result<(), InProcessError> {
        self.scoped(async move {
            for item in &items {
                run_id(&format!("{prefix}{}", item.key))?;
            }
            let admitted = self.identity.lifecycle.admit()?;
            let actor = self.actor;
            blocking(&self.runs, move |runs| crate::ahead::put(runs, actor, prefix, items, admitted)).await?;
            Ok(())
        })
        .await
    }

    /// Lists runs newest-first before `before`, up to `limit`.
    pub async fn runs(&self, before: u64, limit: u32) -> Result<v1::RunList, InProcessError> {
        self.scoped(async move {
            let actor = self.actor;
            let list = blocking(&self.runs, move |runs| runs.list(actor, before, limit)).await?;
            Ok(list)
        })
        .await
    }

    /// Fetches the machine's current status frame.
    pub async fn status(&self) -> Result<v1::StatusFrame, InProcessError> {
        self.scoped(async move {
            let frame = machine_status::frame(&self.identity, &self.runs, self.actor).await?;
            Ok(frame)
        })
        .await
    }

    /// Watches status frames whenever the machine's state changes.
    pub async fn watch(&self) -> Result<InProcessStream<v1::StatusFrame>, InProcessError> {
        let scope = self.ensure_private().await?;
        let identity = self.identity.clone();
        let runs = self.runs.clone();
        let actor = self.actor;
        let frames = crate::private_io::request_optional(scope, async move {
            machine_status::watch(identity, runs, actor)
        })
        .await;
        Ok(Box::pin(frames.map(|item| item.map_err(InProcessError::from))))
    }

    /// Renews the idle clock and returns the updated status frame.
    pub async fn keepalive(&self) -> Result<v1::StatusFrame, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "private_storage_operation",
                "this operation is not part of private project execution",
            )
            .into());
        }
        let lifecycle = self.identity.lifecycle.clone();
        blocking(&self.runs, move |_| lifecycle.renew()).await?;
        let frame = machine_status::frame(&self.identity, &self.runs, self.actor).await?;
        Ok(frame)
    }

    /// Removes a cached model from the machine's store.
    pub async fn remove_model(&self, asked: v1::RemoveModel) -> Result<v1::RemovedModel, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "model_remove_scoped",
                "a model leaves the machine's store, never a project's",
            )
            .into());
        }
        let model = asked.model.trim().to_owned();
        if !tensorfs::format::model_name(&model) || model.contains('@') {
            return Err(Error::validation(
                "model_ref_invalid",
                "Specify a model repository as org/name, without a release or lane",
            )
            .into());
        }
        let admitted = self.identity.lifecycle.admit()?;
        let asker = actor_id(self.actor);
        let removed = blocking(&self.runs, move |runs| {
            let reading = runs.reading(&model, &asker)?;
            if !reading.none() {
                let who = reading.said("and").unwrap_or_else(|| "another render".to_owned());
                let refused = Error::conflict(
                    "model_in_use",
                    format!("{model} is being used by {who}. Remove it once that finishes."),
                );
                return Err(match reading.first() {
                    Some(first) => refused.next(format!("cozy run watch {first}")),
                    None => refused,
                });
            }
            let result = runs
                .service
                .engine
                .store
                .remove_cached_model(&model)
                .map_err(|e| Error::internal("model_remove_failed", e.to_string()))?;
            if result.removed {
                runs.service
                    .engine
                    .with_journal(|journal| journal.move_catalog())
                    .map_err(|e| Error::internal("model_remove_failed", e.to_string()))?;
                runs.service.engine.notify_activity();
            }
            Ok(v1::RemovedModel {
                model,
                removed: result.removed,
                cache_bytes_removed: result.cache_bytes_removed,
                retained_bytes: result.retained_bytes,
            })
        })
        .await?;
        drop(admitted);
        Ok(removed)
    }

    fn resolve_log(&self, name: &str) -> Result<logs::Log, InProcessError> {
        if self.private.is_some() {
            return Err(Error::forbidden(
                "private_storage_operation",
                "this operation is not part of private project execution",
            )
            .into());
        }
        match name {
            "tensorfs-transport" => Ok(logs::Log::rotated(self.identity.store_logs.clone(), "transport.log")),
            "memory" => Ok(logs::Log::rotated(self.identity.store_logs.clone(), "memory.log")),
            "tensord" => Ok(logs::Log::daily(self.identity.logs.clone(), "tensord")),
            _ => Err(Error::not_found("log_not_found", format!("this machine keeps no log {name}")).into()),
        }
    }

    /// Reads the newest `lines` whole lines (0 = all) of a machine log, optionally filtered from `since_ms`.
    pub async fn read_log(
        &self,
        name: &str,
        lines: u64,
        since_ms: Option<i64>,
    ) -> Result<Vec<u8>, InProcessError> {
        let log = self.resolve_log(name)?;
        let unreadable = |e: std::io::Error| Error::internal("log_unreadable", e.to_string());
        let body = blocking(&self.runs, move |_| {
            let text = log.read(logs::Start::Last(lines)).map_err(unreadable)?;
            let text = since_ms.map_or(text.as_str(), |since| v1::log_since(&text, since));
            Ok(text.as_bytes().to_vec())
        })
        .await?;
        Ok(body)
    }

    /// Follows a machine log from `lines` or cursor `after`.
    pub async fn follow_log(
        &self,
        name: &str,
        lines: u64,
        after: Option<&str>,
    ) -> Result<InProcessStream<v1::LogLines>, InProcessError> {
        let log = self.resolve_log(name)?;
        let start = match after {
            None => logs::Start::Last(lines),
            Some(id) => logs::Start::After(
                id.trim()
                    .parse()
                    .map_err(|_| Error::validation("invalid_request", "Last-Event-ID is not a log cursor"))?,
            ),
        };
        let unreadable = |e: std::io::Error| Error::internal("log_unreadable", e.to_string());
        let follow = blocking(&self.runs, move |_| match log.follow(start) {
            Ok(follow) => Ok(follow),
            Err(e) if e.is_unsupported() => Err(Error::unavailable("log_follow_unsupported", e.to_string())),
            Err(e) => Err(Error::internal("log_unreadable", e.to_string())),
        })
        .await?;
        let (sender, receiver) = tokio::sync::mpsc::channel(16);
        let leave = follow.on_leave();
        tokio::task::spawn_blocking(move || {
            let read = follow.run(|lines| sender.blocking_send(Ok(lines)).is_ok(), || !sender.is_closed());
            if let Err(e) = read {
                let _ = sender.blocking_send(Err(e));
            }
        });
        let stream = received(receiver).map(move |batch| {
            let _reading = &leave;
            match batch {
                Ok(batch) => Ok(v1::LogLines {
                    after: batch.after.to_string(),
                    text: batch.text,
                }),
                Err(e) => Err(InProcessError::from(unreadable(e))),
            }
        });
        Ok(Box::pin(followed(&self.identity, stream)))
    }

    /// Streams GPU gauge readings once per second while followed.
    pub async fn follow_gpus(&self) -> Result<InProcessStream<v1::GpuUse>, InProcessError> {
        let gauges = open_gauges(&self.identity, &self.runs).await?;
        let readings = futures_util::stream::unfold((gauges, true), |(gauges, first)| async move {
            if !first {
                if gauges.is_empty() {
                    return std::future::pending().await;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            let at_unix_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |at| at.as_millis() as i64);
            let gpus = gauges.read(at_unix_ms as usize / 1000).await;
            Some((Ok(v1::GpuUse { at_unix_ms, gpus }), (gauges, false)))
        });
        Ok(Box::pin(readings))
    }

    /// Returns the run's newest preview, or `None` when none is available yet.
    pub async fn preview(&self, id: &str) -> Result<Option<InProcessPreview>, InProcessError> {
        let id = id.to_owned();
        self.scoped(async move {
            run_id(&id)?;
            let actor = self.actor;
            let Some(preview) = blocking(&self.runs, move |runs| runs.preview(actor, &id)).await? else {
                return Ok(None);
            };
            Ok(Some(InProcessPreview {
                tag: format!("\"p{}\"", preview.n),
                step: format!("{}/{}", preview.position, preview.total),
                media_type: preview.media_type.clone(),
                body: Bytes::from(preview.bytes.clone()),
            }))
        })
        .await
    }

    /// Cancels a run (tombstoning an unknown id as canceled).
    pub async fn cancel(&self, id: &str) -> Result<v1::RunState, InProcessError> {
        let id = id.to_owned();
        self.scoped(async move {
            run_id(&id)?;
            let (identity, actor, owned) = (self.identity.clone(), self.actor, id.clone());
            if blocking(&self.runs, move |runs| machine_update::owns(&identity, runs, actor, &owned)).await? {
                return Ok(machine_update::cancel(&self.identity, &id).await?);
            }
            let state = blocking(&self.runs, move |runs| runs.cancel(actor, &id)).await?;
            Ok(state)
        })
        .await
    }

    /// Queries held byte ranges for each digest in `digests`, preserving order.
    pub async fn held_many(&self, digests: &[String]) -> Result<Vec<v1::HeldObject>, InProcessError> {
        let digests = digests.to_vec();
        self.scoped(async move {
            let actor = actor_id(self.actor);
            let held = blocking(&self.runs, move |runs| {
                digests
                    .into_iter()
                    .map(|digest| {
                        let ranges = runs.objects.held(&actor, &digest)?;
                        Ok(v1::HeldObject { digest, ranges })
                    })
                    .collect::<Result<Vec<_>, crate::objects::Refused>>()
                    .map_err(Error::from)
            })
            .await?;
            Ok(held)
        })
        .await
    }

    /// Lands multiple whole objects from local files directly into the object store.
    pub async fn put_objects(
        &self,
        objects: Vec<(String, u64, PathBuf)>,
    ) -> Result<Vec<v1::HeldObject>, InProcessError> {
        self.scoped(async move {
            drop(self.identity.lifecycle.admit()?);
            let actor = actor_id(self.actor);
            let mut held = Vec::with_capacity(objects.len());
            for (digest, length, path) in objects {
                if length > BATCHED_EACH {
                    return Err(Error::validation(
                        "object_too_large",
                        format!("{digest} is {length} bytes: one this large goes by PUT /v1/objects/{{digest}}"),
                    )
                    .into());
                }
                let data = tokio::fs::read(&path).await.map_err(|e| {
                    Error::validation("input_unreadable", format!("{}: {e}", path.display()))
                })?;
                if data.len() as u64 != length {
                    return Err(Error::validation(
                        "input_changed",
                        format!("{} changed: {} bytes, not {length}", path.display(), data.len()),
                    )
                    .into());
                }
                self.identity.lifecycle.transferred();
                let actor_for_call = actor.clone();
                let digest_for_call = digest.clone();
                let ranges = blocking(&self.runs, move |runs| {
                    runs.objects.carried(&actor_for_call, &digest_for_call, &data)?;
                    runs.objects.held(&actor_for_call, &digest_for_call).map_err(Error::from)
                })
                .await?;
                held.push(v1::HeldObject { digest, ranges });
            }
            Ok(held)
        })
        .await
    }

    /// Streams a single object from `path` directly into the local object store.
    pub async fn write_object(
        &self,
        digest: &str,
        length: u64,
        path: &Path,
        progress: &mut (dyn FnMut(u64, Option<f64>) + Send),
    ) -> Result<(), InProcessError> {
        let digest = digest.to_owned();
        let path = path.to_owned();
        self.scoped(async move {
            drop(self.identity.lifecycle.admit()?);
            let actor = actor_id(self.actor);
            let digest_open = digest.clone();
            let Some(upload) = blocking(&self.runs, move |runs| {
                runs.objects.upload(&actor, &digest_open, length).map_err(Error::from)
            })
            .await?
            else {
                if length == 0 {
                    progress(0, None);
                }
                return Ok(());
            };
            let mut file = tokio::fs::File::open(&path).await.map_err(|e| {
                Error::validation("input_unreadable", format!("{}: {e}", path.display()))
            })?;
            let started = Instant::now();
            progress(0, None);
            let (sender, mut receiver) = tokio::sync::mpsc::channel::<Bytes>(8);
            let landing = upload.clone();
            let runs = self.runs.clone();
            let private = crate::private_io::current();
            let writer = tokio::task::spawn_blocking(move || {
                crate::private_io::within(private, || -> Result<Vec<(u64, u64)>, crate::objects::Refused> {
                    let mut at = 0_u64;
                    let mut writer = landing.writer()?;
                    let mut wrote = Ok(());
                    while let Some(chunk) = receiver.blocking_recv() {
                        if at + chunk.len() as u64 > length {
                            wrote = Err(crate::objects::Refused {
                                code: "object_length_exceeded",
                                message: "the file grew past its expected length".into(),
                            });
                            break;
                        }
                        if let Err(error) = landing.write_at(&mut writer, at, &chunk) {
                            wrote = Err(error);
                            break;
                        }
                        at += chunk.len() as u64;
                    }
                    drop(receiver);
                    let (held, _) = runs.objects.settled(&landing)?;
                    wrote.map(|()| held)
                })
            });
            let mut buf = vec![0_u8; READ_CHUNK];
            let mut sent = 0_u64;
            let mut read_error: Option<InProcessError> = None;
            while sent < length {
                let want = ((length - sent) as usize).min(buf.len());
                match file.read(&mut buf[..want]).await {
                    Ok(0) => {
                        read_error = Some(
                            Error::validation(
                                "input_unreadable",
                                format!("{}: ended at {sent} of {length} bytes", path.display()),
                            )
                            .into(),
                        );
                        break;
                    }
                    Ok(n) => {
                        self.identity.lifecycle.transferred();
                        if sender.send(Bytes::copy_from_slice(&buf[..n])).await.is_err() {
                            break;
                        }
                        sent += n as u64;
                        let rate = sent as f64 / started.elapsed().as_secs_f64().max(1e-3);
                        progress(sent, Some(rate));
                    }
                    Err(e) => {
                        read_error = Some(
                            Error::validation("input_unreadable", format!("{}: {e}", path.display()))
                                .into(),
                        );
                        break;
                    }
                }
            }
            drop(sender);
            let held = writer
                .await
                .map_err(|_| Error::internal("machine_operation_stopped", "machine operation stopped"))?
                .map_err(Error::from)?;
            if let Some(err) = read_error {
                return Err(err);
            }
            let landed = v1::held_bytes(&held);
            if landed < length {
                return Err(Error::unavailable(
                    "object_incomplete",
                    format!("the machine holds {landed} of the {length} bytes of {digest}"),
                )
                .into());
            }
            let rate = length as f64 / started.elapsed().as_secs_f64().max(1e-3);
            progress(length, (length > 0).then_some(rate));
            Ok(())
        })
        .await
    }

    /// Reads `[range.0, range.1)` (or the whole output when `range.1 <= range.0`) of an output
    /// at revision `rev` (0 = newest).
    pub async fn read_output(
        &self,
        target: &OutputTarget,
        range: (u64, u64),
        rev: u64,
    ) -> Result<InProcessOutput, InProcessError> {
        let target = target.clone();
        self.scoped(async move {
            let actor = self.actor;
            let index = (target.index > 0).then_some(target.index);
            let snapshot = blocking(&self.runs, move |runs| match target.member.as_str() {
                "" => runs.open_output(actor, &target.run, &target.output, index),
                member => runs.open_member(actor, &target.run, &target.output, index, member),
            })
            .await?;
            if rev > 0 && snapshot.rev != rev {
                return Err(InProcessError::with_status(
                    412,
                    Error::conflict(
                        "output_revision_moved",
                        format!("the output is at revision {}", snapshot.rev),
                    ),
                ));
            }
            let OutputSnapshot { rev, parts, length, media_type, .. } = snapshot;
            let (start, end) = if range.1 > range.0 {
                let start = range.0;
                let end = range.1.min(length);
                if start >= end {
                    return Err(InProcessError::with_status(
                        416,
                        Error::validation("range_unsatisfiable", format!("the output is {length} bytes")),
                    ));
                }
                (start, end)
            } else {
                (0, length)
            };
            let reader = from_offset(parts, start)
                .map_err(|e| Error::internal("output_unreadable", e.to_string()))?
                .take(end - start);
            let (sender, receiver) = tokio::sync::mpsc::channel(4);
            tokio::task::spawn_blocking(move || {
                let (mut reader, mut buffer, mut left) = (reader, vec![0_u8; 1 << 20], end - start);
                while left > 0 {
                    let read = match reader.read(&mut buffer) {
                        Ok(0) => Err(InProcessError::from(Error::internal(
                            "output_short",
                            "the output's bytes ended before its length",
                        ))),
                        Ok(n) => Ok(Bytes::copy_from_slice(&buffer[..n])),
                        Err(error) => Err(InProcessError::from(Error::internal(
                            "output_unreadable",
                            error.to_string(),
                        ))),
                    };
                    left = match &read {
                        Ok(bytes) => left - bytes.len() as u64,
                        Err(_) => 0,
                    };
                    if sender.blocking_send(read).is_err() {
                        return;
                    }
                }
            });
            let lifecycle = self.identity.lifecycle.clone();
            let body = received(receiver).map(move |chunk| {
                if chunk.is_ok() {
                    lifecycle.transferred();
                }
                chunk
            });
            Ok(InProcessOutput {
                rev,
                length,
                range: (start, end),
                media_type,
                body: Box::pin(body),
            })
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        api::auth::{Authority, Keys},
        machine::{lifecycle::Lifecycle, player::Reach, receipt::Readiness, stuck::Before, update},
        origin::Machine as OriginMachine,
        published::{layer::Torch, PackageSdk, Publisher},
        service::Service,
    };
    use ed25519_dalek::SigningKey;
    use sha2::{Digest as _, Sha256};

    fn test_machine(dir: &Path) -> InProcessMachine {
        let root = dir.join("root");
        let engine = root.join("var/lib/cozy/tensord");
        let generations = engine.join("generations");
        let store_dir = dir.join("store");
        let logs = dir.join("logs");
        std::fs::create_dir_all(&engine).unwrap();
        std::fs::create_dir_all(&generations).unwrap();
        std::fs::create_dir_all(&logs).unwrap();

        let store = crate::storage::open(&store_dir).unwrap();
        let origin = OriginMachine::new(store.clone(), None).unwrap();
        let service = Service::open(&engine, &generations, 1, store.clone()).unwrap();
        let objects = Arc::new(crate::objects::Objects::new(service.engine.clone()));

        let torch = Torch::Own { engine: engine.clone(), wanted: Default::default() };
        let paths = update::Paths::new(&engine, &root);
        let uv = crate::machine::uv::Uv::of(&root, &engine, false);
        let sdk = PackageSdk::selected(&paths.sdk(), uv.clone(), torch.clone());
        let publisher = Publisher::new(sdk, origin.clone(), &engine);
        let lifecycle = Lifecycle::open(dir.join("idle.json"), false, true, 900_000).unwrap();
        let updates = update::Updates::open(
            paths.clone(),
            uv,
            "3.12".into(),
            service.engine.clone(),
            Some(lifecycle.clone()),
            Some(origin),
        )
        .unwrap();

        let key = SigningKey::from_bytes(&[7_u8; 32]);
        let verifying = key.verifying_key();
        let authority = Authority {
            worker_id: "local-test-worker".into(),
            boot_id: "boot-test-1".into(),
            keys: Keys::fixed(vec![verifying]),
        };
        let identity = Arc::new(MachineIdentity {
            authority,
            cert_pem: String::new(),
            key_pem: String::new(),
            cert_der: Vec::new(),
            readiness: Readiness::open(None, false).unwrap(),
            started_at_ms: 1,
            lifecycle,
            hubs: Vec::new(),
            updates,
            webrtc: None,
            player: Reach::default(),
            webrtc_bound: None,
            store: store_dir.clone(),
            store_logs: store_dir.join("logs"),
            logs,
            gpus: Vec::new(),
            gpu_problems: Vec::new(),
            gpu_memory_limit: None,
            gpu_samples: None,
            mode: "shared",
            torch,
            stuck: Before::watch(Vec::new(), paths, false),
            broken: None,
        });
        let runs = Arc::new(Runs {
            service,
            objects: objects.clone(),
            local: Arc::new(crate::local_source::LocalSources::new(objects, publisher.clone(), &generations)),
            publisher,
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
        });
        InProcessMachine::new(identity, runs, verifying.to_bytes())
    }

    #[tokio::test]
    async fn status_objects_runs_cancel_and_errors() {
        let dir = tempfile::tempdir().unwrap();
        let machine = test_machine(dir.path());
        assert_eq!(machine.identity(), "in-process://local-test-worker");

        // Status frame directly without TLS/HTTP.
        let frame = machine.status().await.unwrap();
        assert_eq!(frame.worker_id, "local-test-worker");
        assert_eq!(frame.boot_id, "boot-test-1");

        // Keepalive renews idle clock and returns a frame.
        let kept = machine.keepalive().await.unwrap();
        assert_eq!(kept.worker_id, "local-test-worker");

        let sha256 = |bytes: &[u8]| -> String {
            let hex: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
            format!("sha256:{hex}")
        };

        // Object upload via put_objects and held_many.
        let small = dir.path().join("small.bin");
        let small_bytes = b"hello in-process tensord";
        std::fs::write(&small, small_bytes).unwrap();
        let small_digest = sha256(small_bytes);
        let landed = machine
            .put_objects(vec![(small_digest.clone(), small_bytes.len() as u64, small)])
            .await
            .unwrap();
        assert_eq!(landed.len(), 1);
        assert_eq!(v1::held_bytes(&landed[0].ranges), small_bytes.len() as u64);

        let queried = machine.held_many(&[small_digest.clone()]).await.unwrap();
        assert_eq!(queried.len(), 1);
        assert_eq!(v1::held_bytes(&queried[0].ranges), small_bytes.len() as u64);

        // Object upload via streaming write_object with progress callbacks.
        let large = dir.path().join("large.bin");
        let large_bytes = vec![0xAB_u8; 200_000];
        std::fs::write(&large, &large_bytes).unwrap();
        let large_digest = sha256(&large_bytes);
        let mut last_done = 0_u64;
        machine
            .write_object(&large_digest, large_bytes.len() as u64, &large, &mut |done, _| {
                assert!(done >= last_done);
                last_done = done;
            })
            .await
            .unwrap();
        assert_eq!(last_done, large_bytes.len() as u64);

        // Empty runs list, cancel tombstone, and preview None.
        let listed = machine.runs(0, 10).await.unwrap();
        assert!(listed.runs.is_empty());

        let canceled = machine.cancel("run-never-submitted").await.unwrap();
        assert_eq!(canceled.state, "canceled");

        let preview = machine.preview("run-never-submitted").await.unwrap();
        assert!(preview.is_none());

        // Missing log maps to 404 log_not_found.
        let err = machine.read_log("no-such-log", 10, None).await.unwrap_err();
        assert_eq!(err.status, 404);
        assert_eq!(err.error.code, "log_not_found");

        // Unscoped probe_private refuses fail-closed with 403 private_storage_scope.
        let err = machine.probe_private().await.unwrap_err();
        assert_eq!(err.status, 403);
        assert_eq!(err.error.code, "private_storage_scope");

        // Oversized object in put_objects refuses before reading with 400 object_too_large.
        let err = machine
            .put_objects(vec![(
                small_digest,
                BATCHED_EACH + 1,
                dir.path().join("does-not-exist.bin"),
            )])
            .await
            .unwrap_err();
        assert_eq!(err.status, 400);
        assert_eq!(err.error.code, "object_too_large");
    }
}
