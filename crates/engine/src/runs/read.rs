//! A run as its client reads it (`api::machine`): its state, its log and its outputs, and what the
//! machine holds for a caller. A finished run's log is made once, at its first read, and kept.
use super::Runs;
use crate::{
    api::auth::VerifiedActor,
    execution::{Heard, News, Said},
    gpu_service::{without_gpus, KeptMember, Level},
    journal::{Execution, State},
    objects::refusal,
    stored,
};
use api::{error::Error, machine as v1};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap},
    io::{self, Read},
    sync::Arc,
    time::{Duration, Instant},
};
use tensorfs::format::ObjectRef;
use tensorfs::sha256;

/// One consistent view of an output's current bytes: its parts in order.
pub(crate) struct OutputSnapshot {
    pub parts: Vec<(crate::ephemeral::Part, u64)>,
    pub length: u64,
    /// The 1-based ordinal of this (output, index)'s products in the run's log.
    pub rev: u64,
    pub media_type: String,
    /// `sha256:<hex>`, set once the run is terminal (the output is final).
    pub sha256: Option<String>,
}

fn scope_allows(record: &Execution) -> bool {
    match crate::private_io::http_scope() {
        None => true,
        Some(scope) => scope.as_ref().map(|scope| scope.project_id.as_str())
            == record.invocation.local_private.as_ref().map(|scope| scope.project_id.as_str()),
    }
}

const LIVE: [&str; 3] = ["queued", "starting", "running"];

/// A run's state by name. An attempt is queued until it runs; only a run sent here is accepted
/// before it is prepared.
fn state_name(record: &Execution) -> &'static str {
    match record.state {
        State::Completed => "succeeded",
        State::Failed => "failed",
        State::Canceled => "canceled",
        State::Queued if record.waiting_reason.as_deref() == Some(crate::journal::PREPARING) => "preparing",
        State::Queued if record.waiting_reason.as_deref() == Some(crate::journal::NEEDS_ACCESS) => "needs_access",
        State::Queued => "queued",
        // Out of its queue, its executor starting: not yet running.
        State::Starting => "starting",
        State::Running => "running",
        State::Unknown => "unknown",
    }
}

impl Runs {
    /// Resolves the sealed-vault scope for reading public run `request_id` as `actor`.
    ///
    /// - When sealed vaults are disabled, returns `Ok(None)`.
    /// - When an explicit task/thread vault scope is already active (e.g. HTTP
    ///   `Cozy-Project-Scope`), enforces that exact scope and never crosses scopes:
    ///   returns `Ok(Some(scope))` if unlocked and accessible to `actor`, else `423 vault_locked`
    ///   naming that scope in `metadata`.
    /// - When no ambient scope is set (WebRTC `cozy/1` sessions, HTTP play links without a scope
    ///   header), resolves the run's scope from the manager's run-to-scope index and verifies
    ///   `actor` is in that scope's `authorized_actors` set.
    pub(crate) fn resolve_vault_scope(
        &self,
        actor: VerifiedActor,
        request_id: &str,
    ) -> Result<Option<String>, Error> {
        let Some(vault) = self.service.engine.sealed_vault() else {
            return Ok(None);
        };
        let signer = actor_id(actor);
        if let Some(scope) = crate::sealed_vault::current_scope() {
            if let Some(used) = vault.enter(&scope, &signer) {
                crate::sealed_vault::hold(used);
                return Ok(Some(scope));
            }
            let mut err = Error::conflict(
                "vault_locked",
                format!(
                    "encrypted worker vault scope {scope} is locked; unlock with its scope vault key"
                ),
            )
            .with_status(Some(423));
            err.metadata = Some(json!({ "scope": scope }));
            return Err(err);
        }
        let private = crate::private_io::current();
        let stored = crate::journal::stored_id(private.as_ref(), request_id);
        if let Some(scope) = vault.scope_for_run(&stored, &signer, actor.owner) {
            if let Some(used) = vault.enter(&scope, &signer) {
                crate::sealed_vault::hold(used);
                return Ok(Some(scope));
            }
        }
        if vault.has_inaccessible_scope(&signer) {
            return Err(Error::conflict(
                "vault_locked",
                "encrypted worker vault scope is locked; unlock with its scope vault key",
            )
            .with_status(Some(423)));
        }
        Err(Error::not_found(
            "run_not_found",
            "this machine has no such run",
        ))
    }

    fn workspace_id(&self) -> String {
        self.service.engine.workspace_id()
    }
    /// `actor`'s run `id`.
    fn record(&self, actor: VerifiedActor, id: &str) -> Result<Execution, Error> {
        let record = self.service
            .engine
            .get_public(reader(actor).as_deref(), id)
            .map_err(|error| match error.kind() {
                io::ErrorKind::NotFound => Error::not_found("run_not_found", "this machine has no such run"),
                _ => problem(error),
            })?;
        if !scope_allows(&record) { return Err(Error::forbidden("private_storage_scope", "the run belongs to another project storage scope")); }
        Ok(record)
    }
    fn state_of(&self, record: &Execution) -> Result<v1::RunState, Error> {
        let context = record
            .submission
            .as_ref()
            .ok_or_else(|| Error::internal("internal", "public submission context absent"))?;
        let sequence = self
            .service
            .engine
            .public_terminal(&record.id)
            .map_err(problem)?
            .map(|held| {
                stored::decode::<stored::LogPage>(&held)
                    .map(|page| page.head_sequence)
                    .map_err(|_| Error::internal("custody_corrupt", "The saved run history on this machine could not be read."))
            })
            .transpose()?
            .unwrap_or(record.revision)
            .max(record.revision);
        let invocation = &record.invocation;
        let gpus = match record.state {
            State::Starting | State::Running => self
                .service
                .pool()
                .map(|pool| pool.gpus_held(record.root_seq()))
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        Ok(v1::RunState {
            id: context.request_id.clone(),
            number: record
                .id
                .parse()
                .map_err(|_| Error::internal("internal", "invalid journal run number"))?,
            state: state_name(record).into(),
            sequence,
            attempt: record.attempt.max(1),
            starting_at_ms: record.starting_at_ms,
            started_at_ms: record.started_at_ms,
            target: [invocation.package.as_str(), invocation.entrypoint.as_str()]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join("/"),
            accepted_at_ms: record.accepted_at_ms,
            finished_at_ms: record.finished_at_ms,
            liveness: self.service.engine.liveness_of(&record.id),
            gpus,
            ..Default::default()
        })
    }
    /// `actor`'s run `id` now.
    pub(crate) fn state(&self, actor: VerifiedActor, id: &str) -> Result<v1::RunState, Error> {
        self.state_of(&self.record(actor, id)?)
    }
    /// `actor`'s list item `id` now (`ahead`), with why it failed if it did: its caller sends it again or not by that (cl-1104).
    pub(crate) fn listed_state(&self, actor: VerifiedActor, id: &str) -> Result<v1::RunState, Error> {
        let record = self.record(actor, id)?;
        let mut state = self.state_of(&record)?;
        if record.state == State::Failed {
            let failure = crate::journal::Failure::decode(record.failure.as_deref().unwrap_or_default()).map_err(problem)?;
            let origin = match failure.origin {
                1 => "author",
                2 => "runtime",
                6 => "request",
                _ => "machine",
            };
            state.reason = Some(message_reason(&failure.code, &safe(&failure.message, 1024), origin));
        }
        Ok(state)
    }
    fn page(&self, actor: VerifiedActor, states: &[String], before: u64, newest: bool, limit: usize) -> Result<Vec<v1::RunState>, Error> {
        let records = self
            .service
            .engine
            .actor_page(reader(actor).as_deref(), 0, before, newest, states, limit)
            .map_err(problem)?;
        records.iter().filter(|record| scope_allows(record)).map(|record| self.state_of(record)).collect()
    }
    /// `actor`'s run `id`'s newest preview, if it has one yet (cr-282). Asking makes its executor
    /// make them for a while; an ended run has none.
    pub(crate) fn preview(&self, actor: VerifiedActor, id: &str) -> Result<Option<Arc<crate::execution::Preview>>, Error> {
        let record = self.record(actor, id)?;
        if record.state.terminal() {
            return Ok(None);
        }
        Ok(self.service.engine.want_preview(&record.id))
    }
    /// The runs `actor` reads, newest first, before the run numbered `before` (0: the newest); never a list's (`ahead`).
    pub(crate) fn list(&self, actor: VerifiedActor, before: u64, limit: u32) -> Result<v1::RunList, Error> {
        let limit = if limit == 0 { 64 } else { limit.min(256) };
        let runs = self.page(actor, &[], before, true, limit as usize)?;
        Ok(v1::RunList { runs: runs.into_iter().filter(|run| !crate::ahead::hidden(&run.id)).collect() })
    }
    /// The runs of `actor`'s that have not ended, oldest first; never a list's (`ahead`).
    pub(crate) fn live(&self, actor: VerifiedActor) -> Result<Vec<v1::RunState>, Error> {
        let runs = self.page(actor, &LIVE.map(String::from), 0, false, 256)?;
        Ok(runs.into_iter().filter(|run| !crate::ahead::hidden(&run.id)).collect())
    }
    /// The runs here not ended that read `model` (org/name), each once by the id its sender gave it: one downloading it now, and
    /// one whose plan binds it (a child by its root's). `asker` hears its own by their ids, any other's counted (cl-1223).
    pub(crate) fn reading(&self, model: &str, asker: &str) -> Result<crate::others::Others, Error> {
        let engine = &self.service.engine;
        let named = |name: &str| name.eq_ignore_ascii_case(model);
        let mut runs: Vec<String> = crate::activity::downloading().into_iter()
            .filter(|(_, models)| models.iter().any(|m| named(m)))
            .map(|(run, _)| run)
            .collect();
        // Who sent each, by the id it sent it under.
        let mut senders = std::collections::HashMap::new();
        for record in engine.nonterminal(usize::MAX).map_err(problem)? {
            if let Some(submission) = record.submission.as_ref() {
                senders.insert(submission.request_id.clone(), submission.actor.clone());
            }
            let Some(submission) = record.submission.as_ref().filter(|s| !s.preparation_id.is_empty()) else { continue };
            // A closed project's runs run nothing now.
            let Ok(scope) = crate::execution::Engine::project_of(&record) else { continue };
            let preparation = crate::private_io::within(scope, || engine.preparation(&submission.actor, &submission.preparation_id))
                .map_err(problem)?;
            let Some(plan) = preparation.map(|p| crate::gpu_service::Plan::of(&p)).transpose().map_err(problem)? else { continue };
            let reads = plan.models().iter().any(|row| {
                let adapters = row["adapters"].as_array().into_iter().flatten().map(|adapter| &adapter["model"]);
                std::iter::once(&row["repository"]).chain(adapters).filter_map(|name| name.as_str()).any(named)
            });
            if reads {
                let root = if record.invocation.root.is_empty() { &record.id } else { &record.invocation.root };
                runs.push(engine.run_name(root).sent_as().to_owned());
            }
        }
        runs.sort();
        runs.dedup();
        let reads = |id: &str| match senders.get(id).is_some_and(|sender| sender == asker) {
            true => crate::others::Read::Id,
            false => crate::others::Read::No,
        };
        Ok(crate::others::Others::of(runs, reads))
    }
    /// Cancels `actor`'s run `id`; an id this machine never received is recorded canceled.
    pub(crate) fn cancel(&self, actor: VerifiedActor, id: &str) -> Result<v1::RunState, Error> {
        match self.service.engine.get_public(reader(actor).as_deref(), id) {
            Ok(record) if !scope_allows(&record) => return Err(Error::forbidden("private_storage_scope", "the run belongs to another project storage scope")),
            Ok(_) => {},
            Err(error) if error.kind() == io::ErrorKind::NotFound => {},
            Err(error) => return Err(problem(error)),
        }
        let canceled = self.service.engine.cancel_run(&actor_id(actor), id).map_err(|error| match error.kind() {
            io::ErrorKind::Unsupported => refusal("update_control_unsupported", error.to_string()),
            io::ErrorKind::ResourceBusy => refusal("cancel_unavailable", error.to_string()),
            _ => problem(error),
        })?;
        if let Some(calls) = self.service.calls() {
            calls.canceled(&canceled);
        }
        self.state_of(&canceled)
    }

    /// Monotonically raises the scheduling priority of `actor`'s active/queued run `id` and any
    /// queued/active descendant GPU jobs (`cl-1855`). Non-owner peers are capped at `Normal`.
    pub(crate) fn promote_priority(
        &self,
        actor: VerifiedActor,
        id: &str,
        priority: v1::Priority,
    ) -> Result<v1::RunState, Error> {
        let effective = if actor.owner { priority } else { priority.min(v1::Priority::Normal) };
        let filter = reader(actor);
        let existing = self.service.engine.get_public(filter.as_deref(), id).map_err(|error| match error.kind() {
            io::ErrorKind::NotFound => Error::not_found("run_not_found", "this machine has no such run"),
            _ => problem(error),
        })?;
        if !scope_allows(&existing) {
            return Err(Error::forbidden(
                "private_storage_scope",
                "the run belongs to another project storage scope",
            ));
        }
        let (updated, promoted_keys) = self
            .service
            .engine
            .promote_priority(filter.as_deref(), id, effective)
            .map_err(problem)?;
        self.service.promote_gpu_jobs(&promoted_keys, effective);
        self.state_of(&updated)
    }

    /// Immediately purges all output/input blobs, result/staging/scratch dirs, in-memory triage,
    /// and journal rows for terminal run `id` owned by `actor`; `wholly`, what's held of it for reuse too. Idempotent if already purged.
    pub(crate) fn purge_artifacts(&self, actor: VerifiedActor, id: &str, wholly: bool) -> Result<(), Error> {
        let filter = reader(actor);
        match self.service.engine.get_public(filter.as_deref(), id) {
            Ok(record) if !scope_allows(&record) => {
                return Err(Error::forbidden(
                    "private_storage_scope",
                    "the run belongs to another project storage scope",
                ));
            }
            Ok(record) if !record.state.terminal() => {
                return Err(Error::conflict(
                    "precondition_failed",
                    "cannot purge artifacts of an unfinished run",
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(problem(error)),
        }
        self.service
            .engine
            .purge_run_artifacts(filter.as_deref(), id, wholly)
            .map(|_| ())
            .map_err(|error| match error.kind() {
                io::ErrorKind::ResourceBusy => {
                    Error::conflict("precondition_failed", error.to_string())
                }
                _ => problem(error),
            })
    }

    /// Creates or extends a remote artifact pin/lease (`POST /v1/artifacts/lease`).
    /// Owner decision (2026-12-16): Leases do not expire by TTL timers; they persist until
    /// explicitly released (`DELETE /v1/artifacts/lease/{id}`) or rental teardown.
    pub(crate) fn lease_artifact(
        &self,
        actor: VerifiedActor,
        req: &v1::ArtifactLeaseRequest,
    ) -> Result<(bool, v1::ArtifactLease), Error> {
        if req.ttl_secs == Some(0) {
            return Err(Error::validation(
                "invalid_ttl",
                "ttl_secs must be greater than zero",
            ));
        }
        let now_ms = crate::machine::lifecycle::now_ms();
        let expires_at_ms = i64::MAX;
        let raw_actor = actor_id(actor);
        let actor_key = crate::private_io::resource_key(&raw_actor);

        if let Some(lease_id) = req.lease_id.as_deref() {
            let lease_id = lease_id.trim();
            if lease_id.is_empty() || lease_id.len() > 256 {
                return Err(Error::validation(
                    "invalid_lease_id",
                    "a lease id is 1-256 bytes",
                ));
            }
            let _custody = self.objects.guard();
            let existing = self
                .service
                .engine
                .artifact_lease(lease_id)
                .map_err(problem)?;
            let Some(existing) = existing else {
                return Err(Error::not_found(
                    "lease_not_found",
                    "this machine holds no such artifact lease",
                ));
            };
            if existing.actor != actor_key {
                return Err(Error::forbidden(
                    "lease_forbidden",
                    "this artifact lease belongs to another actor",
                ));
            }
            let digest = format!("sha256:{}", existing.sha256);
            if self.objects.stat(&raw_actor, &digest).map_err(problem)?.is_none() {
                drop(_custody);
                let _ = self.service.engine.release_artifact_lease(&actor_key, lease_id);
                return Err(Error::not_found(
                    "artifact_not_found",
                    "the leased artifact bytes are no longer held",
                ));
            }
            let updated = self
                .service
                .engine
                .extend_artifact_lease(lease_id, &actor_key, expires_at_ms, now_ms)
                .map_err(|err| match err.kind() {
                    io::ErrorKind::PermissionDenied => Error::forbidden(
                        "lease_forbidden",
                        "this artifact lease belongs to another actor",
                    ),
                    _ => problem(err),
                })?;
            let Some(row) = updated else {
                return Err(Error::not_found(
                    "lease_not_found",
                    "this machine holds no such artifact lease",
                ));
            };
            let object = ObjectRef {
                sha256: row.sha256.clone(),
                length: row.length,
            };
            self.objects.retain(std::slice::from_ref(&object)).map_err(gone(problem))?;
            return Ok((
                false,
                v1::ArtifactLease {
                    id: row.id,
                    artifact: format!("artifact:sha256:{}", row.sha256),
                    digest: format!("sha256:{}", row.sha256),
                    length: row.length,
                    expires_at_ms: row.expires_at_ms,
                },
            ));
        }

        let (hex, length) = if let (Some(run_id), Some(output)) =
            (req.run_id.as_deref(), req.output.as_deref())
        {
            let index = (req.index > 0).then_some(req.index);
            let snapshot = self.open_output(actor, run_id, output, index)?;
            let Some(digest) = snapshot.sha256 else {
                return Err(Error::conflict(
                    "artifact_not_ready",
                    "the run output is not finished yet",
                ));
            };
            let hex = parse_artifact_hex(&digest)?;
            if let Some(asked) = req.artifact.as_deref() {
                let asked_hex = parse_artifact_hex(asked)?;
                if asked_hex != hex {
                    return Err(Error::validation(
                        "artifact_digest_mismatch",
                        "artifact digest does not match the named run output",
                    ));
                }
            }
            (hex, snapshot.length)
        } else if let Some(asked) = req.artifact.as_deref() {
            let hex = parse_artifact_hex(asked)?;
            let digest = format!("sha256:{hex}");
            let Some(stat) = self.objects.stat(&raw_actor, &digest).map_err(problem)? else {
                return Err(Error::not_found(
                    "artifact_not_found",
                    format!("this machine does not hold artifact:{digest} for this caller"),
                ));
            };
            (hex, stat.length)
        } else {
            return Err(Error::validation(
                "invalid_request",
                "specify lease_id, artifact, or run_id and output",
            ));
        };

        let object = ObjectRef {
            sha256: hex.clone(),
            length,
        };
        let _custody = self.objects.guard();
        self.objects
            .retain(std::slice::from_ref(&object))
            .map_err(gone(problem))?;
        let lease_id = format!("lease-{}", &crate::uuid::simple()[..24]);
        let row = self
            .service
            .engine
            .create_artifact_lease(&lease_id, &actor_key, &object, expires_at_ms, now_ms)
            .map_err(problem)?;
        crate::reclaim::wake_all();
        Ok((
            true,
            v1::ArtifactLease {
                id: row.id,
                artifact: format!("artifact:sha256:{}", row.sha256),
                digest: format!("sha256:{}", row.sha256),
                length: row.length,
                expires_at_ms: row.expires_at_ms,
            },
        ))
    }

    /// Explicitly releases a remote artifact lease early (`DELETE /v1/artifacts/lease/{id}`).
    /// Idempotent when the lease does not exist.
    pub(crate) fn release_artifact_lease(&self, actor: VerifiedActor, id: &str) -> Result<(), Error> {
        let id = id.trim();
        if id.is_empty() || id.len() > 256 {
            return Err(Error::validation(
                "invalid_lease_id",
                "a lease id is 1-256 bytes",
            ));
        }
        let actor_key = crate::private_io::resource_key(&actor_id(actor));
        match self
            .service
            .engine
            .release_artifact_lease(&actor_key, id)
            .map_err(problem)?
        {
            crate::journal::DeleteLeaseOutcome::NotFound
            | crate::journal::DeleteLeaseOutcome::Deleted { .. } => Ok(()),
            crate::journal::DeleteLeaseOutcome::Forbidden => Err(Error::forbidden(
                "lease_forbidden",
                "this artifact lease belongs to another actor",
            )),
        }
    }
    /// The run's journaled log after `after`: its published products, its memoized calls' results and its
    /// settled calls, as events with their journaled sequences.
    fn product_events(&self, record: &Execution, after: u64) -> Result<Vec<stored::LogEvent>, Error> {
        let attempt = record.attempt.max(1) as u64;
        let [products, calls, logs] = self.service.engine.history(&record.id, after).map_err(problem)?;
        let mut events = products
            .iter()
            .map(|stored| {
                let product = crate::products::decode(stored).map_err(problem)?;
                Ok(stored::LogEvent {
                    sequence: stored.sequence,
                    attempt_ordinal: attempt,
                    at_ms: stored.at_ms,
                    kind: "product".into(),
                    body_canonical_bytes: product_document(&product)?,
                    product: Some(product),
                    ..Default::default()
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let calls = calls.into_iter().map(|c| ("call", c));
        for (kind, stored) in calls.chain(logs.into_iter().map(|l| ("log", l))) {
            events.push(stored::LogEvent {
                sequence: stored.sequence,
                attempt_ordinal: attempt,
                at_ms: stored.at_ms,
                kind: kind.into(),
                body_canonical_bytes: stored.product,
                ..Default::default()
            });
        }
        events.sort_by_key(|event| event.sequence);
        Ok(events)
    }
    /// A root that settled (`Engine::finish`): its outcome made now, from what this machine holds
    /// now, so no later read depends on what may go meanwhile (its installation, its result
    /// copies, a store under pressure). One that can't be made yet is made by its next reader.
    pub(crate) fn settled(&self, record: &Execution) {
        let made = self.service.engine.private_storage(&record.id).map_err(problem)
            .and_then(|scope| crate::private_io::within(scope, || self.terminal(record)));
        // Another program has the project's file open: the run's reader says so.
        if let Some(error) = made.err().filter(|error| error.code != "file_held") {
            crate::private_io::warning(&self.service.engine, &record.id,
                format_args!("outcome is not made yet: {}: {}", error.code, error.message));
        }
    }
    fn terminal(&self, record: &Execution) -> Result<stored::LogPage, Error> {
        self.projection.at(&self.service.engine.run_key(&record.id), || self.make_terminal(record))
    }
    fn make_terminal(&self, record: &Execution) -> Result<stored::LogPage, Error> {
        if let Some(held) = self.service.engine.kept_outcome(&record.id).map_err(problem)? {
            return stored::decode::<stored::LogPage>(&held)
                .map_err(|_| Error::internal("custody_corrupt", "The saved run history on this machine could not be read."));
        }
        if !record.state.terminal() {
            return Err(Error::conflict("precondition_failed", "execution is not terminal"));
        }
        let context = record
            .submission
            .as_ref()
            .ok_or_else(|| Error::internal("internal", "public submission context absent"))?;
        let mut value = record.result.as_ref().map(|r| r.value.clone());
        let mut products = vec![];
        let mut schema_digest = None;
        // A warm run's result describes its preparation; no callable produced it.
        if let Some(result) = record
            .result
            .as_ref()
            .filter(|_| !record.invocation.generation.is_empty())
        {
            let held = self
                .service
                .engine
                .installation_for_generation(&context.actor, &record.invocation.generation)
                .map_err(problem)?;
            // Its installation removed since (`cozy package uninstall`): the environment's own record.
            // Without either this is a refusal, never a 500 its controller asks about forever.
            let interface: Value = match held {
                Some(held) => serde_json::from_slice(&held.interface)
                    .map_err(|_| Error::internal("custody_corrupt", "The cached package interface on this machine could not be read. Retry the run to reinstall it."))?,
                None => self.service.catalog.resolve(&record.invocation.generation)
                    .map(|generation| generation.record.interface.clone())
                    .map_err(|_| Error::conflict("result_unreadable",
                        format!("{} was removed from this machine before this run's result was read: run it again", record.invocation.package)))?,
            };
            let declaration =
                entrypoint(&interface, &record.invocation.entrypoint)?;
            let result_schema = api::interface::result(declaration);
            schema_digest = result_schema.map(identity).transpose()?;
            let mut references = std::collections::HashMap::new();
            for binding in &result.asset_bindings {
                let index = result
                    .artifacts
                    .iter()
                    .position(|a| a.name == binding.relative_path)
                    .ok_or_else(|| Error::internal("custody_corrupt", "A run output file is missing from local storage."))?;
                let artifact = &result.artifacts[index];
                let object = ObjectRef {
                    sha256: artifact.sha256.clone(),
                    length: artifact.length,
                };
                let owner = retention_owner(&self.workspace_id(), &context.actor, &context.request_id, &binding.asset_ref)?;
                let mut source = self
                    .service
                    .engine
                    .open_result(&record.id, index)
                    .map_err(problem)?;
                let native = crate::products::retain(
                    &self.service.engine,
                    &context.actor,
                    &record.id,
                    &owner,
                    &mut source,
                    &object,
                )
                .map_err(problem)?;
                // A tree's members are held too: Read serves them, a child may be handed it.
                if binding.media_type == api::tree::MEDIA {
                    let mut manifest = Vec::new();
                    self.service.engine.open_result(&record.id, index).map_err(problem)?
                        .read_to_end(&mut manifest).map_err(problem)?;
                    for api::tree::Member { sha256: sha, length, .. } in api::tree::parse(&manifest).map_err(problem)?.into_values() {
                        let member = result.artifacts.iter().position(|a| a.sha256 == sha && a.length == length)
                            .ok_or_else(|| Error::internal("custody_corrupt", "A file inside the run's output bundle is missing from local storage."))?;
                        let owner = identity(&json!({"workspace":self.workspace_id(),"actor":context.actor,
                            "request":context.request_id,"asset":binding.asset_ref,"member":sha}))?;
                        crate::products::retain(&self.service.engine, &context.actor, &record.id, &owner,
                            &mut self.service.engine.open_result(&record.id, member).map_err(problem)?,
                            &ObjectRef { sha256: sha, length }).map_err(problem)?;
                    }
                }
                references.insert(
                    binding.asset_ref.clone(),
                    (artifact.clone(), binding.media_type.clone(), native),
                );
            }
            if let Some(value) = &mut value {
                if let Some(result_schema) = api::interface::result(declaration) {
                    rewrite_assets(
                        value,
                        result_schema,
                        "",
                        stored::RunProductOp::Set,
                        0,
                        &references,
                        &mut products,
                    )?;
                } else if !references.is_empty() {
                    return Err(Error::internal(
                        "custody_corrupt",
                        "The package did not declare a result schema for this entrypoint.",
                    ));
                }
            }
        }
        // The log's published products keep their sequences; the result publishes only what
        // the log does not already show, after them.
        let mut events = self.product_events(record, 0)?;
        let shown: Vec<_> = events.iter().filter_map(|e| e.product.clone()).collect();
        let mut manifest_products = products.clone();
        let mut latest_shown: BTreeMap<(String, i32, u32), stored::RunProduct> = BTreeMap::new();
        for p in &shown {
            let idx = if p.op == stored::RunProductOp::Append as i32 { p.index } else { 0 };
            latest_shown.insert((p.output.clone(), p.op, idx), p.clone());
        }
        for ((out, op, idx), p) in latest_shown {
            let present = manifest_products.iter().any(|existing| {
                existing.output == out
                    && existing.op == op
                    && (existing.op != stored::RunProductOp::Append as i32 || existing.index == idx)
            });
            if !present {
                manifest_products.push(p);
            }
        }
        let output_entries = output_entries(&manifest_products)?;
        // An observer that last saw it queued still sees it start before it ends.
        if record.running_revision > 0 {
            events.push(stored::LogEvent {
                sequence: record.running_revision,
                attempt_ordinal: record.attempt.max(1) as u64,
                at_ms: record.started_at_ms,
                kind: "running".into(),
                body_canonical_bytes: canonical(&json!({"generation":record.attempt.max(1),"starting_at_ms":record.starting_at_ms}))?,
                ..Default::default()
            });
            events.sort_by_key(|event| event.sequence);
        }
        let first_sequence = record
            .revision
            .checked_add(1)
            .ok_or_else(|| Error::capacity("exhausted", "event cursor exhausted"))?;
        let fresh = products
            .into_iter()
            .filter(|product| !crate::products::shown(&shown, product));
        for (index, product) in fresh.enumerate() {
            events.push(stored::LogEvent {
                sequence: first_sequence + index as u64,
                attempt_ordinal: record.attempt.max(1) as u64,
                at_ms: record.finished_at_ms,
                kind: "product".into(),
                body_canonical_bytes: product_document(&product)?,
                product: Some(product),
                ..Default::default()
            });
        }
        // The Python worker's run facts: which Runtime executed it, and for how long.
        let attempt = record.attempt.max(1) as u64;
        let mut facts = vec![];
        if let Some(executor) = record
            .executor
            .as_ref()
            .filter(|e| !e.runtime_version.is_empty())
        {
            facts.push(("executor", json!({"request":context.request_id,"attempt":attempt,"pid":executor.pid,"runtime_version":executor.runtime_version,"tensorfs_version":executor.tensorfs_version})));
        }
        let mut timing = json!({"attempt":attempt,"terminal":true});
        if record.started_at_ms > 0 && record.finished_at_ms >= record.started_at_ms {
            timing["execution_ms"] = json!((record.finished_at_ms - record.started_at_ms) as f64);
        }
        facts.push(("run.timing", timing));
        for (kind, body) in facts {
            events.push(stored::LogEvent {
                sequence: first_sequence + events.len() as u64,
                attempt_ordinal: attempt,
                at_ms: record.finished_at_ms,
                kind: kind.into(),
                body_canonical_bytes: canonical(&body)?,
                ..Default::default()
            });
        }
        let mut body = json!({"format":"cozy.machine.outcome/1", "request_id":context.request_id, "attempt_ordinal":record.attempt.max(1), "invocation_spec_digest":context.invocation_digest});
        // Executor return clears live process custody, not the persisted start authorization.
        if record.started_at_ms != 0 {
            body["execution_started"] = json!(true);
        }
        let (status, code, origin, message, error_code) = match record.state {
            State::Completed => (1, 0, 2, "completed".to_string(), String::new()),
            State::Canceled if record.cancel_actor.as_deref() == Some("machine:gpu_pressure") => (
                4,
                11,
                3,
                "yielded to external GPU memory pressure; this run was not restarted".to_string(),
                "canceled".into(),
            ),
            State::Canceled => (4, 11, 6, "explicitly canceled".to_string(), "canceled".into()),
            _ => {
                let failure = crate::journal::Failure::decode(
                    record
                        .failure
                        .as_deref()
                        .unwrap_or_default(),
                ).map_err(problem)?;
                (
                    failure.status,
                    failure.cause,
                    failure.origin,
                    safe(&failure.message, 4096),
                    failure.code,
                )
            }
        };
        body["status"] = json!(status);
        body["cause"] = if code == 0 {
            json!({"origin":origin})
        } else {
            json!({"code":code,"origin":origin,"detail":safe(&message, 1024)})
        };
        body["safe_message"] = json!(message);
        if !error_code.is_empty() {
            body["error_code"] = json!(error_code);
        }
        // Observation only: the failed attempt's bundle, written before the run settled.
        if let Some(detail) = self.service.engine.failure_detail(&record.id).map_err(problem)? {
            body["failure_detail"] = json!(detail);
        }
        if !output_entries.is_empty() {
            body["output_manifest"] = json!({"outputs":output_entries});
        }
        if let Some(value) = value {
            body["result"] = json!({"result_schema_digest":schema_digest, "inline_result":STANDARD.encode(crate::boundary_json::exact(&value))});
        }
        if let Some(result) = record.result.as_ref().filter(|r| !r.adjustments.is_empty()) {
            body["adjustments"] = json!(result.adjustments);
        }
        let bytes = canonical(&body)?;
        let digest = sha256::digest(&bytes);
        let outcome = stored::AttemptOutcome {
            worker_boot_id: record.acceptance_boot_id.clone(),
            request_id: context.request_id.clone(),
            attempt_ordinal: record.attempt.max(1) as u64,
            invocation_spec_digest: if record.canceled_before_acceptance {
                Vec::new() // cancellation accepted no invocation spec
            } else {
                digest_bytes(&context.invocation_digest)?
            },
            outcome_id: format!("out-{}", sha256::hex(&digest)),
            outcome_digest: digest.to_vec(),
            outcome_canonical_bytes: bytes,
        };
        let sequence = events
            .last()
            .map_or(record.revision, |event| event.sequence.max(record.revision))
            + 1;
        events.push(stored::LogEvent {
            sequence,
            attempt_ordinal: outcome.attempt_ordinal,
            at_ms: record.finished_at_ms,
            kind: "outcome".into(),
            body_canonical_bytes: canonical(&json!({
                "state":match record.state { State::Completed => "completed", State::Canceled => "canceled", _ => "failed" },
                "outcome_id":outcome.outcome_id,
                "outcome_digest":format!("sha256:{}",sha256::hex(&outcome.outcome_digest))
            }))?,
            outcome: Some(outcome),
            ..Default::default()
        });
        let page = stored::LogPage {
            events,
            next_after: sequence,
            head_sequence: sequence,
            compacted_through: record.revision,
        };
        let committed = self
            .service
            .engine
            .commit_public_terminal(&record.id, stored::encode(&page))
            .map_err(problem)?;
        stored::decode::<stored::LogPage>(&committed)
            .map_err(|_| Error::internal("custody_corrupt", "The saved run history on this machine could not be read."))
    }
    /// One output of `actor`'s run `id`: its current bytes. `index` is a list item's 1-based index.
    pub(crate) fn open_output(
        &self,
        actor: VerifiedActor,
        id: &str,
        output: &str,
        index: Option<u32>,
    ) -> Result<OutputSnapshot, Error> {
        let record = self.record(actor, id)?;
        self.open_output_record(&record, output, index)
    }

    /// One output of an internal child execution owned by `actor` (used by in-process `.wasm`).
    pub(crate) fn open_output_for_actor(
        &self,
        actor: &str,
        exec_id: &str,
        output: &str,
        index: Option<u32>,
    ) -> Result<OutputSnapshot, Error> {
        let record = self.service.engine.get(exec_id).map_err(|error| match error.kind() {
            io::ErrorKind::NotFound => Error::not_found("output_not_found", "this machine has no such run or output"),
            _ => problem(error),
        })?;
        if record.submission.as_ref().is_some_and(|s| !s.actor.is_empty() && s.actor != actor) {
            return Err(Error::not_found("output_not_found", "this machine has no such run or output"));
        }
        let current_project = crate::private_io::current().map(|s| s.project_id);
        let record_project = record
            .invocation
            .local_private
            .as_ref()
            .map(|s| s.project_id.as_str());
        if !scope_allows(&record) || current_project.as_deref() != record_project {
            return Err(Error::forbidden(
                "private_storage_scope",
                "the run belongs to another project storage scope",
            ));
        }
        self.open_output_record(&record, output, index)
    }

    /// Decode the terminal [`v1::Outcome`] (including `result` and `outputs`) of child `exec_id`.
    pub(crate) fn child_outcome(&self, exec_id: &str) -> Result<v1::Outcome, Error> {
        let record = self.service.engine.get(exec_id).map_err(problem)?;
        let page = self.terminal(&record)?;
        let mut log = Log::default();
        for event in page.events {
            if let Some(ev) = log.event(event) {
                if let v1::Event::Outcome(outcome) = ev.event {
                    return Ok(outcome);
                }
            }
        }
        Err(Error::internal("custody_corrupt", "child terminal page missing outcome event"))
    }

    /// Gives the output `digest` a second name, `dest`, if it's one whole file of this machine's store. False when it isn't, or when
    /// `dest` can't be a name of it (another disk): then it's read and written instead.
    pub(crate) fn link_output(
        &self,
        actor: VerifiedActor,
        id: &str,
        output: &str,
        index: Option<u32>,
        digest: &str,
        dest: &std::path::Path,
    ) -> Result<bool, Error> {
        let record = self.record(actor, id)?;
        let (current, _) = self.product(&record, output, index)?;
        let Some(content) = current.content.filter(|content| {
            current.parts.is_empty() && digest.strip_prefix("sha256:") == Some(sha256::hex(&content.digest).as_str())
        }) else {
            return Ok(false);
        };
        let object = ObjectRef { sha256: sha256::hex(&content.digest), length: content.length };
        Ok(self.service.engine.link_run_part(&record.id, &object, dest).is_ok_and(|linked| linked))
    }

    fn open_output_record(
        &self,
        record: &Execution,
        output: &str,
        index: Option<u32>,
    ) -> Result<OutputSnapshot, Error> {
        let (current, rev) = self.product(record, output, index)?;
        let content = current
            .content
            .as_ref()
            .ok_or_else(|| Error::internal("custody_corrupt", "The run's output metadata is missing its content reference."))?;
        let refs: Vec<&stored::Ref> = if current.parts.is_empty() {
            vec![content]
        } else {
            current
                .parts
                .iter()
                .filter_map(|p| p.content.as_ref())
                .collect()
        };
        let parts = refs
            .into_iter()
            .map(|r| {
                let object = ObjectRef { sha256: sha256::hex(&r.digest), length: r.length };
                let part = self
                    .service
                    .engine
                    .open_run_part(Some(&record.id), &object)
                    .map_err(gone(problem))?;
                Ok((part, r.length))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(OutputSnapshot {
            parts,
            length: content.length,
            rev,
            media_type: current.media_type.clone(),
            sha256: record.state.terminal().then(|| format!("sha256:{}", sha256::hex(&content.digest))),
        })
    }

    /// The newest product of an output, and its revision.
    fn product(&self, record: &Execution, output: &str, index: Option<u32>) -> Result<(stored::RunProduct, u64), Error> {
        let absent = || Error::not_found("output_not_found", "this machine has no such run or output");
        let events = if record.state.terminal() {
            self.terminal(record)?.events
        } else {
            self.product_events(record, 0)?
        };
        let (op, position) = match index {
            Some(index) => (
                stored::RunProductOp::Append,
                index.checked_sub(1).ok_or_else(absent)?,
            ),
            None => (stored::RunProductOp::Set, 0),
        };
        let mut revisions: Vec<_> = events
            .into_iter()
            .filter_map(|event| event.product)
            .filter(|p| p.output == output && p.op == op as i32 && p.index == position)
            .collect();
        let rev = revisions.len() as u64;
        let current = revisions.pop().ok_or_else(absent)?;
        if current.checkpoint.is_some() {
            return Err(Error::validation("output_is_a_checkpoint", "checkpoint outputs are TensorFS references"));
        }
        Ok((current, rev))
    }
    /// One file of a tree output (`member`, its manifest path), at the output's revision.
    pub(crate) fn open_member(
        &self,
        actor: VerifiedActor,
        id: &str,
        output: &str,
        index: Option<u32>,
        member: &str,
    ) -> Result<OutputSnapshot, Error> {
        let tree = self.open_output(actor, id, output, index)?;
        if tree.media_type != api::tree::MEDIA {
            return Err(Error::validation("invalid_request", "only a tree output has members"));
        }
        let mut manifest = Vec::new();
        for (file, length) in tree.parts {
            file.take(length).read_to_end(&mut manifest).map_err(problem)?;
        }
        let document = crate::trees::parse(&manifest)
            .map_err(|_| Error::internal("custody_corrupt", "The run's output bundle manifest could not be read."))?;
        let object = document
            .get(member)
            .ok_or_else(|| Error::not_found("output_not_found", "the tree has no such member"))?;
        let (sha, length) = (object.sha256.as_str(), object.length);
        let record = self.record(actor, id)?;
        let part = self
            .service
            .engine
            .open_run_part(Some(&record.id), object)
            .map_err(gone(storage))?;
        Ok(OutputSnapshot {
            parts: vec![(part, length)],
            length,
            rev: tree.rev,
            media_type: "application/octet-stream".into(),
            sha256: Some(format!("sha256:{sha}")),
        })
    }
    /// A complete object this signer wrote, verified against `sha256` (hex) as it was stored.
    pub(crate) fn object(&self, actor: VerifiedActor, sha256: &str) -> Result<crate::ephemeral::Part, Error> {
        // Only an object this signer wrote: another signer's reads as absent.
        let held = self
            .service
            .engine
            .object(&crate::private_io::resource_key(&actor_id(actor)), sha256)
            .map_err(problem)?;
        let Some(length) = held else {
            return Err(Error::not_found("object_not_found", "this signer wrote no such object"));
        };
        let object = ObjectRef { sha256: sha256.to_string(), length };
        self.service
            .engine
            .open_run_part(None, &object)
            .map_err(gone(storage))
    }

    /// Opens an actor-owned/leased CAS object as an [`OutputSnapshot`] with hinted or magic-sniffed `media_type`.
    pub(crate) fn open_object_snapshot(
        &self,
        actor: &str,
        sha256_hex: &str,
        media_type_hint: Option<&str>,
    ) -> Result<OutputSnapshot, Error> {
        let held = self
            .service
            .engine
            .object(&crate::private_io::resource_key(actor), sha256_hex)
            .map_err(problem)?;
        let Some(length) = held else {
            return Err(Error::not_found(
                "artifact_not_found",
                format!("this machine does not hold artifact:sha256:{sha256_hex} for this caller"),
            ));
        };
        let object = ObjectRef {
            sha256: sha256_hex.to_owned(),
            length,
        };
        let part = self
            .service
            .engine
            .open_run_part(None, &object)
            .map_err(gone(storage))?;
        let media_type = match media_type_hint {
            Some(mt) if !mt.trim().is_empty() => mt.to_owned(),
            _ => sniff_part_media_type(&part, length),
        };
        Ok(OutputSnapshot {
            parts: vec![(part, length)],
            length,
            rev: 1,
            media_type,
            sha256: Some(format!("sha256:{sha256_hex}")),
        })
    }
    /// `actor`'s installations, each with what it holds now (`StatusFrame.environments`).
    pub(crate) fn environments(&self, actor: VerifiedActor) -> Result<Vec<v1::Environment>, Error> {
        let (actor, gpu) = (actor_id(actor), self.service.gpu());
        let held = gpu.as_ref().map(|gpu| gpu.levels()).unwrap_or_default();
        let mut environments = vec![];
        for installed in self.service.engine.installations(&actor).map_err(problem)? {
            let record = match self.service.catalog.record(&installed.generation) {
                Ok(record) => record,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => {
                    tracing::warn!(
                        error = crate::private_io::kind(&error),
                        "skipping environment with unreadable generation record"
                    );
                    continue;
                }
            };
            // `downloaded`: the store still holds every model of a preparation bound to it, read off its files (cl-1202).
            let bound = self
                .service
                .engine
                .planned(|at| crate::plans::all(at, &actor, &installed.alias))
                .map_err(problem)?;
            let downloaded = gpu.as_ref().is_some_and(|gpu| bound.iter().any(|bound| gpu.downloaded_now(bound)));
            let base = match downloaded {
                true => Level::Downloaded,
                false => Level::Installed,
            };
            // Only the installation's own App: a callee's executors in its environment are the
            // callee's.
            let level = held
                .get(&(installed.generation.clone(), record.application.clone()))
                .map_or(base, |held| base.max(*held));
            let interface: Value = match serde_json::from_slice(&installed.interface) {
                Ok(interface) => interface,
                Err(error) => {
                    tracing::warn!(
                        error = executor_api::misread(&error),
                        "skipping environment with undecodable cached interface"
                    );
                    continue;
                }
            };
            let mut entrypoints = api::interface::entrypoints(&interface)
                .filter_map(|e| api::interface::name(e).map(str::to_string))
                .collect::<Vec<_>>();
            entrypoints.sort();
            let functions = crate::estimate::functions(&self.service, &installed, &entrypoints);
            let release = match record.builtin() {
                true => api::RELEASE.to_owned(),
                false => installed.release,
            };
            environments.push(v1::Environment {
                functions,
                manifest: installed.manifest,
                level: level.name().into(),
                installation: installed.alias,
                package: installed.package,
                release,
                entrypoints,
                runtime: (record.dependencies.into_iter())
                    .find(|d| d.name == "cozy-runtime")
                    .map(|d| d.version)
                    .unwrap_or_default(),
                warning: String::new(),
                hub: installed.hub,
            });
        }
        environments.sort_by(|a, b| (&a.package, &a.release, &a.installation).cmp(&(&b.package, &b.release, &b.installation)));
        Ok(environments)
    }
    /// Each GPU's page accounting by UUID (`StatusFrame.gpus[].memory`).
    pub(crate) fn memory(&self) -> BTreeMap<String, v1::GpuMemory> {
        self.service.gpu().map(|gpu| gpu.memory()).unwrap_or_default()
    }
    /// Killed executors stuck in the kernel and the GPUs out of service they hold, by pid (cl-935).
    pub(crate) fn lost(&self) -> BTreeMap<u32, crate::gpu_service::Lost> {
        self.service.gpu().map(|gpu| gpu.lost()).unwrap_or_default()
    }
    /// Why each GPU out of service is, by UUID (cl-935).
    pub(crate) fn out_of_service(&self) -> BTreeMap<String, String> {
        self.service.gpu().map(|gpu| gpu.out_reasons()).unwrap_or_default()
    }
    /// The caller's warm set, each member with what it holds now (`StatusFrame.warm`).
    pub(crate) fn warm(&self, actor: VerifiedActor) -> Result<Vec<v1::WarmItem>, Error> {
        let actor = actor_id(actor);
        let kept = self
            .service
            .engine
            .read_journal(|journal| journal.warm_sets())
            .map_err(problem)?;
        let holds = self.service.gpu().map(|gpu| gpu.members(&actor));
        let mut items: Vec<v1::WarmItem> = vec![];
        // An item an orchestrator's callees joined is several members in a row: one item, at
        // its lowest member's level.
        let mut last: Option<(String, Level)> = None;
        for (position, (_, record)) in kept.iter().filter(|(of, _)| *of == actor).enumerate() {
            let kept: KeptMember = match serde_json::from_str(record) {
                Ok(kept) => kept,
                Err(error) => {
                    tracing::warn!(
                        position,
                        %error,
                        "skipping undecodable cached warm set member"
                    );
                    continue;
                }
            };
            // Before the pool has taken the set up (a restart in progress) it holds its code.
            let (level, held_back) = match &holds {
                Some(holds) => holds.get(position).copied().unwrap_or((Level::Installed, "")),
                None => match Level::named(&kept.level) {
                    Some(level) => without_gpus(level),
                    None => {
                        tracing::warn!(
                            position,
                            level = %kept.level,
                            "skipping cached warm set member with unknown level"
                        );
                        continue;
                    }
                },
            };
            if let (Some((sent, lowest)), Some(item)) = (&mut last, items.last_mut()) {
                if *sent == kept.item {
                    if level < *lowest {
                        *lowest = level;
                        (item.holds, item.held_back) = (level.name().into(), held_back.into());
                    }
                    continue;
                }
            }
            let sent = match STANDARD.decode(&kept.item) {
                Ok(sent) => sent,
                Err(error) => {
                    tracing::warn!(
                        position,
                        %error,
                        "skipping cached warm set member with invalid base64 payload"
                    );
                    continue;
                }
            };
            let mut item: v1::WarmItem = match serde_json::from_slice(&sent) {
                Ok(item) => item,
                Err(error) => {
                    tracing::warn!(
                        position,
                        %error,
                        "skipping cached warm set member with undecodable warm item"
                    );
                    continue;
                }
            };
            (item.holds, item.held_back) = (level.name().into(), held_back.into());
            items.push(item);
            last = Some((kept.item, level));
        }
        Ok(items)
    }
    /// Up to 256 of the run's stored events after those `log` has read, waiting up to 30 s for news when there is
    /// none: no event, and no words it hasn't heard. Also the run's id here.
    fn log_page(&self, actor: VerifiedActor, id: &str, log: &mut Log) -> Result<(stored::LogPage, String), Error> {
        const LOOK_AGAIN: Duration = Duration::from_secs(30);
        let engine = &self.service.engine;
        // The record holds the run's whole input, a chat's every turn: it is read again when something in it moved, never for words.
        let mut waited = false;
        if let Some((own, read_at)) = log.looked.take() {
            let until = Instant::now() + LOOK_AGAIN;
            loop {
                let seen = engine.cursor();
                if seen.observed != read_at {
                    break;
                }
                if engine.texts_untold(&own, &log.heard) {
                    log.looked = Some((own.clone(), read_at));
                    return Ok((stored::LogPage { next_after: log.after, ..Default::default() }, own));
                }
                // A stop is set before it wakes these: one seen here is never waited through.
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() || self.service.stopping() {
                    break;
                }
                // Another run's words wake this too, and are no news.
                engine.wait_told(seen, Some(left));
                waited = true;
            }
        }
        // Read before the record: what moves meanwhile is read at the next look.
        let mut seen = engine.cursor();
        // Lines asked for by now are of this page too (`log_after`).
        engine.flush_here();
        let mut record = self.record(actor, id)?;
        let quiet = !record.state.terminal() && record.revision <= log.after && !engine.texts_untold(&record.id, &log.heard);
        if quiet && !waited && !self.service.stopping() {
            engine.wait_told(seen, Some(LOOK_AGAIN));
            seen = engine.cursor();
            engine.flush_here();
            record = self.record(actor, id)?;
        }
        let (own, terminal) = (record.id.clone(), record.state.terminal());
        let page = self.log_after(record, log.after)?;
        if !terminal && page.next_after >= page.head_sequence {
            log.looked = Some((own.clone(), seen.observed));
        }
        Ok((page, own))
    }

    fn log_after(&self, record: Execution, after: u64) -> Result<stored::LogPage, Error> {
        if record.state.terminal() {
            let mut page = self.terminal(&record)?;
            page.events.retain(|event| event.sequence > after);
            page.events.truncate(256);
            page.next_after = page.events.last().map(|e| e.sequence).unwrap_or(after);
            return Ok(page);
        }
        // The Python worker's live kinds: `running` once, then the latest `progress`.
        let attempt = record.attempt.max(1) as u64;
        let event = |sequence: u64,
                     kind: &str,
                     body: &Value|
         -> Result<stored::LogEvent, Error> {
            Ok(stored::LogEvent {
                sequence,
                attempt_ordinal: attempt,
                at_ms: now_ms(),
                kind: kind.into(),
                body_canonical_bytes: canonical(body)?,
                ..Default::default()
            })
        };
        // Published products keep their journaled sequences; see `products.rs`.
        let mut events = self.product_events(&record, after)?;
        let head_sequence = events.last().map_or(0, |event| event.sequence).max(record.revision);
        // What was written since `record` was read is the next page's: some of it may be missing here, and a follower who went on
        // after the rest would never get it (cl-1614).
        events.retain(|event| event.sequence > after && event.sequence <= record.revision);
        let published = events.last().map_or(0, |event| event.sequence);
        let running = record.state == State::Running && record.running_revision > 0;
        if running && record.running_revision > after {
            let mut started = event(
                record.running_revision,
                "running",
                &json!({"generation":attempt,"starting_at_ms":record.starting_at_ms}),
            )?;
            started.at_ms = record.started_at_ms;
            events.push(started);
        }
        let floor = after.max(if running { record.running_revision } else { 0 });
        if record.revision > floor && record.revision > published {
            // A run preparing inside itself (`runs`) shows its stage and bytes as progress.
            let preparing = record.state == State::Queued
                && record.waiting_reason.as_deref() == Some(crate::journal::PREPARING);
            // What a queued run waits for (another run's install, a GPU) and its place in line are its state,
            // until it waits on downloads meanwhile: then they are its progress, by name (cl-1205), the client
            // saying both.
            let waiting = record.waiting.clone().filter(|_| record.state == State::Queued);
            let place = record.place.filter(|_| waiting.is_some());
            let payload = record.progress.as_ref().map(|progress| {
                serde_json::from_str::<Value>(progress)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or_else(|| json!({"stage":progress,"step_ms":0.0}))
            });
            let arriving = payload.as_ref().is_some_and(|p| p["waiting_on"].as_array().is_some_and(|on| !on.is_empty()));
            // Its executor starting, what it does there (`importing <package>`, `starting the executor`) is its state's reason.
            let starting = (payload.as_ref())
                .and_then(|p| p["stage"].as_str().map(str::to_owned))
                .filter(|_| record.state == State::Starting);
            if let Some(payload) = payload.filter(|_| (running || preparing) && waiting.is_none() || arriving) {
                // When it last moved, never when it is read: a silent run watchs how long it is.
                let mut moved = event(record.revision, "progress", &json!({"type":"progress","payload":payload}))?;
                let at = record.progress_at_ms.max(record.started_at_ms);
                if at > 0 {
                    moved.at_ms = at;
                }
                events.push(moved);
            } else {
                // Every cursor up to the head is answered, or a waiting client would spin.
                let waiting = waiting.or_else(|| record.waiting_reason.clone()).or(starting);
                events.push(event(record.revision, "state", &json!({"state":state_name(&record),"completed_units":record.completed_units,"waiting_reason":waiting,"place":place}))?);
            }
        }
        events.sort_by_key(|event| event.sequence);
        events.truncate(256);
        Ok(stored::LogPage {
            next_after: events.last().map(|e| e.sequence).unwrap_or(after),
            events,
            head_sequence,
            compacted_through: record.revision.saturating_sub(1),
        })
    }
}
/// Printable ASCII only, bounded to its head and tail: a reason is shown to the client verbatim.
fn safe(text: &str, limit: usize) -> String {
    crate::triage::ends(text, limit)
        .chars()
        .map(|c| if (' '..='~').contains(&c) { c } else { ' ' })
        .collect()
}
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
pub(crate) fn actor_id(actor: VerifiedActor) -> String {
    sha256::hex(&actor.public_key)
}
/// Whose runs `actor` reads: its own, or, for a rental's owner, every client's (none named).
fn reader(actor: VerifiedActor) -> Option<String> {
    (!actor.owner).then(|| actor_id(actor))
}
fn canonical(value: &Value) -> Result<Vec<u8>, Error> {
    serde_json_canonicalizer::to_vec(value)
        .map_err(|_| Error::validation("invalid_request", "JSON value is outside canonical profile"))
}

/// What a run's retained asset is kept by (`products::retain`): its `native_outputs` row's owner.
pub(crate) fn retention_owner(workspace: &str, actor: &str, request: &str, asset: &str) -> Result<String, Error> {
    identity(&json!({"workspace":workspace,"actor":actor,"request":request,"asset":asset}))
}
fn identity(value: &Value) -> Result<String, Error> {
    Ok(format!(
        "sha256:{}",
        sha256::hex(&sha256::digest(&canonical(value)?))
    ))
}
fn digest_bytes(value: &str) -> Result<Vec<u8>, Error> {
    let value = value
        .strip_prefix("sha256:")
        .ok_or_else(|| Error::internal("custody_corrupt", "An output file digest uses an unsupported algorithm."))?;
    if value.len() != 64 {
        return Err(Error::internal("custody_corrupt", "An output file digest has an invalid length."));
    }
    (0..32)
        .map(|i| {
            u8::from_str_radix(&value[2 * i..2 * i + 2], 16)
                .map_err(|_| Error::internal("custody_corrupt", "An output file digest is not valid hexadecimal."))
        })
        .collect()
}
/// A callable's declaration.
fn entrypoint<'a>(interface: &'a Value, name: &str) -> Result<&'a Value, Error> {
    api::interface::entrypoint(interface, name)
        .ok_or_else(|| Error::validation("invalid_request", "entrypoint is not declared by this held package: `cozy run <package>` lists its functions"))
}
fn problem(error: io::Error) -> Error {
    if let Some(locked) = crate::sealed_vault::downcast_locked(&error) {
        let mut err = Error::conflict("vault_locked", error.to_string()).with_status(Some(423));
        err.metadata = Some(serde_json::json!({
            "scope": locked.scope,
        }));
        return err;
    }
    if crate::project_objects::held_open(&error) || crate::private_io::silent(&error) {
        return crate::objects::Refused::from(error).into();
    }
    if let Some(why) = crate::objects::project_full(&error) {
        return Error::capacity("machine_disk_full", why);
    }
    match error.kind() {
        io::ErrorKind::NotFound => Error::not_found("not_found", error.to_string()),
        io::ErrorKind::AlreadyExists => Error::conflict("already_exists", error.to_string()),
        io::ErrorKind::InvalidInput => Error::validation("invalid_request", error.to_string()),
        io::ErrorKind::PermissionDenied => Error::forbidden("capability_scope", error.to_string()),
        _ => Error::conflict("precondition_failed", error.to_string()),
    }
}
/// An object's bytes absent from the store (collected, or let go of once copied into a project) as what they are: gone, said so
/// (`object_not_found`), which a reader settles as lost and asks for no more; any other failure as `otherwise` says it.
fn gone(otherwise: fn(io::Error) -> Error) -> impl Fn(io::Error) -> Error {
    move |error| match error.kind() {
        io::ErrorKind::NotFound => Error::not_found("object_not_found", error.to_string()),
        _ => otherwise(error),
    }
}
fn storage(error: impl std::fmt::Display) -> Error {
    Error::conflict("precondition_failed", format!("native custody: {error}"))
}
type AssetSources = std::collections::HashMap<
    String,
    (
        crate::journal::Artifact,
        String,
        stored::NativeByteRetentionRequest,
    ),
>;
fn rewrite_assets(
    value: &mut Value,
    schema: &Value,
    path: &str,
    op: stored::RunProductOp,
    index: u32,
    sources: &AssetSources,
    products: &mut Vec<stored::RunProduct>,
) -> Result<(), Error> {
    if value.is_null() {
        return Ok(());
    }
    // A present optional (`T | None`) is a `T`.
    let schema = crate::products::present(schema);
    // A returned tree (`{"input": "tree"}`) is an output like an asset: its manifest's bytes.
    if schema.get("asset").is_some() || schema["input"] == "tree" {
        let object = value
            .as_object_mut()
            .ok_or_else(|| Error::internal("custody_corrupt", "The run returned a file output that does not match the package's declared schema."))?;
        if let Some(reference) = object.get("asset_ref").and_then(Value::as_str) {
            let (artifact, mime, source) = sources.get(reference).ok_or_else(|| {
                Error::conflict("precondition_failed",
                    "executor did not provide native output binding for this asset",
                )
            })?;
            object.insert(
                "digest".into(),
                json!(format!("sha256:{}", artifact.sha256)),
            );
            products.push(stored::RunProduct {
                output: path.into(),
                op: op as i32,
                index,
                content: Some(stored::Ref {
                    digest: digest_bytes(&format!("sha256:{}", artifact.sha256))?,
                    length: artifact.length,
                }),
                media_type: mime.clone(),
                source: Some(source.clone()),
                ..Default::default()
            });
        } else {
            return Err(Error::internal("custody_corrupt", "The run returned a file output without a stored file reference."));
        }
    } else if let Some(fields) = schema.get("fields").and_then(Value::as_array) {
        let object = value
            .as_object_mut()
            .ok_or_else(|| Error::internal("custody_corrupt", "The run returned an object output that does not match the package's declared schema."))?;
        for field in fields {
            let name = field
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::internal("custody_corrupt", "The package's result schema is missing a field name."))?;
            if let Some(child) = object.get_mut(name) {
                let path = if path.is_empty() {
                    name.to_string()
                } else {
                    format!("{path}.{name}")
                };
                rewrite_assets(
                    child,
                    field
                        .get("type")
                        .ok_or_else(|| Error::internal("custody_corrupt", "The package's result schema is missing a field type."))?,
                    &path,
                    op,
                    index,
                    sources,
                    products,
                )?;
            }
        }
    } else if let Some(element) = schema.get("list") {
        let items = value
            .as_array_mut()
            .ok_or_else(|| Error::internal("custody_corrupt", "The run returned a list output that does not match the package's declared schema."))?;
        for (position, child) in items.iter_mut().enumerate() {
            if element.get("asset").is_some() {
                rewrite_assets(
                    child,
                    element,
                    path,
                    stored::RunProductOp::Append,
                    position.try_into().map_err(|_| {
                        Error::validation("out_of_range", "list output index is outside deployed protocol")
                    })?,
                    sources,
                    products,
                )?;
            } else {
                rewrite_assets(
                    child,
                    element,
                    &format!("{path}[{position}]"),
                    op,
                    index,
                    sources,
                    products,
                )?;
            }
        }
    }
    Ok(())
}
fn product_document(product: &stored::RunProduct) -> Result<Vec<u8>, Error> {
    canonical(
        &crate::products::document(product)
            .map_err(|_| Error::internal("custody_corrupt", "An output file reference is missing from the run's stored results."))?,
    )
}

fn output_entries(products: &[stored::RunProduct]) -> Result<Vec<Value>, Error> {
    let mut entries = std::collections::BTreeMap::new();
    for product in products {
        let document: Value = serde_json::from_slice(&product_document(product)?)
            .map_err(|_| Error::internal("internal", "product document is invalid"))?;
        let output_id = if product.op == stored::RunProductOp::Append as i32 {
            format!("{}[{}]", product.output, product.index)
        } else {
            product.output.clone()
        };
        let entry = if let Some(checkpoint) = &product.checkpoint {
            json!({"output_id": output_id, "checkpoint": checkpoint})
        } else { json!({
            "output_id":output_id,
            "digest":document["content"]["digest"],
            "length":document["content"]["length"],
            "mime_type":product.media_type,
            "native_tree":document["source"]["source"]
        }) };
        if entries.insert(output_id, entry).is_some() {
            return Err(Error::internal("custody_corrupt", "An output file path conflicts with another output in the same run."));
        }
    }
    Ok(entries.into_values().collect())
}

/// The outcome document's adjustment rows, as Engine kept them.
fn adjustments(rows: &Value) -> Vec<v1::Adjustment> {
    let rows: Vec<executor_api::Adjustment> = serde_json::from_value(rows.clone()).unwrap_or_default();
    rows.into_iter()
        .map(|row| v1::Adjustment {
            field: row.field,
            kind: row.kind.as_str().into(),
            requested: row.requested,
            applied: row.applied,
            reason: row.reason,
            source: row.source,
        })
        .collect()
}

fn spell(bytes: &[u8]) -> String {
    format!("sha256:{}", tensorfs::sha256::hex(bytes))
}

/// Canonical JSON bytes as the wire's raw JSON; none when empty or not JSON.
fn raw(bytes: Vec<u8>) -> Option<v1::Json> {
    String::from_utf8(bytes).ok().and_then(|text| v1::Json::parse(text).ok())
}

/// The current outcome carries a stable code and a plain detail separately.
fn reason(body: &Value) -> v1::Reason {
    let origin = match body["cause"]["origin"].as_u64() {
        Some(1) => "author",
        Some(2) => "runtime",
        Some(6) => "request",
        _ => "machine",
    };
    let mut reason = message_reason(
        body["error_code"].as_str().unwrap_or_default(),
        body["safe_message"].as_str().unwrap_or_default(),
        origin,
    );
    reason.detail = body["failure_detail"].as_str().unwrap_or_default().into();
    reason
}

fn message_reason(code: &str, message: &str, origin: &str) -> v1::Reason {
    if code.is_empty() {
        return v1::Reason {
            code: "failure_record_invalid".into(),
            message: "the recorded failure has no structured error code".into(),
            origin: "machine".into(),
            ..Default::default()
        };
    }
    v1::Reason {
        code: code.into(),
        message: message.into(),
        origin: origin.into(),
        ..Default::default()
    }
}

/// One revision's parts: (digest, length) each.
type Parts = Vec<(Vec<u8>, u64)>;

/// A reader's place in a run's log. It is read from its start, so a reattach numbers each output's
/// revisions and lists the outcome's outputs as the run made them.
#[derive(Default)]
pub(crate) struct Log {
    /// The last stored event read.
    after: u64,
    revisions: HashMap<(String, u32), u64>,
    products: Vec<v1::Product>,
    /// Each item's latest revision as parts (digest, length): a revision whose parts extend
    /// them appends.
    parts: HashMap<(String, u32), Parts>,
    /// How much of each text output's words it heard (bytes), and how many deltas (xs-209).
    heard: Heard,
    said: u64,
    /// The run's own id and the cursor (`execution::Cursor::observed`) its record was last read whole at.
    looked: Option<(String, u64)>,
}
impl Log {
    fn event(&mut self, event: stored::LogEvent) -> Option<v1::RunEvent> {
        let body: Value =
            serde_json::from_slice(&event.body_canonical_bytes).unwrap_or(Value::Null);
        let kind = match event.kind.as_str() {
            "state" | "running" => {
                let state = body["state"].as_str().unwrap_or("running").to_owned();
                v1::Event::State(v1::RunState {
                    starting_at_ms: body["starting_at_ms"].as_u64().unwrap_or_default(),
                    // Running from this event: its time counts from here.
                    started_at_ms: if state == "running" { event.at_ms } else { 0 },
                    state,
                    sequence: event.sequence,
                    attempt: event.attempt_ordinal as u32,
                    waiting: body["waiting_reason"].as_str().unwrap_or_default().into(),
                    place: body["place"].as_u64().map(|place| place as u32),
                    ..Default::default()
                })
            }
            "progress" => {
                let payload = &body["payload"];
                v1::Event::Progress(v1::Progress {
                    step_ms: payload["step_ms"].as_f64().unwrap_or(0.0),
                    step_steady_ms: payload["step_steady_ms"].as_f64().unwrap_or(0.0),
                    stage: payload["stage"].as_str().unwrap_or_default().into(),
                    fraction: payload["overall_fraction"].as_f64().unwrap_or(-1.0),
                    completed: payload["position"].as_u64().unwrap_or(0),
                    total: payload["total"].as_u64().unwrap_or(0),
                    unit: payload["unit"].as_str().unwrap_or_default().into(),
                    bytes_done: payload["bytes_done"].as_u64().unwrap_or(0),
                    bytes_total: payload["bytes_total"].as_u64().unwrap_or(0),
                    stage_fraction: payload["stage_fraction"].as_f64(),
                    preview: payload["preview"].as_u64().unwrap_or(0),
                    waiting_on: (payload["waiting_on"].as_array().into_iter().flatten())
                        .filter_map(|on| on.as_str().map(str::to_owned))
                        .collect(),
                })
            }
            "call" => v1::Event::Call(v1::Call {
                run: body["request"].as_str().unwrap_or_default().into(),
                index: body["index"].as_u64().unwrap_or_default() as u32,
                function: body["export"].as_str().unwrap_or_default().into(),
                label: body["label"].as_str().unwrap_or_default().into(),
                status: body["status"].as_str().unwrap_or_default().into(),
                called_at_ms: body["called_unix_ms"].as_i64().unwrap_or_default(),
                finished_at_ms: body["finished_unix_ms"].as_i64().unwrap_or_default(),
                measurements: match &body["measurements"] {
                    Value::Null => None,
                    measured => raw(crate::boundary_json::exact(measured)),
                },
                memoized: body["memoized"].as_bool().unwrap_or_default(),
                computation_digest: body["computation_digest"].as_str().unwrap_or_default().into(),
                unmemoized: body["unmemoized"].as_str().unwrap_or_default().into(),
                memo_basis: body["memo_basis"].as_str().unwrap_or_default().into(),
                reason: (!body["error_code"].as_str().unwrap_or_default().is_empty()
                    || matches!(
                        body["status"].as_str(),
                        Some("failed" | "canceled" | "refused")
                    ))
                .then(|| {
                    message_reason(
                        body["error_code"].as_str().unwrap_or_default(),
                        body["error"].as_str().unwrap_or_default(),
                        "runtime",
                    )
                }),
            }),
            "log" => match body.get("gpu") {
                Some(gpu) => v1::Event::Gpu(v1::GpuAllocation {
                    state: gpu["state"].as_str().unwrap_or_default().into(),
                    gpus: gpu["gpus"].as_array().into_iter().flatten().filter_map(|g| g.as_u64()).map(|g| g as u32).collect(),
                    width: gpu["width"].as_u64().unwrap_or_default() as u32,
                    behind: gpu["behind"].as_str().unwrap_or_default().into(),
                    left_ms: gpu["left_ms"].as_u64().unwrap_or_default(),
                }),
                None => v1::Event::Log(v1::LogLine {
                    level: body["level"].as_str().unwrap_or("info").into(),
                    text: body["text"].as_str().unwrap_or_default().into(),
                    code: body["code"].as_str().unwrap_or_default().into(),
                }),
            },
            "product" => {
                let product = event.product?;
                let list = product.op == stored::RunProductOp::Append as i32;
                let index = if list { product.index + 1 } else { 0 };
                let rev = self
                    .revisions
                    .entry((product.output.clone(), index))
                    .or_default();
                *rev += 1;
                let (length, digest) = product.content.as_ref()
                    .map(|content| (content.length, spell(&content.digest)))
                    .unwrap_or_default();
                let parts: Parts = product
                    .parts
                    .iter()
                    .filter_map(|p| p.content.as_ref().map(|c| (c.digest.clone(), c.length)))
                    .collect();
                let previous = self
                    .parts
                    .insert((product.output.clone(), index), parts.clone());
                let appended_from = previous
                    .filter(|before| {
                        !before.is_empty()
                            && before.len() <= parts.len()
                            && parts.starts_with(before)
                    })
                    .map(|before| before.iter().map(|(_, length)| length).sum());
                let converted = v1::Product {
                    output: product.output,
                    checkpoint: product.checkpoint,
                    index,
                    rev: *rev,
                    length,
                    digest,
                    media_type: product.media_type,
                    label: product.label,
                    duration_us: product.parts.iter().map(|p| p.duration_us).sum(),
                    appended_from,
                };
                self.products.retain(|p| {
                    (p.output.as_str(), p.index) != (converted.output.as_str(), converted.index)
                });
                self.products.push(converted.clone());
                v1::Event::Product(converted)
            }
            "outcome" => {
                let outcome = event.outcome?;
                let body: Value =
                    serde_json::from_slice(&outcome.outcome_canonical_bytes).unwrap_or(Value::Null);
                let status = match body["status"].as_u64() {
                    Some(1) => "succeeded",
                    Some(4) => "canceled",
                    _ => "failed",
                };
                let result = body["result"]["inline_result"]
                    .as_str()
                    .and_then(|encoded| STANDARD.decode(encoded).ok())
                    .and_then(raw);
                v1::Event::Outcome(v1::Outcome {
                    status: status.into(),
                    reason: (status != "succeeded").then(|| reason(&body)),
                    result,
                    outputs: self.products.clone(),
                    adjustments: adjustments(&body["adjustments"]),
                    // `Runs::read` adds the measurements, the execution time and the memo.
                    ..Default::default()
                })
            }
            _ => return None,
        };
        Some(v1::RunEvent {
            sequence: event.sequence,
            at_ms: event.at_ms as i64,
            event: kind,
        })
    }
}

impl Runs {
    /// The next events of `actor`'s run `id` after those `log` has read (`api::machine`), waiting
    /// up to 30 s for one. Its outcome ends it.
    pub(crate) fn read(&self, actor: VerifiedActor, id: &str, log: &mut Log) -> Result<Vec<v1::RunEvent>, Error> {
        let (page, own) = self.log_page(actor, id, log)?;
        let mut events = vec![];
        for event in page.events {
            log.after = log.after.max(event.sequence);
            let Some(mut event) = log.event(event) else { continue };
            if let v1::Event::Outcome(outcome) = &mut event.event {
                let record = self.record(actor, id)?;
                if let Some(reason) = &mut outcome.reason {
                    let failure = record.failure.as_deref().and_then(|failure| crate::journal::Failure::decode(failure).ok());
                    let before = record.needs.filter(|account| account.refused).map(|account| account.needs);
                    reason.needs_bytes = before.or(failure.map(|failure| failure.needs_bytes)).unwrap_or(0);
                }
                // All that is stored, whatever this follower was sent.
                outcome.outputs = self.child_outcome(&record.id)?.outputs;
                let measured = self.service.engine.measurements(&record.id).map_err(problem)?;
                outcome.gpu_width = (record.width > 0).then_some(record.width).or_else(|| {
                    let v: Value = serde_json::from_slice(measured.as_deref()?).ok()?;
                    v.pointer("/execution/degree").and_then(Value::as_u64)
                        .or_else(|| v.pointer("/execution/ranks").and_then(Value::as_array).map(|r| r.len() as u64))
                        .filter(|&w| w > 0)
                        .and_then(|w| u32::try_from(w).ok())
                });
                outcome.measurements = measured.and_then(raw);
                outcome.priority = Some(record.invocation.priority());
                // Its own time running its callable, every attempt summed (0: unknown).
                outcome.execution_ms = record.executed_ms;
                outcome.waited_ms = self.service.engine.waited(&record).map_err(problem)?;
                let memo = record.memo;
                (outcome.computation_digest, outcome.memoized, outcome.unmemoized, outcome.memo_basis) =
                    (memo.computation, memo.memoized, memo.unmemoized, memo.basis);
            }
            events.push(event);
        }
        log.after = log.after.max(page.next_after);
        // The words its text outputs made since this follower last heard (xs-209), from memory, ahead of its outcome.
        let mut said = vec![];
        for News { of: (output, index, kind), at, words, ended } in self.service.engine.texts_after(&own, &mut log.heard) {
            let delta = v1::OutputTextDelta { ended, ..v1::OutputTextDelta::new(&output, index, words, log.said).with_byte_offset(at) };
            log.said += 1;
            let event = match kind {
                Said::Answer => v1::Event::OutputTextDelta(delta),
                Said::Thinking => v1::Event::ReasoningTextDelta(delta.reasoning()),
            };
            said.push(v1::RunEvent { sequence: 0, at_ms: now_ms() as i64, event });
        }
        let at = events.iter().position(|event| matches!(event.event, v1::Event::Outcome(_))).unwrap_or(events.len());
        events.splice(at..at, said);
        Ok(events)
    }
}

fn sniff_part_media_type(part: &crate::ephemeral::Part, length: u64) -> String {
    let n = usize::try_from(length.min(64)).unwrap_or(64);
    if n == 0 {
        return "application/octet-stream".into();
    }
    let mut head = vec![0u8; n];
    if part.read_exact_at(&mut head, 0).is_err() {
        return "application/octet-stream".into();
    }
    sniff_magic_media_type(&head).to_owned()
}

fn sniff_magic_media_type(head: &[u8]) -> &'static str {
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if head.starts_with(&[0xff, 0xd8, 0xff]) {
        "image/jpeg"
    } else if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        "image/webp"
    } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        "image/gif"
    } else if head.len() >= 12 && &head[4..8] == b"ftyp" {
        if &head[8..12] == b"avif" || &head[8..12] == b"avis" {
            "image/avif"
        } else {
            "video/mp4"
        }
    } else if head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        "video/webm"
    } else if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE" {
        "audio/wav"
    } else if head.starts_with(b"fLaC") {
        "audio/flac"
    } else if head.starts_with(b"OggS") {
        "audio/ogg"
    } else if head.starts_with(b"ID3")
        || (head.len() >= 2 && head[0] == 0xff && (head[1] & 0xe0) == 0xe0)
    {
        "audio/mpeg"
    } else if head.starts_with(b"P6") {
        "image/x-portable-pixmap"
    } else {
        "application/octet-stream"
    }
}

fn parse_artifact_hex(raw: &str) -> Result<String, Error> {
    let trimmed = raw.trim();
    let rest = trimmed.strip_prefix("artifact:").unwrap_or(trimmed);
    let Some(hex) = rest.strip_prefix("sha256:") else {
        return Err(Error::validation(
            "invalid_artifact_ref",
            "an artifact is named by artifact:sha256:<64 lowercase hex> or sha256:<64 lowercase hex>",
        ));
    };
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(Error::validation(
            "invalid_artifact_ref",
            "an artifact digest must be 64 lowercase hex characters",
        ));
    }
    Ok(hex.to_owned())
}

#[cfg(test)]
pub(super) mod lease_tests {
    use super::*;

    #[test]
    fn parse_artifact_hex_accepts_canonical_and_raw_digests_only() {
        let hex = "0123456789abcdef".repeat(4);
        assert_eq!(parse_artifact_hex(&format!("artifact:sha256:{hex}")).unwrap(), hex);
        assert_eq!(parse_artifact_hex(&format!("sha256:{hex}")).unwrap(), hex);
        assert!(parse_artifact_hex(&format!("artifact:sha256:{}", hex.to_uppercase())).is_err());
        assert!(parse_artifact_hex("artifact:sha256:deadbeef").is_err());
        assert!(parse_artifact_hex("run:123/image").is_err());
    }

    pub(in crate::runs) fn test_runs_and_pool(dir: &std::path::Path) -> (Runs, Arc<crate::gpu_service::Pool>) {
        let (engine_dir, gens_dir) = (dir.join("engine"), dir.join("gens"));
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&gens_dir).unwrap();
        let store = crate::storage::open(&dir.join("store")).unwrap();
        let origin = crate::origin::Machine::new(store.clone(), None).unwrap();
        let service = crate::service::Service::open(&engine_dir, &gens_dir, 1, store.clone()).unwrap();
        let cfg: crate::gpu_service::GpuConfig = serde_json::from_value(json!({
            "devices": "0,1", "environment": { "PATH": std::env::join_paths([dir.join("first"), dir.join("second")]).unwrap().to_str() },
        }))
        .unwrap();
        let pool = crate::gpu_service::Pool::new(&dir.join("pool"), cfg, store).unwrap();
        let runs = Runs {
            objects: Arc::new(crate::objects::Objects::new(service.engine.clone())),
            publisher: crate::published::Publisher::new(origin),
            service,
            own_hub: None,
            contexts: Default::default(),
            projection: Default::default(),
            wasm_memo: Default::default(),
            need_fetches: Default::default(),
        };
        (runs, pool)
    }

    fn empty_completed() -> crate::journal::Outcome {
        crate::journal::Outcome::Completed(crate::journal::ResultRecord {
            value: json!({}),
            artifacts: vec![],
            asset_bindings: vec![],
            adjustments: vec![],
        })
    }

    pub(in crate::runs) fn accept_claimed(runs: &Runs, actor_str: &str, req_id: &str, n: u64, parent_root: &str, width: u32) -> Execution {
        let digest = format!("sha256:{n:064x}");
        let (exec, _) = runs
            .service
            .engine
            .accept_runs(
                actor_str,
                vec![crate::journal::Accepting {
                    id: req_id,
                    digest: &digest,
                    invocation: crate::journal::Invocation {
                        package: "_/ltx-2.5".into(),
                        entrypoint: "generate".into(),
                        parent: parent_root.into(),
                        root: parent_root.into(),
                        ..Default::default()
                    },
                    objects: &[],
                    spec: b"{}",
                }],
                false,
            )
            .unwrap()
            .into_iter()
            .next()
            .unwrap()
            .unwrap();
        assert!(runs.service.engine.with_journal(|j| j.claim(&exec.id, width)).unwrap());
        exec
    }

    fn image(output: &str) -> Vec<u8> {
        crate::products::encode(&stored::RunProduct {
            output: output.into(),
            op: stored::RunProductOp::Set as i32,
            content: Some(stored::Ref { digest: vec![7; 32], length: 3 }),
            media_type: "image/png".into(),
            ..Default::default()
        })
    }

    /// The machine loses its power, and with it the end of a run's history, which its follower has read. The follower still gets all that
    /// comes after, the run's end too: its number is past every one the follower may have read (`REOPENED`).
    #[tokio::test]
    async fn a_follower_goes_on_where_its_place_is_gone() {
        let dir = tempfile::tempdir().unwrap();
        let actor = VerifiedActor { public_key: [0x44u8; 32], owner: true, owns_machine: true };
        let (runs, pool) = test_runs_and_pool(dir.path());
        let engine = runs.service.engine.clone();
        let journal = engine.root.join("executions.sqlite3");
        let run = accept_claimed(&runs, &actor_id(actor), "req-place", 1, "", 0).id;
        let write = |output: &str| engine.append_product(&run, |_| Ok(Some(image(output)))).unwrap();
        engine.with_journal(|journal| journal.register_process(&run, platform::process::Birth::own()?)).unwrap();
        engine.with_journal(|journal| journal.running(&run, None)).unwrap();
        let kept = write("kept");
        let on_disk = dir.path().join("on-disk.sqlite3");
        rusqlite::Connection::open(&journal).unwrap().execute("VACUUM INTO ?1", [on_disk.to_str().unwrap()]).unwrap();
        write("lost");
        let lost = write("lost too");
        drop((engine, runs, pool));
        for file in ["-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{file}", journal.display()));
        }
        std::fs::rename(on_disk, &journal).unwrap();

        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        runs.service.engine.reconcile().unwrap();
        for (place, unread) in [(0, vec!["kept"]), (kept, vec![]), (lost, vec![])] {
            let mut events = crate::api::machine_runs::follow(runs.clone(), actor, "req-place".into(), place, None).await.unwrap();
            let (mut outputs, mut end) = (vec![], None);
            while let Some(event) = events.recv().await {
                match event.unwrap().event {
                    v1::Event::Product(product) => outputs.push(product.output),
                    v1::Event::Outcome(outcome) => end = Some(outcome.outputs.into_iter().map(|output| output.output).collect::<Vec<_>>()),
                    _ => {}
                }
            }
            assert_eq!((outputs, end), (unread.into_iter().map(str::to_owned).collect(), Some(vec!["kept".to_owned()])), "after {place}");
        }
    }

    /// A run starts, makes an output and says a line while a page of its history is being read, between its outputs and its lines.
    #[test]
    fn what_a_run_writes_while_its_history_is_read_reaches_its_follower() {
        let dir = tempfile::tempdir().unwrap();
        let (runs, pool) = test_runs_and_pool(dir.path());
        let engine = &runs.service.engine;
        let actor = VerifiedActor { public_key: [0x33u8; 32], owner: true, owns_machine: true };
        let run = accept_claimed(&runs, &actor_id(actor), "req-image", 1, "", 0).id;
        engine.with_journal(|journal| journal.register_process(&run, platform::process::Birth::own()?)).unwrap();
        let written = run.clone();
        engine.as_it_reads("run_logs", move |journal| {
            journal.running(&written, None)?;
            journal.append_product(&written, None, &image("image"))?;
            journal.append_log(&written, None, 0, br#"{"level":"info","text":"returned"}"#).map(drop)
        });

        let (mut log, mut told) = (Log::default(), vec![]);
        while !told.iter().any(|event| matches!(event, v1::Event::Log(line) if line.text == "returned")) {
            told.extend(runs.read(actor, "req-image", &mut log).unwrap().into_iter().map(|event| event.event));
        }
        let place = |what: &dyn Fn(&v1::Event) -> bool| told.iter().position(what);
        let running = place(&|event| matches!(event, v1::Event::State(state) if state.state == "running"));
        let output = place(&|event| matches!(event, v1::Event::Product(product) if product.output == "image"));
        assert!(running.is_some() && running < output, "{told:?}");
        let left = engine.get(&run).unwrap().starting_at_ms;
        let says = |events: &[v1::Event]| events.iter().find_map(|event| match event { v1::Event::State(state) if state.state == "running" => Some(state.starting_at_ms), _ => None });
        assert_eq!((left > 0, says(&told)), (true, Some(left)));
        // How it ended names every output, also to a follower who never got it.
        let mut without = Log { after: log.after, ..Default::default() };
        engine.finish(&run, empty_completed()).unwrap();
        for log in [&mut log, &mut without] {
            let ended = runs.read(actor, "req-image", log).unwrap();
            assert!(matches!(&ended.last().unwrap().event, v1::Event::Outcome(outcome) if outcome.outputs.len() == 1), "{ended:?}");
        }
        let ended: Vec<_> = runs.read(actor, "req-image", &mut Log::default()).unwrap().into_iter().map(|event| event.event).collect();
        assert_eq!(says(&ended), Some(left), "told of only once it has ended");
        pool.stop().unwrap();
    }

    /// cl-1707: a line of a run's log is written a moment after it's asked for. What the run said of itself meanwhile, a step or that it's
    /// paused, still reaches who follows it, and is the last they hear.
    #[test]
    fn a_line_written_later_hides_nothing_a_run_said_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let (runs, pool) = test_runs_and_pool(dir.path());
        let engine = &runs.service.engine;
        let actor = VerifiedActor { public_key: [0x55u8; 32], owner: true, owns_machine: true };
        let run = accept_claimed(&runs, &actor_id(actor), "req-lines", 1, "", 0).id;
        engine.with_journal(|journal| journal.register_process(&run, platform::process::Birth::own()?)).unwrap();
        engine.with_journal(|journal| journal.running(&run, None)).unwrap();
        engine.mark_owned_for_test(&run, true);
        let _later = engine.writes_nothing_itself();
        let step = |position: u64| engine.observe_progress(&run, position, json!({"stage": "denoising", "step_ms": 900.0, "position": position, "total": 8}).to_string()).unwrap();
        let line = |text: &str| { engine.append_log(&run, "info", text).unwrap(); };
        let mut log = Log::default();
        // The line is written as the follower reads: after all that the run has said by then.
        let mut hears = |text: &str| {
            let after = log.after;
            let events = runs.read(actor, "req-lines", &mut log).unwrap();
            assert!(events.iter().any(|event| matches!(&event.event, v1::Event::Log(line) if line.text == text)), "{text}: {events:?}");
            assert!(events.iter().map(|event| event.sequence).try_fold(after, |last, next| (next > last).then_some(next)).is_some(), "after {after}: {events:?}");
            let last = events.iter().rev().find_map(|event| match &event.event { v1::Event::Progress(p) => Some((p.stage.clone(), p.completed)), _ => None });
            let anew = runs.read(actor, "req-lines", &mut Log::default()).unwrap();
            assert!(matches!(&anew.last().unwrap().event, v1::Event::Progress(p) if last == Some((p.stage.clone(), p.completed))), "{last:?}, to a new follower {anew:?}");
            last.unwrap()
        };
        let denoising = |position| ("denoising".to_owned(), position);
        step(2);
        line("before a step");
        step(3);
        assert_eq!(hears("before a step"), denoising(3));
        step(4);
        line("after a step");
        assert_eq!(hears("after a step"), denoising(4));
        line("before the pause");
        engine.observe_pause(&run, true).unwrap();
        assert_eq!(hears("before the pause"), ("paused".to_owned(), 4));
        line("during the pause");
        line("and another");
        assert_eq!(hears("and another"), ("paused".to_owned(), 4));
        engine.observe_pause(&run, false).unwrap();
        line("going on");
        assert_eq!(hears("going on"), denoising(4));
        step(5);
        line("after that");
        assert_eq!(hears("after that"), denoising(5));
        // Its record changes too before the follower has read what it said (cr-634), at a step and in a pause.
        step(6);
        engine.set_width(&run, 3).unwrap();
        line("after its record changed");
        assert_eq!(hears("after its record changed"), denoising(6));
        engine.observe_pause(&run, true).unwrap();
        engine.set_width(&run, 1).unwrap();
        line("after it changed in a pause");
        assert_eq!(hears("after it changed in a pause"), ("paused".to_owned(), 6));
        engine.observe_pause(&run, false).unwrap();
        line("going on again");
        assert_eq!(hears("going on again"), denoising(6));
        // What ends it comes after all of that.
        engine.finish(&run, empty_completed()).unwrap();
        let ended = runs.read(actor, "req-lines", &mut log).unwrap();
        assert!(matches!(&ended.last().unwrap().event, v1::Event::Outcome(_)), "{ended:?}");
        pool.stop().unwrap();
    }

    /// cl-1707: a run downloads, can't be taken up for a while (its project's folder is gone), and goes on in an engine that starts anew. Its
    /// follower hears each time what it says next: that's counted after all they have read.
    #[test]
    fn a_run_that_prepares_again_is_heard_from_its_first_word() {
        let dir = tempfile::tempdir().unwrap();
        let actor = VerifiedActor { public_key: [0x66u8; 32], owner: true, owns_machine: true };
        let says = |runs: &Runs, run: &str, bytes: u64| {
            runs.service.engine.mark_owned_for_test(run, true);
            runs.service.engine.observe_progress_detail(run, json!({"stage": "downloading", "step_ms": 0.0, "bytes_done": bytes, "bytes_total": 100}).to_string()).unwrap();
        };
        let hears = |runs: &Runs, log: &mut Log| {
            let events = runs.read(actor, "req-prepares", log).unwrap();
            events.into_iter().rev().find_map(|event| match event.event { v1::Event::Progress(p) => Some(p.bytes_done), _ => None })
        };
        let (runs, pool) = test_runs_and_pool(dir.path());
        let accepting = crate::journal::Accepting { id: "req-prepares", digest: &format!("sha256:{:064x}", 1), invocation: crate::journal::Invocation { package: "_/ltx-2.5".into(), entrypoint: "generate".into(), ..Default::default() }, objects: &[], spec: b"{}" };
        let run = runs.service.engine.accept_runs(&actor_id(actor), vec![accepting], false).unwrap().remove(0).unwrap().0.id;
        let mut log = Log::default();
        (1..=57).for_each(|bytes| says(&runs, &run, bytes));
        assert_eq!(hears(&runs, &mut log), Some(57));
        runs.service.engine.leave(&run);
        says(&runs, &run, 58);
        assert_eq!(hears(&runs, &mut log), Some(58));
        pool.stop().unwrap();
        drop((runs, pool));

        let (runs, pool) = test_runs_and_pool(dir.path());
        says(&runs, &run, 3);
        assert_eq!(hears(&runs, &mut Log { after: log.after, ..Default::default() }), Some(3));
        pool.stop().unwrap();
    }

    #[test]
    fn record_gpu_grant_roundtrips_through_runs_read_and_updates_root_width() {
        let dir = tempfile::tempdir().unwrap();
        let (runs, pool) = test_runs_and_pool(dir.path());
        let actor = VerifiedActor { public_key: [0x11u8; 32], owner: true, owns_machine: true };
        let actor_str = actor_id(actor);

        // 1. Child GPU grant (1 GPU on a 2-GPU pool) updates root width and streams Event::Gpu + Outcome.gpu_width.
        let root = accept_claimed(&runs, &actor_str, "req-orch", 1, "", 0);
        let child = accept_claimed(&runs, &actor_str, "req-child", 2, &root.id, 1);
        pool.record_gpu_grant_ordinals(&runs.service.engine, &child.id, &[0], 1);
        assert_eq!(runs.service.engine.get(&root.id).unwrap().width, 1);
        assert_eq!(runs.service.engine.get(&child.id).unwrap().width, 1);

        let mut log = Log::default();
        let live_events = runs.read(actor, "req-orch", &mut log).unwrap();
        let gpu_ev = live_events.iter().find_map(|e| match &e.event {
            v1::Event::Gpu(gpu) => Some(gpu),
            _ => None,
        }).expect("live Runs::read must emit Event::Gpu grant");
        assert_eq!((gpu_ev.state.as_str(), gpu_ev.gpus.as_slice(), gpu_ev.width), ("grant", &[0u32][..], 1));

        runs.service.engine.finish(&root.id, empty_completed()).unwrap();
        let settled = runs.read(actor, "req-orch", &mut log).unwrap();
        let outcome = settled.iter().find_map(|e| match &e.event {
            v1::Event::Outcome(o) => Some(o),
            _ => None,
        }).expect("settled Runs::read must emit Event::Outcome");
        assert_eq!(outcome.gpu_width, Some(1));

        // 2. Direct 2-GPU gang grant streams gpus=[0, 1], width=2 and Outcome.gpu_width=Some(2).
        let gang = accept_claimed(&runs, &actor_str, "req-gang2", 3, "", 2);
        pool.record_gpu_grant_ordinals(&runs.service.engine, &gang.id, &[0, 1], 2);
        runs.service.engine.finish(&gang.id, empty_completed()).unwrap();
        let events = runs.read(actor, "req-gang2", &mut Log::default()).unwrap();
        let gang_gpu = events.iter().find_map(|e| match &e.event {
            v1::Event::Gpu(gpu) => Some(gpu),
            _ => None,
        }).expect("gang must emit Event::Gpu grant");
        assert_eq!((gang_gpu.state.as_str(), gang_gpu.gpus.as_slice(), gang_gpu.width), ("grant", &[0u32, 1][..], 2));
        let gang_out = events.iter().find_map(|e| match &e.event {
            v1::Event::Outcome(o) => Some(o),
            _ => None,
        }).expect("gang must emit Event::Outcome");
        assert_eq!(gang_out.gpu_width, Some(2));

        pool.stop().unwrap();
    }

    /// A run's end says how long it only waited for its calls, as its log has them.
    #[test]
    fn an_outcome_says_how_long_its_run_only_waited() {
        let dir = tempfile::tempdir().unwrap();
        let (runs, pool) = test_runs_and_pool(dir.path());
        let engine = &runs.service.engine;
        let actor = VerifiedActor { public_key: [0x55u8; 32], owner: true, owns_machine: true };
        let run = accept_claimed(&runs, &actor_id(actor), "req-waits", 1, "", 0).id;
        engine.with_journal(|journal| journal.register_process(&run, platform::process::Birth::own()?)).unwrap();
        engine.with_journal(|journal| journal.running(&run, None)).unwrap();
        let began = engine.get(&run).unwrap().started_at_ms;
        let call = serde_json::json!({"request": "req-waits/0", "parent": "req-waits", "called_unix_ms": began, "started_unix_ms": began + 20, "finished_unix_ms": began + 21});
        engine.append_call(&run, "1", call.to_string().as_bytes()).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(25));
        engine.finish(&run, empty_completed()).unwrap();
        let events = runs.read(actor, "req-waits", &mut Log::default()).unwrap();
        let v1::Event::Outcome(outcome) = &events.last().unwrap().event else { panic!("{events:?}") };
        assert!(outcome.waited_ms == 20 && outcome.execution_ms > 20, "{outcome:?}");
        pool.stop().unwrap();
    }

    #[test]
    fn runs_read_outcome_gpu_width_falls_back_to_measurements_and_omits_cpu() {
        let dir = tempfile::tempdir().unwrap();
        let (runs, pool) = test_runs_and_pool(dir.path());
        let actor = VerifiedActor { public_key: [0x22u8; 32], owner: true, owns_machine: true };
        let actor_str = actor_id(actor);

        let settle_outcome = |req_id: &str, n: u64, width: u32, measured: Option<&[u8]>| -> Option<u32> {
            let exec = accept_claimed(&runs, &actor_str, req_id, n, "", width);
            if let Some(bytes) = measured {
                runs.service.engine.with_journal(|j| j.record_measurements(&exec.id, bytes)).unwrap();
            }
            runs.service.engine.finish(&exec.id, empty_completed()).unwrap();
            let events = runs.read(actor, req_id, &mut Log::default()).unwrap();
            events.into_iter().find_map(|e| match e.event {
                v1::Event::Outcome(o) => Some(o.gpu_width),
                _ => None,
            }).expect("outcome event")
        };

        assert_eq!(settle_outcome("req-w1", 10, 1, None), Some(1));
        assert_eq!(settle_outcome("req-deg", 11, 0, Some(br#"{"execution":{"degree":2}}"#)), Some(2));
        assert_eq!(settle_outcome("req-ranks", 12, 0, Some(br#"{"execution":{"ranks":[{"gpu":0},{"gpu":1}]}}"#)), Some(2));
        assert_eq!(settle_outcome("req-cpu", 13, 0, None), None);

        pool.stop().unwrap();
    }
}
