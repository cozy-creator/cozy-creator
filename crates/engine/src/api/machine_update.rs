//! `Run kind: update` (G/API.md, D2): updates the machine's native `cozy` binary (`engine`),
//! Strassen runtime binaries/bundle (`strassen`), source build (`source`), or settings
//! (`gpu_memory_limit`, `mode`). The update stages and verifies the target, holds new runs behind
//! it and waits for the runs in flight to end (naming them; a halted one is its user's to cancel),
//! activates in place (or restarts the service and commits once the new service proves readiness,
//! or rolls back). Its log is the update's state history, so a client that lost the stream across
//! the restart follows its events again after its cursor and reads the outcome.
use super::{auth::VerifiedActor, v1, MachineIdentity};
use crate::runs::{actor_id, Runs};
use crate::machine::update::{Choice, Request, Status as Update, Updates, BINARY};
use api::error::Error;
use std::{collections::BTreeMap, sync::Arc};
use futures_util::Stream;

/// Whether run `id` is an update this machine holds or reserved.
pub(crate) fn owns(
    identity: &MachineIdentity,
    runs: &Runs,
    actor: VerifiedActor,
    id: &str,
) -> Result<bool, Error> {
    let actor = actor_id(actor);
    if runs.service.engine.sealed_vault().is_some_and(|v| {
        crate::sealed_vault::current_scope()
            .is_none_or(|scope| !v.is_scope_accessible(&scope, &actor))
    }) {
        return Ok(identity.updates.update(id).is_some());
    }
    // Another signer's machine-wide update never shadows this actor's own run.
    match runs.service.engine.get_public(Some(&actor), id) {
        Ok(_) => return Ok(false),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => return Err(Error::internal("journal_unreadable", error.to_string())),
    }
    let reserved = (runs.service.engine)
        .read_journal(|journal| journal.update_run_reserved(&actor, id))
        .map_err(|error| Error::internal("journal_unreadable", error.to_string()))?;
    Ok(reserved || identity.updates.update(id).is_some())
}

/// An update's payload: each component a release version/tag the machine fetches, or (with its input
/// file) a dev build the caller staged.
#[derive(serde::Deserialize)]
struct Cohort {
    source: Option<v1::DevTarget>,
    /// The `cozy` binary, Engine: a release version, or the `engine` input's dev binary.
    engine: Option<String>,
    /// Strassen sidecars: the `strassen` input's staged binary or `.tar.gz`/`.zip` bundle.
    strassen: Option<String>,
    /// The `cozy` release the caller installed at the machine's launch path (`cozy update`).
    cozy: Option<String>,
    /// The most memory each GPU offers, in bytes; 0 lifts it (`--gpu-memory-limit`).
    gpu_memory_limit: Option<u64>,
    /// Categorical sharing policy, applied by the same drain/restart as other machine settings.
    mode: Option<api::config::MachineMode>,
    /// A person chose these versions (`Request::by_hand`).
    #[serde(default)]
    by_hand: bool,
    #[serde(flatten)]
    unknown: BTreeMap<String, serde_json::Value>,
}

impl Cohort {
    fn brings_a_build(&self) -> bool {
        self.source.is_some() || self.engine.is_some() || self.strassen.is_some() || self.cozy.is_some()
    }

    fn validate_source(&self, inputs: &[v1::InputFile], owns: bool, supported: bool) -> Result<(), Error> {
        if !owns || !supported {
            return Err(Error::forbidden("dev_build_only", "only the owner can compile source on a machine running a development engine"));
        }
        if !matches!(inputs, [file] if file.field == "source" && file.length > 0 && file.length <= v1::DEV_SOURCE_LIMIT)
            || self.engine.is_some() || self.strassen.is_some() || self.mode.is_some()
            || self.gpu_memory_limit.is_some() || self.cozy.is_some()
        {
            return Err(Error::validation("invalid_source", "a source update needs one source ZIP and no other components or settings"));
        }
        Ok(())
    }
}

static SUBMITTING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Submits update `request` (whether it is new, and its state), or answers the one its id
/// names.
pub(crate) async fn submit(
    identity: Arc<MachineIdentity>,
    runs: Arc<Runs>,
    actor: VerifiedActor,
    request: v1::RunRequest,
) -> Result<(bool, v1::RunState), Error> {
    let updates = identity.updates.clone();
    let id = request.id.clone();
    // SQLite serializes this ID's ownership with ordinary acceptance and cancellation.
    let owns = identity.authority.keys.owns(&actor.public_key);
    let owner = actor_id(actor);
    let stopped = |_| Error::internal("machine_operation_stopped", "machine operation stopped");
    let (reserving, reserved) = (runs.clone(), id.clone());
    let vault_scope = crate::sealed_vault::current_scope();
    let can_reserve = match reserving.service.engine.sealed_vault() {
        None => true,
        Some(v) => vault_scope
            .as_deref()
            .is_some_and(|scope| v.is_scope_accessible(scope, &owner)),
    };
    if can_reserve {
        let reserve_scope = vault_scope.clone();
        tokio::task::spawn_blocking(move || {
            crate::sealed_vault::within_optional_scope(reserve_scope, || {
                reserving
                    .service
                    .engine
                    .with_journal(|journal| journal.reserve_update_run(&owner, &reserved))
            })
        })
        .await
        .map_err(stopped)?
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::AlreadyExists => Error::conflict("run_id_conflict", error.to_string()),
            _ => Error::internal("journal_unreadable", error.to_string()),
        })?;
    }
    tokio::task::spawn_blocking(move || {
        crate::sealed_vault::within_optional_scope(vault_scope, || {
            // One submission at a time, its check and its staging together: a client resending
            // an update it lost attaches to the first, even while that one is still staging
            // and after its own client has gone.
            let _one = SUBMITTING.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(update) = updates.update(&id) {
                return Ok((false, state(&id, &update)));
            }
            // A machine still starting queues it, as an update in progress does: never refused.
            // Readiness is checked atomically inside `Updates::request` (after staging I/O) so a
            // submission that begins before `prove_readiness` finishes can never stall in `queued.json`.
            stage(&updates, &runs, actor, owns, &id, request.spec, &identity.gpus)?;
            let update = updates.update(&id).ok_or_else(|| Error::internal("update_unrecorded", "the update was not recorded"))?;
            Ok((true, state(&id, &update)))
        })
    })
    .await
    .map_err(stopped)?
}

/// Update `id`'s log after `after`, its state first, until it ends.
pub(crate) async fn events(
    identity: Arc<MachineIdentity>,
    id: String,
    after: u64,
) -> Result<impl Stream<Item = Result<v1::RunEvent, Error>>, Error> {
    // Held only while it reads: a restart waits until nothing holds the machine, and this follows that restart.
    let updates = Arc::downgrade(&identity.updates);
    let absent = || Error::not_found("run_not_found", "this machine has no such run");
    let first = identity.updates.update(&id).ok_or_else(absent)?;
    let (sender, receiver) = tokio::sync::mpsc::channel(16);
    let _ = sender.try_send(Ok(event(0, 0, v1::Event::State(state(&id, &first)))));
    let mut written = identity.updates.written();
    drop(identity);
    tokio::spawn(async move {
        let mut sent = after;
        loop {
            let Some(updates) = updates.upgrade() else {
                let _ = sender.send(Err(super::machine_stopped())).await;
                return;
            };
            let update = updates.update(&id);
            drop(updates);
            let Some(update) = update else {
                let _ = sender.send(Err(absent())).await;
                return;
            };
            for (index, step) in update.history.iter().enumerate().skip(sent as usize) {
                if sender.send(Ok(event(index as u64 + 1, step.at_ms, step_event(&update, step)))).await.is_err() {
                    return;
                }
            }
            sent = sent.max(update.history.len() as u64);
            if update.terminal() {
                return;
            }
            if let Some(error) = observation_error(&update) {
                let _ = sender.send(Err(error)).await;
                return;
            }
            tokio::select! {
                _ = sender.closed() => return,
                // An error: the machine stopped, which the next look says.
                _ = written.changed() => {}
            }
        }
    });
    Ok(super::http::received(receiver))
}

fn check_unknown_fields(cohort: &Cohort) -> Result<(), Error> {
    // An instruction this machine cannot carry out fails with 426 Upgrade Required; ignored, it
    // would succeed unapplied.
    if let Some(name) = cohort.unknown.keys().next() {
        let version = ::api::VERSION;
        return Err(Error::validation(
            "machine_too_old",
            format!(
                "cozy {version} cannot carry out an update's {name:?}: move this machine's cozy first (`cozy machine update <machine>`), then ask again"
            ),
        )
        .with_status(Some(426)));
    }
    Ok(())
}

fn stage(
    updates: &Arc<Updates>,
    runs: &Runs,
    actor: VerifiedActor,
    owns: bool,
    id: &str,
    spec: v1::RunSpec,
    gpus: &[crate::machine::receipt::Gpu],
) -> Result<(), Error> {
    let payload = spec.payload.as_ref().map_or("{}", |payload| payload.get());
    let cohort: Cohort = serde_json::from_str(payload).map_err(|e| {
        Error::validation("invalid_payload", format!("an update payload is a JSON object: {e}"))
    })?;
    check_unknown_fields(&cohort)?;
    // Every machine update (any version, runtime, settings, or staged file) is owner-only.
    if !owns {
        return Err(Error::forbidden(
            "update_owner_only",
            "only this machine's owner may update it",
        ));
    }
    if updates.fixed() && (cohort.brings_a_build() || !spec.inputs.is_empty()) {
        return Err(Error::forbidden("fixed_build", crate::machine::update::FIXED_BUILD));
    }
    if cohort.source.is_some() {
        cohort.validate_source(&spec.inputs, owns, updates.accepts_source())?;
    }
    // The file an input binds to `member`, staged as `file` and held to its digest.
    let held = |member: &str, file: &str, allow_dev_sidecar: bool| -> Result<Option<Choice>, Error> {
        let Some(input) = spec.inputs.iter().find(|i| i.field == member) else {
            return Ok(None);
        };
        let sha256 = input
            .digest
            .strip_prefix("sha256:")
            .filter(|h| h.len() == 64)
            .ok_or_else(|| Error::validation("invalid_digest", "an input digest is sha256:<64 hex>"))?;
        let mut object = runs.object(actor, sha256).map_err(|e| {
            if e.status == Some(423) || e.code == "vault_locked" || e.code == "missing_vault_scope" {
                return e;
            }
            Error::conflict(
                "input_unwritten",
                format!("the {member} file {} is not held here; PUT it first: {}", input.digest, e.message),
            )
        })?;
        let (staged, _) = updates
            .stage_for_update(file, &mut object, allow_dev_sidecar)
            .map_err(|(code, message)| refusal(code, message))?;
        if staged != sha256 {
            return Err(Error::internal("custody_corrupt", "the staged file differs from its object"));
        }
        Ok(Some(Choice {
            file: file.into(),
            sha256: staged,
            ..Default::default()
        }))
    };
    // A staged input file when the run carries one for `member`, else a release version.
    let choose = |member: &str, file: &str, value: Option<String>, allow_dev_sidecar: bool| -> Result<Option<Choice>, Error> {
        let Some(value) = value else { return Ok(None) };
        let file = if file.is_empty() { value.as_str() } else { file };
        Ok(Some(held(member, file, allow_dev_sidecar)?.unwrap_or(Choice { version: value, ..Default::default() })))
    };
    let source = if let Some(target) = cohort.source {
        let archive = held("source", v1::DEV_SOURCE, false)?.ok_or_else(|| Error::validation("invalid_source", "missing source archive"))?;
        Some((target, archive))
    } else { None };
    let binary = choose("engine", BINARY, cohort.engine, false)?;
    let allow_dev_sidecar = binary.as_ref().is_some_and(|b| !b.file.is_empty());
    let strassen = choose("strassen", "", cohort.strassen, allow_dev_sidecar)?;
    if let Some(choice) = strassen.as_ref().filter(|choice| choice.file.is_empty()) {
        return Err(Error::validation(
            "invalid_update",
            format!(
                "Strassen updates stage a sidecar file or bundle; release tags ({:?}) are no longer published",
                choice.version
            ),
        ));
    }
    // A limit stands a card in for a smaller one, never a larger: above a card, that card is as it was.
    let limit = cohort.gpu_memory_limit;
    let gib = |n: u64| format!("{:.1} GiB", n as f64 / (1u64 << 30) as f64);
    let notes: Vec<String> = gpus.iter().filter(|g| limit.is_some_and(|l| l > g.memory_bytes)).map(|gpu| {
        format!("a {} limit is above GPU {}'s {}: that card keeps all of it", gib(limit.unwrap_or(0)), gpu.device_index, gib(gpu.memory_bytes))
    }).collect();
    notes.iter().for_each(|note| tracing::warn!("{note}"));
    let request = Request {
        operation: id.into(),
        pin: None,
        cozy: cohort.cozy,
        gpu_memory_limit: limit,
        mode: cohort.mode,
        binary,
        source,
        strassen,
        by_hand: cohort.by_hand,
        notes,
    };
    updates
        .request(request, |code| crate::machine::supervise::leave(code))
        .map(|_| ())
        .map_err(|(code, message)| refusal(code, message))
}

/// Cancels update `id` before it activates; one activating refuses (`cancel_unavailable`).
pub(crate) async fn cancel(identity: &MachineIdentity, id: &str) -> Result<v1::RunState, Error> {
    let updates = identity.updates.clone();
    let operation = id.to_string();
    let canceled = tokio::task::spawn_blocking(move || updates.cancel(&operation))
        .await
        .map_err(|_| Error::internal("machine_operation_stopped", "machine operation stopped"))?;
    match canceled {
        Ok(update) => Ok(state(id, &update)),
        Err(error) => Err(match error.kind() {
            std::io::ErrorKind::NotFound => Error::not_found("run_not_found", error.to_string()),
            std::io::ErrorKind::ResourceBusy => Error::conflict("cancel_unavailable", error.to_string()),
            _ => Error::internal("update_unreadable", error.to_string()),
        }),
    }
}

/// An update's refusal, by the HTTP status `Updates` names it with.
fn refusal(code: u16, message: String) -> Error {
    if code == 400 && message.starts_with("strassen_sidecar_protected:") {
        return Error::validation("strassen_sidecar_protected", message);
    }
    if code == 409 && message.starts_with("update_commit_blocked:") {
        return Error::conflict("update_commit_blocked", message);
    }
    match code {
        400 => Error::validation("invalid_update", message),
        403 => Error::forbidden("fixed_build", message),
        409 => Error::conflict("update_refused", message),
        503 => Error::unavailable("update_unavailable", message),
        _ => Error::internal("update_failed", message),
    }
}

fn event(sequence: u64, at_ms: i64, event: v1::Event) -> v1::RunEvent {
    v1::RunEvent { sequence, at_ms, event }
}

pub(super) fn state(id: &str, update: &Update) -> v1::RunState {
    v1::RunState {
        id: id.into(),
        number: 0,
        started_at_ms: 0,
        state: match update.state.as_str() {
            "waiting" | "queued" => "queued",
            "succeeded" => "succeeded",
            "canceled" => "canceled",
            "rolled_back" | "failed" => "failed",
            _ => "running",
        }
        .into(),
        sequence: update.history.len() as u64,
        attempt: 1,
        waiting: match observation_error(update) {
            Some(_) => update.error.clone(),
            None => update.waits(),
        },
        waiting_for: update.waiting_on.clone(),
        ..Default::default()
    }
}

/// A persistence blockage is an observation error, not a terminal run outcome. Unlike
/// Unavailable, FailedPrecondition lets an update observer stop retrying and report it.
fn observation_error(update: &Update) -> Option<Error> {
    (!update.terminal() && update.error.starts_with("update_commit_blocked:"))
        .then(|| Error::conflict("update_commit_blocked", &update.error))
}

fn step_event(update: &Update, step: &crate::machine::update::Step) -> v1::Event {
    let outcome = |status: &str, code: &str| {
        let mut result = serde_json::json!({"from": update.from, "to": update.to});
        if let Some(build) = &update.build {
            result["build"] = serde_json::json!(build);
            if let Some(installed) = update.history.iter().find(|s| s.state == "installing") {
                result["build"]["activation_ms"] = serde_json::json!(step.at_ms.saturating_sub(installed.at_ms));
            }
        }
        if !update.notes.is_empty() {
            result["notes"] = serde_json::json!(update.notes);
        }
        v1::Event::Outcome(v1::Outcome {
            status: status.into(),
            reason: (!code.is_empty()).then(|| v1::Reason {
                code: code.into(),
                message: update.error.clone(),
                origin: "machine".into(),
                ..Default::default()
            }),
            result: v1::Json::parse(result.to_string()).ok(),
            ..Default::default()
        })
    };
    match step.state.as_str() {
        "succeeded" => outcome("succeeded", ""),
        "canceled" => outcome("canceled", "canceled"),
        "rolled_back" => outcome("failed", "update_rolled_back"),
        "failed" if update.code.is_empty() => outcome("failed", "update_failed"),
        "failed" => outcome("failed", &update.code),
        // Its caller names the runs it waits for by its own numbers; activating, it waits no more.
        "waiting_activation" | "activating" => v1::Event::State(v1::RunState {
            state: "running".into(),
            waiting: Update { state: step.state.clone(), waiting_on: step.waiting_for.clone(), ..Default::default() }.waits(),
            waiting_for: step.waiting_for.clone(),
            ..Default::default()
        }),
        stage => v1::Event::Progress(v1::Progress {
            stage: stage.into(),
            fraction: -1.0,
            completed: step.completed.into(),
            total: step.total.into(),
            ..Default::default()
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev_source_requires_owner_support_and_a_single_bounded_input() {
        let source: Cohort = serde_json::from_str(r#"{"source":"both"}"#).unwrap();
        assert_eq!(source.source, Some(v1::DevTarget::Both));
        let mut file = v1::InputFile { field: "source".into(), length: 1, ..Default::default() };
        let inputs = std::slice::from_ref(&file);
        source.validate_source(inputs, true, true).unwrap();
        for (owner, dev) in [(true, false), (false, true), (false, false)] {
            assert_eq!(source.validate_source(inputs, owner, dev).unwrap_err().code, "dev_build_only");
        }
        let mixed: Cohort = serde_json::from_str(r#"{"source":"engine","strassen":"strassen-bundle.tar.gz"}"#).unwrap();
        assert!(mixed.validate_source(inputs, true, true).is_err());
        assert!(source.validate_source(&[], true, true).is_err());
        assert!(source.validate_source(&[file.clone(), file.clone()], true, true).is_err());
        file.length = v1::DEV_SOURCE_LIMIT + 1;
        assert!(source.validate_source(&[file], true, true).is_err());
        assert!(serde_json::from_str::<Cohort>(r#"{"source":"custom"}"#).is_err());
    }

    #[test]
    fn cohort_parses_strassen_file_without_unknown_fields() {
        let combined: Cohort = serde_json::from_str(
            r#"{"engine": "0.29.0-dev", "strassen": "strassen-bundle.tar.gz"}"#,
        )
        .unwrap();
        assert_eq!(combined.engine.as_deref(), Some("0.29.0-dev"));
        assert_eq!(combined.strassen.as_deref(), Some("strassen-bundle.tar.gz"));
        assert!(combined.unknown.is_empty());
    }

    #[test]
    fn refusal_preserves_strassen_sidecar_protected_code() {
        let err = refusal(
            400,
            "strassen_sidecar_protected: refusing to stage libstrassen_kernels_sm89.so".into(),
        );
        assert_eq!(err.code, "strassen_sidecar_protected");
        assert_eq!(err.kind, api::error::Kind::Validation);
    }

    #[test]
    fn unknown_update_field_returns_426_machine_too_old() {
        let cohort: Cohort = serde_json::from_str(r#"{"future_field": true}"#).unwrap();
        let err = check_unknown_fields(&cohort).unwrap_err();
        assert_eq!(err.code, "machine_too_old");
        assert_eq!(err.http_status(), 426);
        assert!(err.message.contains("future_field"));
    }
}
