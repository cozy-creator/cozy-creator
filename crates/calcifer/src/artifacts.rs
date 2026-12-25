//! Zero-round-trip remote artifact lease tracking, resolution (`artifact:sha256:<hex>` and
//! `run:<id>/<output>`), early release (`DELETE /v1/artifacts/lease/{id}`), and transparent
//! download + re-upload fallback for `v0.1` machines lacking `node_cap::REMOTE_ARTIFACTS_V1`.
use std::{collections::HashMap, path::PathBuf, sync::Arc};

use api::{
    calcifer::{Event, MachineState, ReleasedArtifact, ReleasedLease, Run, Status as RunStatus},
    error::{Error, Kind},
    ids::{ArtifactRef, Digest, RunId, artifact_handle},
    machine::{self as v1, node_cap},
};
use futures_util::StreamExt as _;
use tracing::warn;

use crate::{
    Calcifer,
    link::{Link, LinkError},
    lock,
    machine_client::OutputAt,
    store::{OutputRow, RunJournal, RunRow, Sent as SentId, now_ms},
};

/// Active remote artifact lease created on a `REMOTE_ARTIFACTS_V1`-capable machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TrackedLease {
    pub lease_id: String,
    pub project_id: Option<String>,
    pub digest: Digest,
    pub machine: String,
    pub run_id: RunId,
    pub sent_id: SentId,
    pub output: String,
    pub index: u32,
    pub length: u64,
    pub media_type: String,
    pub expires_at_ms: i64,
}

/// Non-leased remote output location (e.g. from an older `v0.1` machine or after lease expiry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RemoteLocation {
    pub project_id: Option<String>,
    pub digest: Digest,
    pub machine: String,
    pub run_id: RunId,
    pub sent_id: SentId,
    pub output: String,
    pub index: u32,
    pub length: u64,
    pub media_type: String,
}

/// Resolved remote or local artifact metadata for binding and placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedArtifact {
    pub digest: Digest,
    pub length: u64,
    pub media_type: String,
    pub project_id: Option<String>,
    pub machine: Option<String>,
    pub run_id: Option<RunId>,
    pub sent_id: Option<SentId>,
    pub output: Option<(String, u32)>,
    pub lease_id: Option<String>,
    pub local_path: Option<PathBuf>,
}

/// In-memory registry of active remote artifact leases and stays locations held by Calcifer.
#[derive(Default)]
pub(crate) struct ArtifactRegistry {
    leases: HashMap<String, TrackedLease>,
    locations: Vec<RemoteLocation>,
}

const MAX_LOCATIONS: usize = 4096;

impl ArtifactRegistry {
    pub(crate) fn record_lease(&mut self, lease: TrackedLease) {
        self.record_location(RemoteLocation {
            project_id: lease.project_id.clone(),
            digest: lease.digest,
            machine: lease.machine.clone(),
            run_id: lease.run_id.clone(),
            sent_id: lease.sent_id.clone(),
            output: lease.output.clone(),
            index: lease.index,
            length: lease.length,
            media_type: lease.media_type.clone(),
        });
        self.leases.insert(lease.lease_id.clone(), lease);
    }

    pub(crate) fn record_location(&mut self, loc: RemoteLocation) {
        self.locations.retain(|existing| {
            !(existing.project_id == loc.project_id
                && existing.digest == loc.digest
                && existing.machine == loc.machine
                && existing.run_id == loc.run_id
                && existing.output == loc.output
                && existing.index == loc.index)
        });
        self.locations.push(loc);
        if self.locations.len() > MAX_LOCATIONS {
            let drain = self.locations.len() - MAX_LOCATIONS;
            self.locations.drain(..drain);
        }
    }

    pub(crate) fn prune_expired(&mut self, now: i64) {
        self.leases.retain(|_, lease| lease.expires_at_ms > now);
    }

    pub(crate) fn remove_lease(&mut self, lease_id: &str) -> Option<TrackedLease> {
        self.leases.remove(lease_id)
    }

    pub(crate) fn active_lease_for_output(
        &self,
        project: Option<&str>,
        run_id: &str,
        output: &str,
        index: u32,
        now: i64,
    ) -> Option<(String, i64)> {
        self.leases
            .values()
            .filter(|lease| {
                lease.project_id.as_deref() == project
                    && lease.run_id.as_str() == run_id
                    && lease.output == output
                    && lease.index == index
                    && lease.expires_at_ms > now
            })
            .max_by_key(|lease| lease.expires_at_ms)
            .map(|lease| (lease.lease_id.clone(), lease.expires_at_ms))
    }

    pub(crate) fn resolve_digest(
        &self,
        project: Option<&str>,
        digest: &Digest,
        now: i64,
    ) -> Option<ResolvedArtifact> {
        if let Some(lease) = self
            .leases
            .values()
            .filter(|lease| {
                lease.project_id.as_deref() == project
                    && &lease.digest == digest
                    && lease.expires_at_ms > now
            })
            .max_by_key(|lease| lease.expires_at_ms)
        {
            return Some(ResolvedArtifact {
                digest: lease.digest,
                length: lease.length,
                media_type: lease.media_type.clone(),
                project_id: lease.project_id.clone(),
                machine: Some(lease.machine.clone()),
                run_id: Some(lease.run_id.clone()),
                sent_id: Some(lease.sent_id.clone()),
                output: Some((lease.output.clone(), lease.index)),
                lease_id: Some(lease.lease_id.clone()),
                local_path: None,
            });
        }
        self.locations
            .iter()
            .rev()
            .find(|loc| loc.project_id.as_deref() == project && &loc.digest == digest)
            .map(|loc| ResolvedArtifact {
                digest: loc.digest,
                length: loc.length,
                media_type: loc.media_type.clone(),
                project_id: loc.project_id.clone(),
                machine: Some(loc.machine.clone()),
                run_id: Some(loc.run_id.clone()),
                sent_id: Some(loc.sent_id.clone()),
                output: Some((loc.output.clone(), loc.index)),
                lease_id: None,
                local_path: None,
            })
    }

    pub(crate) fn resolve_run_output(
        &self,
        project: Option<&str>,
        run_id: &str,
        output: &str,
        index: u32,
        now: i64,
    ) -> Option<ResolvedArtifact> {
        let matches = |p: Option<&str>, r: &str, o: &str, i: u32| {
            p == project && r == run_id && o == output && (i == index || (index == 0 && i == 1))
        };
        if let Some(lease) = self
            .leases
            .values()
            .filter(|lease| {
                matches(
                    lease.project_id.as_deref(),
                    lease.run_id.as_str(),
                    &lease.output,
                    lease.index,
                ) && lease.expires_at_ms > now
            })
            .max_by_key(|lease| lease.expires_at_ms)
        {
            return Some(ResolvedArtifact {
                digest: lease.digest,
                length: lease.length,
                media_type: lease.media_type.clone(),
                project_id: lease.project_id.clone(),
                machine: Some(lease.machine.clone()),
                run_id: Some(lease.run_id.clone()),
                sent_id: Some(lease.sent_id.clone()),
                output: Some((lease.output.clone(), lease.index)),
                lease_id: Some(lease.lease_id.clone()),
                local_path: None,
            });
        }
        self.locations
            .iter()
            .rev()
            .find(|loc| {
                matches(
                    loc.project_id.as_deref(),
                    loc.run_id.as_str(),
                    &loc.output,
                    loc.index,
                )
            })
            .map(|loc| ResolvedArtifact {
                digest: loc.digest,
                length: loc.length,
                media_type: loc.media_type.clone(),
                project_id: loc.project_id.clone(),
                machine: Some(loc.machine.clone()),
                run_id: Some(loc.run_id.clone()),
                sent_id: Some(loc.sent_id.clone()),
                output: Some((loc.output.clone(), loc.index)),
                lease_id: None,
                local_path: None,
            })
    }

    /// Returns tracked leases matching `reference` within `project` (and optionally filtered by
    /// `explicit_machine`) WITHOUT removing them from the registry; callers remove each lease only
    /// after the machine acknowledges release or reports 404.
    pub(crate) fn matching_leases_for_release(
        &self,
        project: Option<&str>,
        reference: &str,
        resolved_run: Option<(&str, &str, u32)>,
        explicit_machine: Option<&str>,
    ) -> Vec<TrackedLease> {
        let trimmed = reference.trim();
        let machine_matches = |lease: &TrackedLease| {
            explicit_machine.is_none_or(|machine| lease.machine.eq_ignore_ascii_case(machine))
        };
        if let Some(lease) = self.leases.get(trimmed) {
            if lease.project_id.as_deref() == project && machine_matches(lease) {
                return vec![lease.clone()];
            }
            return Vec::new();
        }
        let target_digest: Option<Digest> = match ArtifactRef::parse(trimmed) {
            Some(ArtifactRef::Digest(d)) => Some(d),
            None => trimmed.parse::<Digest>().ok(),
            _ => None,
        };
        self.leases
            .values()
            .filter(|lease| {
                if lease.project_id.as_deref() != project || !machine_matches(lease) {
                    return false;
                }
                if let Some(digest) = target_digest
                    && lease.digest == digest
                {
                    return true;
                }
                if let Some((run_id, output, index)) = resolved_run
                    && lease.run_id.as_str() == run_id
                    && lease.output == output
                    && (lease.index == index || (index == 0 && lease.index == 1))
                {
                    return true;
                }
                false
            })
            .cloned()
            .collect()
    }
}

/// Decides whether a remote artifact input held on `source_machine` can be reused with zero
/// round-trip on `target_machine` (given its reported status frame capabilities).
pub(crate) fn can_reuse_zero_round_trip(
    source_machine: &str,
    target_machine: &str,
    target_frame: Option<&v1::StatusFrame>,
) -> bool {
    source_machine.eq_ignore_ascii_case(target_machine)
        && target_frame
            .is_some_and(|frame| frame.node.has_capability(node_cap::REMOTE_ARTIFACTS_V1))
}

fn from_store_rows(
    row: RunRow,
    item: OutputRow,
    project_id: Option<String>,
    lease_id: Option<String>,
) -> Option<ResolvedArtifact> {
    let digest: Digest = item.digest.parse().ok()?;
    let local_path = item
        .path
        .filter(|_| item.exported_rev == Some(item.rev))
        .and_then(|path| crate::project::vault::resolve_path(&path).ok())
        .filter(|path| path.is_file());
    let sent_id = row.sent_id();
    Some(ResolvedArtifact {
        digest,
        length: item.length,
        media_type: item.media_type,
        project_id,
        machine: row.machine,
        run_id: Some(row.id),
        sent_id: Some(sent_id),
        output: Some((item.name, item.index)),
        lease_id,
        local_path,
    })
}

impl Calcifer {
    /// Returns a machine link scoped through `private_io::execution_link` when `project_id` is
    /// present (attaching the verified private scope for `"local"` project runs and leaving remote
    /// links unscoped).
    pub(crate) async fn scoped_machine_link(
        &self,
        machine: &str,
        project_id: Option<&str>,
    ) -> Result<Link, Error> {
        if machine.eq_ignore_ascii_case("local")
            && let Some(machines) = self.machines()
        {
            machines.local_up().await?;
        }
        let base = self
            .machine(machine)
            .ok()
            .and_then(|(_, link, ..)| link)
            .ok_or_else(|| {
                Error::new(
                    Kind::Unavailable,
                    "machine_unreachable",
                    format!("Machine {machine} is not reachable."),
                )
            })?;
        match project_id {
            Some(project_id) => {
                let owner = self.opened(project_id).ok_or_else(|| {
                    Error::new(
                        Kind::Conflict,
                        "project_not_open",
                        "This project isn't open right now. Open it, then try again.",
                    )
                })?;
                let placed = crate::placement::verify_project_machine(
                    &self.store,
                    owner.project_id(),
                    owner.root(),
                    machine,
                )?;
                crate::private_io::execution_link(owner.project_id(), owner.root(), &placed, &base)
                    .await
            }
            None => Ok(base),
        }
    }

    /// Enriches `OutputItem`s on `run` with active remote artifact lease metadata for `project`.
    pub(crate) fn enrich_run_leases(&self, project: Option<&str>, run: &mut Run) {
        let now = now_ms();
        let registry = lock(&self.artifact_leases);
        for item in &mut run.output {
            if item.stays
                && item.lease_id.is_none()
                && let Some((lease_id, expires_at_ms)) = registry.active_lease_for_output(
                    project,
                    run.id.as_str(),
                    &item.name,
                    item.index,
                    now,
                )
            {
                item.lease_id = Some(lease_id);
                item.lease_expires_at_ms = Some(expires_at_ms);
            }
        }
    }

    /// Acquires `REMOTE_ARTIFACTS_V1` leases for outputs that stay on their executing machine
    /// right when a run completes, stamping lease IDs onto the terminal event before publishing.
    pub(crate) async fn lease_stays_outputs(&self, id: &RunId, events: &mut [Event]) {
        let Ok(Some(row)) = self.with_run_store(id.as_str(), |store| store.run(id.as_str())) else {
            return;
        };
        if row.status != Some(RunStatus::Completed) {
            return;
        }
        let Some(machine_name) = row.machine.clone() else {
            return;
        };
        let owner = match self.row_owner(&row) {
            Ok(owner) => owner,
            Err(_) => return,
        };
        if let Some(ref owner) = owner
            && row.owner != owner.project_id()
        {
            return;
        }
        let project_id = owner.as_ref().map(|o| o.project_id().to_owned());
        let Ok(record) = self.record(&row) else {
            return;
        };
        let stays_items: Vec<_> = record
            .output
            .iter()
            .filter(|item| item.stays && item.path.is_none() && item.sha256.is_some())
            .cloned()
            .collect();
        if stays_items.is_empty() {
            return;
        }
        let sent_id = row.sent_id();
        let link = match self.machine(&machine_name).ok().and_then(|(_, l, ..)| l) {
            Some(base) => match &owner {
                Some(owner) => crate::private_io::existing_run_link(
                    owner.project_id(),
                    owner.root(),
                    &machine_name,
                    &base,
                )
                .await
                .ok(),
                None => Some(base),
            },
            None => None,
        };
        let mut frame = self.machines().and_then(|m| m.frame(&machine_name));
        if frame.is_none()
            && let Some(link) = &link
        {
            frame = link.status().await.ok();
        }
        let supports_remote = frame
            .as_ref()
            .is_some_and(|f| f.node.has_capability(node_cap::REMOTE_ARTIFACTS_V1));
        let lease_link = supports_remote.then_some(link).flatten();

        let mut acquired: Vec<((String, u32), (String, i64))> = Vec::new();
        for item in stays_items {
            let Some(digest) = item.sha256 else { continue };
            if let Some(link) = &lease_link {
                let req = v1::ArtifactLeaseRequest {
                    lease_id: None,
                    artifact: Some(artifact_handle(&digest)),
                    run_id: Some(sent_id.as_str().to_owned()),
                    output: Some(item.name.clone()),
                    index: item.index,
                    ttl_secs: None,
                };
                match link.lease_artifact(&req).await {
                    Ok(lease) => {
                        let tracked = TrackedLease {
                            lease_id: lease.id.clone(),
                            project_id: project_id.clone(),
                            digest,
                            machine: machine_name.clone(),
                            run_id: row.id.clone(),
                            sent_id: sent_id.clone(),
                            output: item.name.clone(),
                            index: item.index,
                            length: lease.length,
                            media_type: item.media_type.clone(),
                            expires_at_ms: lease.expires_at_ms,
                        };
                        lock(&self.artifact_leases).record_lease(tracked);
                        acquired.push((
                            (item.name.clone(), item.index),
                            (lease.id, lease.expires_at_ms),
                        ));
                        continue;
                    }
                    Err(error) => {
                        warn!(run = %id, machine = %machine_name, output = %item.name, "failed to lease stays output: {error}");
                    }
                }
            }
            lock(&self.artifact_leases).record_location(RemoteLocation {
                project_id: project_id.clone(),
                digest,
                machine: machine_name.clone(),
                run_id: row.id.clone(),
                sent_id: sent_id.clone(),
                output: item.name.clone(),
                index: item.index,
                length: item.length,
                media_type: item.media_type.clone(),
            });
        }
        if acquired.is_empty() {
            return;
        }
        for event in events.iter_mut() {
            if let Event::Completed { run, .. } = event {
                for item in &mut run.output {
                    if let Some((_, (lease_id, expires_at_ms))) = acquired
                        .iter()
                        .find(|((name, idx), _)| *name == item.name && *idx == item.index)
                    {
                        item.lease_id = Some(lease_id.clone());
                        item.lease_expires_at_ms = Some(*expires_at_ms);
                    }
                }
            }
        }
    }

    /// Resolves `artifact:sha256:<hex>` or `run:<id>/<output>[/<index>]` strictly within `project`
    /// (never crossing project boundaries or peeking into other open/encrypted projects).
    pub(crate) fn resolve_remote_artifact(
        &self,
        project: Option<&str>,
        reference: &ArtifactRef,
    ) -> Result<Option<ResolvedArtifact>, Error> {
        let now = now_ms();
        match reference {
            ArtifactRef::Digest(digest) => {
                if let Some(found) =
                    lock(&self.artifact_leases).resolve_digest(project, digest, now)
                {
                    return Ok(Some(found));
                }
                let digest_str = digest.to_string();
                let found = match project {
                    Some(project_id) => {
                        let store = self.project_store(project_id).map_err(|e| {
                            Error::new(Kind::Conflict, "project_unavailable", e.to_string())
                        })?;
                        store
                            .find_output_by_digest(&digest_str)
                            .ok()
                            .flatten()
                            .filter(|(row, _)| row.owner == project_id)
                    }
                    None => self
                        .maintenance_store()
                        .find_output_by_digest(&digest_str)
                        .ok()
                        .flatten()
                        .filter(|(row, _)| row.owner.is_empty() && row.project_root.is_none()),
                };
                if let Some((row, item)) = found {
                    let lease_id = lock(&self.artifact_leases)
                        .active_lease_for_output(
                            project,
                            row.id.as_str(),
                            &item.name,
                            item.index,
                            now,
                        )
                        .map(|(id, _)| id);
                    return Ok(from_store_rows(
                        row,
                        item,
                        project.map(str::to_owned),
                        lease_id,
                    ));
                }
                Ok(None)
            }
            ArtifactRef::RunOutput { run, output, index } => {
                if let Some(found) = lock(&self.artifact_leases)
                    .resolve_run_output(project, run, output, *index, now)
                {
                    return Ok(Some(found));
                }
                let found = match project {
                    Some(project_id) => {
                        let store = self.project_store(project_id).map_err(|e| {
                            Error::new(Kind::Conflict, "project_unavailable", e.to_string())
                        })?;
                        let project_key = store.owner().key();
                        store
                            .find_run_output(run, Some(&project_key), output, *index)
                            .ok()
                            .flatten()
                            .filter(|(row, _)| row.owner == project_id)
                    }
                    None => self
                        .maintenance_store()
                        .find_run_output(run, None, output, *index)
                        .ok()
                        .flatten()
                        .filter(|(row, _)| row.owner.is_empty() && row.project_root.is_none()),
                };
                let Some((row, item)) = found else {
                    return Ok(None);
                };
                if !item.done || item.digest.is_empty() {
                    return Err(Error::new(
                        Kind::Conflict,
                        "artifact_not_ready",
                        format!("Output {output} of run {run} is not finished yet."),
                    ));
                }
                let lease_id = lock(&self.artifact_leases)
                    .active_lease_for_output(project, row.id.as_str(), &item.name, item.index, now)
                    .map(|(id, _)| id);
                Ok(from_store_rows(
                    row,
                    item,
                    project.map(str::to_owned),
                    lease_id,
                ))
            }
        }
    }

    /// Transparently downloads a remote artifact into the caller's project store (or Calcifer's
    /// maintenance store when `project` is `None`) so it can be re-uploaded to a different machine
    /// or an older `v0.1` machine lacking `REMOTE_ARTIFACTS_V1`.
    pub(crate) async fn fetch_remote_artifact(
        &self,
        api: &Arc<crate::api::Api>,
        resolved: &ResolvedArtifact,
        project: Option<&str>,
    ) -> Result<PathBuf, Error> {
        if resolved.project_id.as_deref() != project {
            return Err(Error::new(
                Kind::Conflict,
                "artifact_project_mismatch",
                format!(
                    "Artifact {} belongs to a different project.",
                    artifact_handle(&resolved.digest)
                ),
            ));
        }
        if let Some(path) = resolved
            .local_path
            .as_ref()
            .filter(|p| crate::project::vault::require_path(p).is_ok() && p.is_file())
        {
            return Ok(path.clone());
        }
        if let Some(project_id) = project {
            let root = crate::project::private_upload_root(api, project_id)?.ok_or_else(|| {
                Error::new(
                    Kind::Conflict,
                    "private_storage_unavailable",
                    "This project's private storage is unavailable.",
                )
            })?;
            if let Some(path) = crate::runs::files::held_for(&root, &resolved.digest) {
                return Ok(path);
            }
        } else if let Some(path) = crate::runs::files::held(&resolved.digest) {
            return Ok(path);
        }
        let Some(machine) = resolved.machine.as_deref() else {
            return Err(Error::new(
                Kind::NotFound,
                "artifact_not_held",
                format!(
                    "Cozy has no local copy or holding machine for {}.",
                    artifact_handle(&resolved.digest)
                ),
            ));
        };
        let (Some(sent_id), Some((output_name, index))) =
            (resolved.sent_id.as_ref(), resolved.output.as_ref())
        else {
            return Err(Error::new(
                Kind::NotFound,
                "artifact_source_unknown",
                format!(
                    "Cozy cannot locate the source run for {} on {machine}.",
                    artifact_handle(&resolved.digest)
                ),
            ));
        };
        let link = self.scoped_machine_link(machine, project).await?;
        let target = OutputAt {
            run: sent_id.clone(),
            output: output_name.clone(),
            index: *index,
            member: String::new(),
        };
        let mut output = link
            .read_output(0, false, &target, (0, 0), 0)
            .await
            .map_err(|e| {
                Error::new(
                    Kind::Unavailable,
                    "artifact_fetch_failed",
                    format!(
                        "Could not download {} from {machine}: {e}",
                        artifact_handle(&resolved.digest)
                    ),
                )
            })?;
        let mut bytes = Vec::with_capacity(resolved.length.min(64 << 20) as usize);
        while let Some(chunk) = output.body.next().await {
            let chunk = chunk.map_err(|e| {
                Error::new(
                    Kind::Unavailable,
                    "artifact_fetch_failed",
                    format!(
                        "Interrupted while downloading {} from {machine}: {e}",
                        artifact_handle(&resolved.digest)
                    ),
                )
            })?;
            bytes.extend_from_slice(&chunk);
        }
        let actual = Digest::of(&bytes);
        if actual != resolved.digest {
            return Err(Error::new(
                Kind::Internal,
                "artifact_digest_mismatch",
                format!(
                    "Downloaded bytes from {machine} hashed to {actual}, expected {}.",
                    resolved.digest
                ),
            ));
        }
        if let Some(project_id) = project {
            let root = crate::project::private_upload_root(api, project_id)?.ok_or_else(|| {
                Error::new(
                    Kind::Conflict,
                    "private_storage_unavailable",
                    "This project's private storage is unavailable.",
                )
            })?;
            crate::runs::files::hold_in(api, project_id, &bytes)?;
            return crate::runs::files::held_for(&root, &resolved.digest).ok_or_else(|| {
                Error::new(
                    Kind::Internal,
                    "file_unwritable",
                    format!(
                        "Failed to persist downloaded artifact {} in project storage.",
                        artifact_handle(&resolved.digest)
                    ),
                )
            });
        }
        crate::runs::files::hold(&bytes)?;
        crate::runs::files::held(&resolved.digest).ok_or_else(|| {
            Error::new(
                Kind::Internal,
                "file_unwritable",
                format!(
                    "Failed to persist downloaded artifact {}.",
                    artifact_handle(&resolved.digest)
                ),
            )
        })
    }

    /// Explicitly releases remote artifact lease(s) matching `reference` (`lease-...`,
    /// `artifact:sha256:<hex>`, `run:<id>/<output>`, or `sha256:<hex>`) strictly within `project`.
    pub(crate) async fn release_artifact_lease(
        &self,
        reference: &str,
        explicit_machine: Option<&str>,
        project: Option<&str>,
    ) -> Result<ReleasedArtifact, Error> {
        let trimmed = reference.trim();
        if trimmed.is_empty() {
            return Err(Error::new(
                Kind::Usage,
                "invalid_request",
                "Specify an artifact handle (`artifact:sha256:...`), `run:<id>/<output>`, or lease ID.",
            ));
        }
        let resolved_run: Option<(String, String, u32)> = match ArtifactRef::parse(trimmed) {
            Some(ArtifactRef::RunOutput { run, output, index }) => {
                match self.resolve_remote_artifact(
                    project,
                    &ArtifactRef::RunOutput {
                        run: run.clone(),
                        output: output.clone(),
                        index,
                    },
                )? {
                    Some(resolved) => resolved
                        .run_id
                        .zip(resolved.output)
                        .map(|(rid, (out, idx))| (rid.to_string(), out, idx)),
                    None => Some((run, output, index)),
                }
            }
            _ => None,
        };
        let matched = {
            let mut registry = lock(&self.artifact_leases);
            registry.prune_expired(now_ms());
            let run_tuple = resolved_run
                .as_ref()
                .map(|(r, o, i)| (r.as_str(), o.as_str(), *i));
            registry.matching_leases_for_release(project, trimmed, run_tuple, explicit_machine)
        };
        let mut released = Vec::new();
        if !matched.is_empty() {
            for lease in matched {
                let ended = self
                    .machine(&lease.machine)
                    .ok()
                    .is_some_and(|(row, ..)| row.state == MachineState::Ended);
                if !ended {
                    let link = self
                        .scoped_machine_link(&lease.machine, lease.project_id.as_deref())
                        .await?;
                    match link.release_artifact_lease(&lease.lease_id).await {
                        Ok(()) | Err(LinkError::NotFound) => {}
                        Err(e) => {
                            return Err(Error::new(
                                Kind::Unavailable,
                                "artifact_release_failed",
                                format!(
                                    "Could not release lease {} on {}: {e}",
                                    lease.lease_id, lease.machine
                                ),
                            ));
                        }
                    }
                }
                lock(&self.artifact_leases).remove_lease(&lease.lease_id);
                released.push(ReleasedLease {
                    lease_id: lease.lease_id,
                    machine: lease.machine,
                    artifact: Some(artifact_handle(&lease.digest)),
                });
            }
            return Ok(ReleasedArtifact { released });
        }
        if let Some(machine) = explicit_machine {
            let link = self.scoped_machine_link(machine, project).await?;
            match link.release_artifact_lease(trimmed).await {
                Ok(()) | Err(LinkError::NotFound) => {}
                Err(e) => {
                    return Err(Error::new(
                        Kind::Unavailable,
                        "artifact_release_failed",
                        format!("Could not release lease {trimmed} on {machine}: {e}"),
                    ));
                }
            }
            released.push(ReleasedLease {
                lease_id: trimmed.to_owned(),
                machine: machine.to_owned(),
                artifact: None,
            });
            return Ok(ReleasedArtifact { released });
        }
        Err(Error::new(
            Kind::NotFound,
            "artifact_lease_not_found",
            format!("No active remote artifact lease matches {trimmed:?}."),
        )
        .remedy("Pass --on <machine> to release a lease ID directly on a machine."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_lease(
        id: &str,
        project_id: Option<&str>,
        machine: &str,
        run: &str,
        output: &str,
        bytes: &[u8],
        expires: i64,
    ) -> TrackedLease {
        TrackedLease {
            lease_id: id.into(),
            project_id: project_id.map(str::to_owned),
            digest: Digest::of(bytes),
            machine: machine.into(),
            run_id: RunId::try_from(run.to_owned()).unwrap(),
            sent_id: SentId::for_test(run),
            output: output.into(),
            index: 0,
            length: bytes.len() as u64,
            media_type: "image/png".into(),
            expires_at_ms: expires,
        }
    }

    #[test]
    fn registry_resolves_artifact_digest_and_run_output_and_handles_expiry() {
        let mut reg = ArtifactRegistry::default();
        let bytes = b"chained-image-bytes";
        let digest = Digest::of(bytes);
        reg.record_lease(sample_lease(
            "lease-1",
            Some("proj-a"),
            "pod-a",
            "run-111",
            "image",
            bytes,
            20_000,
        ));

        // Active lease resolves by digest and by run output strictly inside proj-a.
        let by_digest = reg
            .resolve_digest(Some("proj-a"), &digest, 10_000)
            .expect("resolved by digest");
        assert_eq!(by_digest.project_id.as_deref(), Some("proj-a"));
        assert_eq!(by_digest.machine.as_deref(), Some("pod-a"));
        assert_eq!(by_digest.lease_id.as_deref(), Some("lease-1"));
        assert_eq!(by_digest.length, bytes.len() as u64);

        let by_run = reg
            .resolve_run_output(Some("proj-a"), "run-111", "image", 0, 10_000)
            .expect("resolved by run output");
        assert_eq!(by_run.digest, digest);
        assert_eq!(by_run.lease_id.as_deref(), Some("lease-1"));

        // Cross-project and unscoped callers must never see proj-a's leases or locations.
        assert_eq!(reg.resolve_digest(Some("proj-b"), &digest, 10_000), None);
        assert_eq!(reg.resolve_digest(None, &digest, 10_000), None);
        assert_eq!(
            reg.resolve_run_output(Some("proj-b"), "run-111", "image", 0, 10_000),
            None
        );
        assert_eq!(
            reg.active_lease_for_output(Some("proj-b"), "run-111", "image", 0, 10_000),
            None
        );

        // After expiry, active lease disappears but RemoteLocation still records holding machine for proj-a.
        assert_eq!(
            reg.active_lease_for_output(Some("proj-a"), "run-111", "image", 0, 25_000),
            None
        );
        let expired_fallback = reg
            .resolve_digest(Some("proj-a"), &digest, 25_000)
            .expect("location kept");
        assert_eq!(expired_fallback.machine.as_deref(), Some("pod-a"));
        assert_eq!(expired_fallback.lease_id, None);
    }

    #[test]
    fn registry_matching_leases_for_release_is_project_and_machine_scoped_and_non_destructive() {
        let mut reg = ArtifactRegistry::default();
        let a = b"img-a";
        let b = b"img-b";
        let c = b"img-c";
        reg.record_lease(sample_lease(
            "lease-a",
            Some("proj-a"),
            "pod-1",
            "run-a",
            "image",
            a,
            99_000,
        ));
        reg.record_lease(sample_lease(
            "lease-b",
            Some("proj-a"),
            "pod-2",
            "run-b",
            "image",
            b,
            99_000,
        ));
        reg.record_lease(sample_lease(
            "lease-c",
            Some("proj-b"),
            "pod-2",
            "run-c",
            "mask",
            c,
            99_000,
        ));

        // proj-b cannot release proj-a's lease by ID or digest.
        assert!(
            reg.matching_leases_for_release(Some("proj-b"), "lease-a", None, None)
                .is_empty()
        );
        assert!(
            reg.matching_leases_for_release(
                Some("proj-b"),
                &artifact_handle(&Digest::of(b)),
                None,
                None
            )
            .is_empty()
        );

        // Filtering by explicit machine leaves leases on other machines untouched.
        assert!(
            reg.matching_leases_for_release(Some("proj-a"), "lease-a", None, Some("pod-2"))
                .is_empty()
        );
        let matched_id =
            reg.matching_leases_for_release(Some("proj-a"), "lease-a", None, Some("pod-1"));
        assert_eq!(matched_id.len(), 1);
        assert_eq!(matched_id[0].lease_id, "lease-a");
        // Matching does not remove until caller explicitly removes after machine ack.
        assert!(
            reg.resolve_digest(Some("proj-a"), &Digest::of(a), 1_000)
                .and_then(|r| r.lease_id)
                .is_some()
        );
        reg.remove_lease("lease-a");
        assert!(
            reg.resolve_digest(Some("proj-a"), &Digest::of(a), 1_000)
                .and_then(|r| r.lease_id)
                .is_none()
        );

        let matched_digest = reg.matching_leases_for_release(
            Some("proj-a"),
            &artifact_handle(&Digest::of(b)),
            None,
            None,
        );
        assert_eq!(matched_digest.len(), 1);
        assert_eq!(matched_digest[0].lease_id, "lease-b");

        let matched_run = reg.matching_leases_for_release(
            Some("proj-b"),
            "run:run-c/mask",
            Some(("run-c", "mask", 0)),
            None,
        );
        assert_eq!(matched_run.len(), 1);
        assert_eq!(matched_run[0].lease_id, "lease-c");
    }

    #[test]
    fn zero_round_trip_requires_same_machine_and_remote_artifacts_v1_capability() {
        let v1_frame = v1::StatusFrame {
            node: v1::NodeStatus {
                capabilities: vec![
                    node_cap::CARRIED_OBJECTS.into(),
                    node_cap::REMOTE_ARTIFACTS_V1.into(),
                ],
                ..Default::default()
            },
            ..Default::default()
        };
        let legacy_v01_frame = v1::StatusFrame {
            node: v1::NodeStatus {
                capabilities: vec![node_cap::CARRIED_OBJECTS.into()],
                ..Default::default()
            },
            ..Default::default()
        };

        assert!(can_reuse_zero_round_trip("pod-a", "pod-a", Some(&v1_frame)));
        assert!(
            !can_reuse_zero_round_trip("pod-a", "pod-a", Some(&legacy_v01_frame)),
            "older v0.1 machines lacking REMOTE_ARTIFACTS_V1 must trigger download + re-upload fallback"
        );
        assert!(!can_reuse_zero_round_trip(
            "pod-a",
            "pod-b",
            Some(&v1_frame)
        ));
        assert!(!can_reuse_zero_round_trip("pod-a", "pod-a", None));
    }
}
