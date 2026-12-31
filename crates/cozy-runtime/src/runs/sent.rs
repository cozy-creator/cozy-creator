//! A run as it was sent (`api::machine::RunRequest`) made this machine's own (`Spec`), and admitted.
use super::Runs;
use crate::{
    api::auth::VerifiedActor,
    gpu_service::Level,
    objects::refusal as refused,
    stored,
};
use api::{error::Error, machine as v1};
use crate::{hub::Local, storage::{is_local, local_objects}};
use serde_json::Value;
use std::sync::Arc;

/// A run's model choices as the preparation path reads them.
pub(crate) fn choices(sent: Vec<v1::ModelChoice>) -> Result<Vec<stored::ModelChoice>, Error> {
    sent.into_iter()
        .map(|choice| -> Result<stored::ModelChoice, Error> {
            Ok(stored::ModelChoice {
                parameter: choice.parameter,
                model: choice.model,
                release: choice.release,
                lane: choice.lane,
                manifest: if choice.manifest.is_empty() {
                    None
                } else {
                    Some(stored::Ref {
                        digest: digest(&choice.manifest)?,
                        length: choice.manifest_length,
                    })
                },
                source: choice.source,
                profiles: choice.profiles,
                trained_on: choice.trained_on,
                archs: choice.archs,
                components: choice.components,
                strength: choice.strength,
                adapters: choice
                    .adapters
                    .into_iter()
                    .map(|a| stored::DownloadAdapterRef {
                        component: a.component,
                        model: a.model,
                        release: a.release,
                        lane: a.lane,
                        manifest: a.manifest,
                        strength: a.strength,
                        retired_scale: a.retired_scale,
                        source: a.source,
                        profiles: a.profiles,
                        ..Default::default()
                    })
                    .collect(),
            })
        })
        .collect()
}

/// A published release by name (th-245): empty is the Hub's newest.
fn release_source(release: v1::Release) -> crate::runs::Source {
    crate::runs::Source::Release { package: release.package, release: release.release, digest: release.digest, card: release.card }
}

/// One warm set member, kept as it was sent for Status; None for one at `off`, which leaves
/// the set.
fn member(mut item: v1::WarmItem) -> Result<Option<crate::runs::SetItem>, Error> {
    (item.holds, item.held_back) = Default::default();
    let level = match item.level {
        v1::WarmLevel::Off => return Ok(None),
        v1::WarmLevel::Installed => Level::Installed,
        v1::WarmLevel::Downloaded => Level::Downloaded,
        v1::WarmLevel::Imported => Level::Imported,
        v1::WarmLevel::Host => Level::Host,
        v1::WarmLevel::Gpu => Level::Gpu,
        v1::WarmLevel::Unknown => {
            return Err(Error::validation(
                "invalid_warm_set",
                "this machine does not support the requested warm level",
            ));
        }
    };
    if item.payload.is_some() && level != Level::Gpu {
        return Err(Error::validation("invalid_warm_set", "a prepared program requires GPU warming"));
    }
    let sent = serde_json::to_vec(&item).expect("a warm item serializes");
    let source = match item.source {
        Some(v1::WarmSource::Release(release)) => release_source(release),
        Some(v1::WarmSource::Installation(alias)) => crate::runs::Source::Installation(alias),
        None => {
            return Err(Error::validation(
                "invalid_warm_set",
                "a warm set member names a release or an installation",
            ))
        }
    };
    Ok(Some(crate::runs::SetItem {
        source,
        entrypoint: item.entrypoint,
        models: choices(item.models)?,
        payload: item.payload,
        lane: item.lane,
        level,
        sent,
    }))
}

/// What run `spec` is (its identity digest, as `spec_of` makes it): a predicted request's, to know the call that is it (cl-1123).
pub(crate) fn identity(spec: v1::RunSpec) -> Result<String, Error> {
    spec_of(spec, false).map(|(spec, _)| spec.digest)
}

/// The value run `spec`'s identity digest is of (`identity`): to say which of its fields another request differs in.
pub(crate) fn identity_value(mut spec: v1::RunSpec) -> Option<Value> {
    let input = match &spec.payload {
        None => serde_json::json!({}),
        Some(payload) => crate::boundary_json::parse(payload.get().as_bytes()).ok()?,
    };
    let (hub, tensorfs) = (spec.hub.take(), spec.tensorfs.take());
    spec.providers = None;
    Some(identified(&spec, &input, hub.as_ref(), tensorfs.as_ref(), crate::private_io::current().as_ref()))
}

/// What run `spec` is, not how it reaches its sources (`hub`, `tensorfs`, taken out of it): a spec re-sent with other access or a
/// payload with other spacing names the same run. Its keys' order is part of it, as a language model answers in a schema's order.
fn identified(spec: &v1::RunSpec, input: &Value, hub: Option<&v1::HubAccess>, tensorfs: Option<&v1::TensorFSOptions>,
    local_private: Option<&v1::LocalPrivateStorage>) -> Value {
    let mut identity = spec.clone();
    identity.payload = None;
    // The item it is the request of, if any, is no part of what it is (cl-1123): the two have one identity.
    identity.predicted = None;
    // Its priority says when it runs, not what it computes, and what may come for it isn't that either.
    identity.priority = v1::Priority::default();
    identity.downloads = v1::Allowed::default();
    // Nor are the releases it may come to call: a list item's request is without them.
    identity.calls = vec![];
    identity.hub = hub.map(|hub| v1::HubAccess {
        origin: if hub.name.is_empty() { &hub.origin } else { &hub.name }.trim_end_matches('/').into(),
        ..Default::default()
    });
    identity.tensorfs = tensorfs.map(|options| v1::TensorFSOptions {
        endpoint: options.endpoint.trim_end_matches('/').into(),
        ..Default::default()
    });
    // Auto transport for the existing Hub is the same run as the older caller's None.
    // A genuinely distinct endpoint remains part of the identity.
    if identity.tensorfs.as_ref().is_some_and(|options| {
        hub.is_some_and(|hub| hub.origin.trim_end_matches('/') == options.endpoint)
    }) {
        identity.tensorfs = None;
    }
    let mut identity = serde_json::to_value(&identity).expect("a run spec serializes");
    identity["payload"] = input.clone();
    if let Some(scope) = local_private { identity["local_private_project"] = scope.project_id.clone().into(); }
    identity
}

/// A Run spec as this machine's run sources (`runs`), and the Hub it reads. Its digest (the
/// Hub's origin alone) makes the id idempotent: the same id with another spec is refused. `by_owner`: this machine's owner sent it.
fn spec_of(mut spec: v1::RunSpec, by_owner: bool) -> Result<(crate::runs::Spec, Option<v1::HubAccess>), Error> {
    let (warm, remove) = match spec.kind {
        v1::RunKind::Call => (false, false),
        v1::RunKind::Warm => (true, false),
        v1::RunKind::Remove => (false, true),
        v1::RunKind::Update => return Err(Error::validation("invalid_kind", "an update is not a run of code")),
    };
    let local_private = crate::private_io::current();
    // A private request never writes its raw code/payload into a global prepare record.
    let journaled = serde_json::to_vec(&Kept::of(&spec, by_owner)).unwrap_or_default();
    let input: Value = match &spec.payload {
        None => serde_json::json!({}),
        Some(payload) => crate::boundary_json::parse(payload.get().as_bytes())
            .map_err(|_| Error::validation("invalid_payload", "the payload is not JSON"))?,
    };
    let hub = spec.hub.take();
    let providers = spec.providers.take();
    let tensorfs = spec.tensorfs.take();
    // What the run is, not how it reaches its sources: a spec re-sent with other access or a
    // reformatted payload names the same run.
    let identity = identified(&spec, &input, hub.as_ref(), tensorfs.as_ref(), local_private.as_ref());
    let identity_digest = format!("sha256:{}", tensorfs::sha256::hex_digest(&crate::boundary_json::exact(&identity)));
    if hub.as_ref().is_some_and(|hub| !crate::hub::valid_origin(&hub.origin)) {
        return Err(Error::validation("invalid_hub_origin", "the run's Hub origin is invalid"));
    }
    if tensorfs.as_ref().is_some_and(|options| !crate::hub::valid_origin(&options.endpoint)) {
        return Err(Error::validation("invalid_tensorfs_endpoint", "the TensorFS endpoint is invalid"));
    }
    let source = match spec.source {
        Some(v1::Source::Release(release)) => release_source(release),
        Some(v1::Source::Installation(alias)) => crate::runs::Source::Installation(alias),
        Some(v1::Source::Local(_)) => {
            return Err(Error::validation(
                "legacy_python_local_code_retired",
                "legacy Python local-code execution (`pyproject.toml`/`uv.lock`) is retired; use published Strassen packages or installed `.wasm` packages instead",
            ));
        }
        // A warm run of model choices alone makes them (and uploads to its destination).
        None if warm => crate::runs::Source::Models,
        None => return Err(Error::validation("invalid_source", "a run spec names its source")),
    };
    // The caller's whole warm set, each member kept as it was sent for Status.
    let set = match spec.set.take().filter(|_| warm) {
        None => None,
        Some(set) => Some(set.items.into_iter().filter_map(|item| member(item).transpose()).collect::<Result<_, _>>()?),
    };
    let models = choices(spec.models)?;
    for source in models.iter().flat_map(|choice| std::iter::once(choice.source.as_str()).chain(choice.adapters.iter().map(|adapter| adapter.source.as_str()))) {
        crate::published::named_source(source).map_err(|(code, message)| Error::validation(code, message))?;
        crate::private_io::check_model_source(source)
            .map_err(|error| Error::validation("private_model_import_unsupported", error.to_string()))?;
    }
    if remove && !matches!(source, crate::runs::Source::Release { .. } | crate::runs::Source::Installation(_)) {
        return Err(Error::validation("invalid_source", "a removal names a release or an installation"));
    }
    // A project's own local package may leave it (`cozy package uninstall local/x` in it); any other private removal or
    // warm set stays unsupported.
    let own_local = matches!(&source, crate::runs::Source::Release { package, .. } if package.starts_with("local/"));
    // A project's run's weights output uploaded to a Hub model: the export its owner asked for, read from the project's store
    // (cl-993). No other model enters or leaves a project by a warm.
    let destination = spec.weights_destination.trim_start_matches("model://");
    let export = warm && set.is_none() && spec.payload.is_none() && spec.entrypoint.is_empty() && !destination.is_empty()
        && !destination.starts_with("local/")
        && matches!(models.as_slice(), [choice] if choice.manifest.is_some() && choice.model.starts_with("local/") && choice.source.is_empty());
    if local_private.is_some() && !export && ((remove && !own_local) || set.is_some() || (warm && (spec.payload.is_some() || !models.is_empty() || !spec.entrypoint.is_empty()))) {
        return Err(Error::validation("private_warm_unsupported", "private project warm sets and administrative removal are not supported; ordinary public model warming stays available"));
    }
    Ok((crate::runs::Spec {
        local_private,
        warm,
        remove,
        set,
        parent: String::new(),
        source,
        entrypoint: spec.entrypoint,
        input,
        inputs: spec.inputs.into_iter().map(Into::into).collect(),
        models,
        attention_kernel: spec.attention_kernel,
        attention_capture: spec.attention_capture,
        // Whoever else sends a run here can't say it for the person whose disk it is (cl-1762).
        downloads: if by_owner { spec.downloads } else { Default::default() },
        project_scope: spec.project_scope,
        calls: spec.calls.into(),
        gpus: spec.gpus,
        lane: spec.lane,
        priority: spec.priority,
        hub: None,
        tensorfs,
        providers: providers
            .map(|p| crate::published::Providers {
                huggingface: p.huggingface,
                civitai: p.civitai,
            })
            .unwrap_or_default(),
        weights_destination: spec.weights_destination,
        owner: spec.owner,
        application: String::new(),
        expected_schema_hash: None,
        digest: identity_digest,
        by_owner,
        journaled,
    }, hub))
}

fn digest(text: &str) -> Result<Vec<u8>, Error> {
    let invalid = || Error::validation("invalid_digest", "a digest is sha256:<64 hex>");
    let hex = text
        .strip_prefix("sha256:")
        .filter(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(invalid)?;
    (0..64)
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| invalid()))
        .collect()
}

/// `spec` reading `hub`, under `actor`'s run capability there when the request carried one.
fn reach(actor: &str, mut spec: crate::runs::Spec, hub: Option<v1::HubAccess>) -> Result<crate::runs::Spec, Error> {
    if let Some(hub) = hub {
        // Refused before its capability is offered: an offered one is served at once.
        if !crate::hub::valid_origin(&hub.origin) {
            return Err(refused("hub_access_invalid", format!("{} is not an HTTPS origin", hub.origin)));
        }
        let capability = crate::hub::Capability::offer(actor, &hub).map_err(|(code, message)| match code {
            "workload_key_changed" => Error::conflict(code, message),
            _ => Error::validation(code, message),
        })?;
        let ca = Some(hub.ca_der).filter(|der| !der.is_empty());
        let mut source = crate::hub::Source::new(&hub.origin, ca, capability).map_err(|e| refused("hub_access_invalid", &e.0))?;
        // Only its owner says what a Hub is called here. Another's comes with a CA that is its word alone.
        source.known_as = match spec.by_owner {
            true => hub.name,
            false => source.ca_der.as_ref().map(|ca| format!("{} as {}", source.origin, tensorfs::sha256::hex_digest(ca))).unwrap_or_default(),
        };
        source.local = match (spec.by_owner, hub.signs) {
            (false, _) => Local::Asked,
            (true, false) => Local::Serves,
            (true, true) => Local::Signs,
        };
        spec.hub = Some(source);
    }
    Ok(spec)
}

/// A preparing run's spec as the journal keeps it, for a restart to prepare it again. Its access
/// (Hub capability, provider and TensorFS tokens) stays in memory only: a run that came with any
/// waits, `needs_access`, for its sender to send it again.
#[derive(serde::Serialize, serde::Deserialize)]
struct Kept {
    spec: v1::RunSpec,
    access: bool,
    /// Its machine's owner sent it (`Spec::by_owner`).
    #[serde(default)]
    by_owner: bool,
}
impl Kept {
    fn of(spec: &v1::RunSpec, by_owner: bool) -> Self {
        let mut spec = spec.clone();
        let mut access = spec.providers.take().is_some_and(|p| !p.huggingface.is_empty() || !p.civitai.is_empty());
        if let Some(options) = spec.tensorfs.as_mut() {
            access |= !std::mem::take(&mut options.token).is_empty();
        }
        if let Some(hub) = spec.hub.as_mut() {
            access |= !std::mem::take(&mut hub.capability).is_empty();
        }
        Self { spec, access, by_owner }
    }
}

/// The runs a restart interrupted while they prepared: each prepares again from its journaled
/// spec, waits `needs_access` for its sender when it came with access, or ends FAILED with why
/// it cannot.
pub(crate) fn resume(runs: &Arc<crate::runs::Runs>) -> std::io::Result<()> {
    resume_scope(runs, None)
}

/// Opens `project` here for `actor`, and its interrupted runs go on. Refused as `file_held` while another program writes to its
/// records and it has such runs (`private_io::admit`), and while many requests already wait for its folder.
pub(crate) fn open_private(runs: &Arc<Runs>, project: &v1::LocalPrivateStorage, token: &str, actor: &str) -> Result<(), Error> {
    let engine = &runs.service.engine;
    let opened = crate::private_io::asking(crate::private_io::Asked::Opening, project, || crate::private_io::admit(engine, project, token, actor));
    let fresh = opened
        .map_err(|error| match crate::project_objects::held_open(&error) || crate::private_io::silent(&error) {
            true => crate::objects::Refused::from(error).into(),
            false => Error::forbidden("private_storage_proof", "the private workspace is locked or its proof is invalid"),
        })?;
    engine.looked(&project.project_id, true);
    if !fresh {
        return Ok(());
    }
    let resumed = crate::private_io::within(Some(project.clone()), || {
        if let Err(error) = runs.service.own_packages_in_project(actor) {
            tracing::warn!("an encrypted project's own packages aren't all in it: {}", crate::private_io::kind(&error));
        }
        // It opens though a run of it can't be ended, as when its disk is full: dispatch tries that again.
        if let Err(error) = engine.reconcile_project(&project.project_id) { tracing::warn!("how a run ended couldn't be written: {}", crate::private_io::kind(&error)); }
        if let Some(pool) = runs.service.pool() {
            let _ = pool.wasm_packages().sweep_stale_leases_in_current_scope(engine, crate::sealed_vault::current_scope().as_deref());
        }
        resume_private(runs, &project.project_id)
    });
    resumed.map_err(|_| Error::conflict("private_storage_recovery", "private execution recovery requires the unlocked project"))
}

fn resume_private(runs: &Arc<Runs>, project: &str) -> std::io::Result<()> {
    runs.service.engine.interrupt_preparations(project)?;
    resume_scope(runs, Some(project))
}

/// Goes on past a run it can't take up, which stays for the next time.
pub(crate) fn resume_scope(runs: &Arc<Runs>, project: Option<&str>) -> std::io::Result<()> {
    let mut failed = None;
    for (run, actor, kept) in runs.service.engine.interrupted_for(project)? {
        if let Err(error) = resume_one(runs, &run, &actor, &kept) {
            runs.service.engine.leave(&run);
            crate::journal::missed(&mut failed, &run, &error);
        }
    }
    failed.map_or(Ok(()), Err)
}

fn resume_one(runs: &Arc<Runs>, run: &str, actor: &str, kept: &[u8]) -> std::io::Result<()> {
    let engine = &runs.service.engine;
    let spec = serde_json::from_slice::<Kept>(kept)
        .map_err(|e| refused("preparation_interrupted", format!("its kept spec is unreadable: {}", executor_api::misread(&e))));
    if spec.as_ref().is_ok_and(|kept| kept.access) {
        engine.park(run)?;
        tracing::info!(run = %run, "kept across the restart, needs_access: its sender sends its access again");
        return Ok(());
    }
    let private = engine.private_storage(run)?;
    let spec = spec
        .and_then(|kept| crate::private_io::within(private, || spec_of(kept.spec, kept.by_owner)))
        .and_then(|(spec, hub)| reach(actor, spec, hub));
    match spec {
        Ok(spec) => runs.prepare_later(actor, run, spec),
        Err(error) => {
            let error = error.into_inner();
            engine.end_preparation(run, crate::journal::Outcome::Failed(crate::journal::Failure::machine(&error.code, error.message))).map(drop)
        }
    }
}

/// Whether a run sent is new, and its state; or why it was refused.
pub(crate) type Accepted = Result<(bool, v1::RunState), Error>;

/// The models under `local/` are the machine owner's: another caller's run neither names one there nor uploads one, whether it
/// says its name or its hash. A checkpoint its own run made is held under no name, and uploads. What another hash or name comes to
/// is known once it resolves (`Runs::uploads_no_local`).
fn keeps_local_models(store: &crate::storage::Store, spec: &crate::runs::Spec) -> Result<(), Error> {
    let destination = spec.weights_destination.trim_start_matches("model://");
    if destination.is_empty() {
        return Ok(());
    }
    let refused = |said| Err(Error::forbidden("local_model_owner_only", said));
    if is_local(destination) {
        return refused("only this machine's owner may name one of its local/ models");
    }
    let adapters = || spec.models.iter().flat_map(|choice| &choice.adapters);
    let named = spec.models.iter().any(|choice| is_local(&choice.model) && choice.manifest.is_none())
        || adapters().any(|adapter| is_local(&adapter.model) && adapter.manifest.is_empty());
    let hashes: Vec<String> = spec
        .models
        .iter()
        .filter_map(|choice| choice.manifest.as_ref())
        .map(|manifest| tensorfs::sha256::hex(&manifest.digest))
        .chain(adapters().map(|adapter| adapter.manifest.trim_start_matches("sha256:").to_owned()).filter(|hash| !hash.is_empty()))
        .collect();
    let held = || match local_objects(store) {
        Ok(local) => Ok(hashes.iter().any(|hash| local.contains(hash))),
        Err(error) => {
            tracing::warn!("reading this machine's local/ models: {error}");
            Err(Error::internal("model_store", "this machine couldn't read its models"))
        }
    };
    if named || (!hashes.is_empty() && held()?) {
        return refused("only this machine's owner may upload one of its local/ models");
    }
    Ok(())
}

impl Runs {
    /// A list's item whose run `run` succeeded before this machine last started, or before its list last dropped it, planned
    /// again as that run was, on a thread of its own, so the machine loads it (cl-1123): nothing of it is downloaded again that is
    /// here, and its run stays as it ended.
    pub(crate) fn replan(self: &Arc<Self>, actor: VerifiedActor, run: String, spec: v1::RunSpec) {
        let signer = super::read::actor_id(actor);
        let spec = spec_of(spec, actor.owns_machine).and_then(|(spec, hub)| reach(&signer, spec, hub));
        let private = self.service.engine.private_storage(&run);
        let (mut spec, private) = match (spec, private) {
            (Ok(spec), Ok(private)) => (spec, private),
            (Err(error), _) => return crate::private_io::warning(&self.service.engine, &run, format_args!("its item isn't planned again: {}", error.message)),
            (_, Err(error)) => return crate::private_io::failed(&self.service.engine, &run, "its item isn't planned again", &error),
        };
        spec.local_private.clone_from(&private);
        let this = self.clone();
        let capability = spec.hub.as_ref().and_then(|hub| hub.capability.clone());
        let vault_scope = crate::sealed_vault::current_scope();
        let started = std::thread::Builder::new().name(format!("replan-{run}")).spawn(move || crate::sealed_vault::within_optional_scope(vault_scope, || crate::private_io::within(private, || {
            // Its capability is renewed while it plans, as an accepted run's is: its reads wait on that renewal (cl-1189).
            let _serving = capability.map(|capability| capability.serves(&run, &this.service.engine));
            let stoppable = this.service.engine.stoppable(&run);
            if let Err(refused) = this.prepare(&signer, &run, spec, &stoppable) {
                crate::private_io::warning(&this.service.engine, &run, format_args!("its item wasn't planned again: {}", refused.message));
            }
        })));
        if let Err(error) = started {
            tracing::warn!("its item isn't planned again: {error}");
        }
    }

    /// [`Runs::accept`] of a batch and the small objects it carries, written first, as their PUT writes them: its runs read them
    /// (cl-1172). Their rows aren't waited for: the acceptance's flush takes them to the disk, and a power loss before it loses both.
    pub(crate) fn accept_carrying(
        self: &Arc<Self>,
        actor: VerifiedActor,
        carried: Vec<v1::CarriedObject>,
        requests: Vec<v1::RunRequest>,
    ) -> Result<Vec<Accepted>, Error> {
        self.room_for(actor, &requests)?;
        let signer = super::read::actor_id(actor);
        let written = |object: v1::CarriedObject| self.objects.carried(&signer, &object.digest, &object.data);
        crate::project_objects::unwaited(|| carried.into_iter().try_for_each(written))?;
        self.accepted(actor, requests)
    }

    /// On a full disk of its project a run would lose what it makes: whoever sends a new one waits, and asks again (cl-1522). Asked before
    /// anything of it is written, or waiting would take the last of the room.
    fn room_for(&self, actor: VerifiedActor, requests: &[v1::RunRequest]) -> Result<(), Error> {
        match crate::reclaim::project_disk_full() {
            Some(why) if requests.iter().any(|request| self.state(actor, &request.id).is_err()) => Err(Error::capacity("machine_disk_full", why)),
            _ => Ok(()),
        }
    }

    /// Accepts the runs `requests` name as one admission (`Runs::admit`): each whether it is new and
    /// its state, or why it was refused. A run reads its Hub's public content anonymously, and private
    /// content under its signer's run capability there, which a re-sent spec's may replace and which is
    /// renewed while the run lives.
    pub(crate) fn accept(
        self: &Arc<Self>,
        actor: VerifiedActor,
        requests: Vec<v1::RunRequest>,
    ) -> Result<Vec<Accepted>, Error> {
        self.room_for(actor, &requests)?;
        self.accepted(actor, requests)
    }

    fn accepted(
        self: &Arc<Self>,
        actor: VerifiedActor,
        requests: Vec<v1::RunRequest>,
    ) -> Result<Vec<Accepted>, Error> {
        let signer = super::read::actor_id(actor);
        let (mut answers, mut sent, mut serving) = (vec![], vec![], vec![]);
        for request in requests {
            let predicted = request.spec.predicted.clone();
            let asked = predicted.as_ref().map(|_| request.spec.clone());
            let spec = spec_of(request.spec, actor.owns_machine).and_then(|(spec, hub)| {
                if !spec.by_owner {
                    keeps_local_models(self.publisher.store(), &spec)?;
                }
                reach(&signer, spec, hub)
            });
            match spec {
                Ok(spec) => {
                    let said = predicted.zip(asked).map(|(key, asked)| crate::ahead::adopts(self, actor, &key, &spec.digest, identity_value(asked)));
                    // Renewed from before it prepares: its first reads wait for the token.
                    let capability = spec.hub.as_ref().and_then(|hub| hub.capability.as_ref());
                    serving.extend(capability.map(|capability| capability.serves(&request.id, &self.service.engine)));
                    sent.push(((answers.len(), said), (request.id.clone(), spec)));
                    answers.push((request.id, None));
                }
                Err(error) => answers.push((request.id, Some(Err(error)))),
            }
        }
        let (at, sent): (Vec<_>, Vec<_>) = sent.into_iter().unzip();
        let admitted = self.admit(&signer, sent).map_err(crate::objects::Refused::from)?;
        for ((at, said), admitted) in at.into_iter().zip(admitted) {
            if let (Some(said), Ok((run, _))) = (said, &admitted) {
                tracing::info!("run {} {said}", run.id);
            }
            answers[at].1 = Some(admitted.map(|(_, new)| new).map_err(Error::from));
        }
        drop(serving);
        Ok(answers
            .into_iter()
            .map(|(id, admitted)| Ok((admitted.expect("each run answered")?, self.state(actor, &id)?)))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{journal::{Accepting, Invocation, Outcome, State}, runs::read::lease_tests::test_runs_and_pool};
    use api::machine::{LOCAL_PRIVATE_MARKER, LocalPrivateMarker, LocalPrivateStorage};

    fn project(dir: &std::path::Path, name: &str) -> LocalPrivateStorage {
        let view = dir.join(name);
        std::fs::create_dir(&view).unwrap();
        let storage = LocalPrivateStorage { project_id: crate::uuid::simple().to_string(), generation: 1, view_root: platform::durable::canonical(&view).unwrap(), ordinary: true };
        let marker = LocalPrivateMarker { format_version: 1, storage: storage.clone(), token: "a".repeat(64) };
        std::fs::write(view.join(LOCAL_PRIVATE_MARKER), serde_json::to_vec(&marker).unwrap()).unwrap();
        storage
    }
    fn accept(runs: &Runs, id: &str, parent: &str, project: Option<&LocalPrivateStorage>) -> String {
        let invocation = Invocation { parent: parent.into(), local_private: project.cloned(), ..Default::default() };
        // A child keeps no spec.
        let spec: &[u8] = if parent.is_empty() { b"{}" } else { b"" };
        let digest = format!("sha256:{}", "a".repeat(64));
        let run = Accepting { id, digest: &digest, invocation, objects: &[], spec };
        runs.service.engine.accept_runs("actor", vec![run], true).unwrap().remove(0).unwrap().0.id
    }

    /// What a Hub's names are kept under: the owner says it, and a run is the same one at whatever address its Hub is read. Another's word for
    /// it doesn't count, and a CA that comes with their run is part of it.
    #[test]
    fn only_a_machines_owner_says_what_a_hub_is_called() {
        let hub = |origin: &str, ca: &[u8]| v1::HubAccess { origin: origin.into(), ca_der: ca.to_vec(), name: "https://hub.example".into(), ..Default::default() };
        let sent = |hub: v1::HubAccess, by_owner| {
            let spec = v1::RunSpec { source: Some(v1::Source::Installation("held".into())), hub: Some(hub), ..Default::default() };
            let (spec, hub) = spec_of(spec, by_owner).unwrap();
            let digest = spec.digest.clone();
            (reach("actor", spec, hub).unwrap().hub.unwrap().names().to_owned(), digest)
        };
        let ways = [hub("https://hub.example", b""), hub("https://inside.example", b""), hub("https://inside.example", b"a CA")];
        let own = ways.clone().map(|hub| sent(hub, true));
        assert!(own.iter().all(|(names, digest)| names == "https://hub.example" && *digest == own[0].1));
        let others = ways.map(|hub| sent(hub, false).0);
        assert_eq!((others[0].as_str(), others[1].as_str()), ("https://hub.example", "https://inside.example"));
        assert!(others[2].starts_with("https://inside.example as ") && sent(hub("https://hub.example", b"a CA"), false).0 != "https://hub.example");
    }

    /// An engine ends with unfinished runs of two projects. Another program writes to the records of one as the next engine is asked for
    /// something of it: that project opens, and its run goes on, once that is over, and the other at once (cl-1518).
    #[test]
    fn a_project_with_an_unfinished_run_opens_once_no_other_program_writes_to_it() {
        let dir = tempfile::tempdir().unwrap();
        let (one, other) = (project(dir.path(), "one"), project(dir.path(), "other"));
        let token = "a".repeat(64);
        let (runs, pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        let ids = [&one, &other].map(|project| {
            open_private(&runs, project, &token, "actor").unwrap();
            accept(&runs, "interrupted", "", Some(project))
        });
        drop((runs, pool));
        for project in [&one, &other] {
            crate::private_io::close(project, "actor").unwrap();
        }

        let writer = rusqlite::Connection::open(one.view_root.join(".vault-machine/objects.sqlite3")).unwrap();
        writer.execute_batch("BEGIN IMMEDIATE").unwrap();
        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        let state = |id: &str| runs.service.engine.get(id).unwrap().state;
        // Each of those that ask at the same time is told which file it is, none that the project is open.
        for _ in 0..20 {
            let asked = std::sync::Barrier::new(4);
            let ask = || { asked.wait(); open_private(&runs, &one, &token, "actor").map_err(|error| error.code.to_string()) };
            let answers = std::thread::scope(|threads| [(); 4].map(|()| threads.spawn(&ask)).map(|asking| asking.join().unwrap()));
            assert!(answers.iter().all(|answer| answer.as_ref().is_err_and(|code| *code == "file_held")), "{answers:?}");
        }
        open_private(&runs, &other, &token, "actor").unwrap();
        // Taken up, it ends: nothing it was sent with says what to run.
        assert_eq!(state(&ids[1]), State::Failed);
        writer.execute_batch("ROLLBACK").unwrap();
        open_private(&runs, &one, &token, "actor").unwrap();
        assert_eq!(state(&ids[0]), State::Failed);
    }

    /// cl-1755: an engine ends with a run of a project in line. The next one opens the project, and only then the dispatcher comes to the run,
    /// which it has prepared again though it asks no project's folder. If the folder is gone just then, the project's next opening takes it up.
    #[test]
    fn a_projects_run_in_line_is_prepared_again_by_the_next_engine() {
        for gone in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let one = project(dir.path(), "one");
            let (marker, held) = (one.view_root.join(LOCAL_PRIVATE_MARKER), std::fs::read(one.view_root.join(LOCAL_PRIVATE_MARKER)).unwrap());
            let open = |runs: &Arc<Runs>| open_private(runs, &one, &"a".repeat(64), "actor").unwrap();
            let (runs, pool) = test_runs_and_pool(dir.path());
            let runs = Arc::new(runs);
            open(&runs);
            let run = accept(&runs, "waits", "", Some(&one));
            let invocation = runs.service.engine.get(&run).unwrap().invocation;
            runs.service.engine.bind_prepared(&run, invocation, "", Default::default(), None).unwrap();
            drop((runs, pool));
            crate::private_io::close(&one, "actor").unwrap();

            let (runs, _pool) = test_runs_and_pool(dir.path());
            let runs = Arc::new(runs);
            crate::calls::Calls::configure(&runs.service, runs.publisher.machine().clone(), Some(&runs)).unwrap();
            let engine = &runs.service.engine;
            open(&runs);
            if gone { std::fs::remove_file(&marker).unwrap(); }
            crate::private_journal::for_all(|| {
                assert!(engine.prepare_again(&run).unwrap());
                runs.service.calls().unwrap().resume_beside(engine, &run).unwrap();
            });
            engine.caught_up(&one.project_id);
            if gone {
                std::fs::write(&marker, &held).unwrap();
                assert_eq!(engine.get(&run).unwrap().state, State::Queued);
                open(&runs);
            }
            // Taken up, it ends: nothing it was sent with says what to run.
            assert_eq!(engine.get(&run).unwrap().state, State::Failed, "its folder was gone: {gone}");
        }
    }

    /// cl-1650: a run of one project can't be ended, as its disk is full. Another project opens all the same, and its interrupted run is
    /// taken up.
    #[test]
    fn a_project_opens_though_anothers_run_cannot_be_ended() {
        let dir = tempfile::tempdir().unwrap();
        let [one, other] = ["one", "other"].map(|name| project(dir.path(), name));
        let token = "a".repeat(64);
        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        let engine = &runs.service.engine;
        open_private(&runs, &one, &token, "actor").unwrap();
        let ends = accept(&runs, "ends", "", Some(&one));
        let records = crate::private_io::records(&one).unwrap();
        records.full(true);
        let ended = Outcome::Failed(crate::journal::Failure::machine("failed", "x".repeat(60_000)));
        assert!(crate::journal::unwritten(&engine.end_preparation(&ends, ended).unwrap_err()));
        crate::private_io::register(&other, &token, "actor").unwrap();
        let interrupted = accept(&runs, "interrupted", "", Some(&other));
        engine.leave(&interrupted);
        open_private(&runs, &other, &token, "actor").unwrap();
        // Taken up, it ends: nothing it was sent with says what to run.
        assert_eq!(engine.get(&interrupted).unwrap().state, State::Failed);
        records.full(false);
        engine.reconcile().unwrap();
        assert_eq!(engine.get(&ends).unwrap().state, State::Failed);
    }

    /// A project's folder doesn't answer, and a request reads an ended run there. Status answers meanwhile, with the project's unfinished
    /// run in the line; if that isn't in memory, without it.
    #[cfg(unix)]
    #[test]
    fn status_waits_for_no_projects_folder() {
        let dir = tempfile::tempdir().unwrap();
        let one = project(dir.path(), "one");
        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        open_private(&runs, &one, &"a".repeat(64), "actor").unwrap();
        let ended = accept(&runs, "ended", "", Some(&one));
        runs.service.engine.fail_unstarted(&ended, "failed", "it ended").unwrap();
        let waits = accept(&runs, "waits", "", Some(&one));
        let held = std::fs::read(one.view_root.join(LOCAL_PRIVATE_MARKER)).unwrap();
        std::thread::scope(|threads| {
            let silent = crate::execution::tests::Silent::at(&one.view_root);
            let reading = threads.spawn(|| runs.service.engine.get(&ended).unwrap().state);
            let waiting = silent.looked();
            let status = || {
                let (tell, told) = std::sync::mpsc::channel();
                let runs = &runs;
                threads.spawn(move || {
                    let actor = crate::api::auth::VerifiedActor { public_key: [0x44; 32], owner: true, owns_machine: true };
                    tell.send(crate::api::machine_status::held_by(runs, actor, 0).map(|held| held.queue.len()))
                });
                told.recv_timeout(std::time::Duration::from_secs(10)).ok().map(Result::unwrap)
            };
            let in_memory = status();
            crate::private_io::finished(&one.project_id, &format!("execution:{waits}"));
            let not = status();
            silent.answers([waiting], &held);
            assert_eq!(reading.join().unwrap(), State::Failed);
            assert_eq!((in_memory, not), (Some(1), Some(0)));
        });
    }

    /// A project's folder was gone and is back without answering, and who looks for it waits there. It's mounted anew in the same place, a
    /// request finds it, and the project's runs are no longer left out (cl-1529).
    #[cfg(unix)]
    #[test]
    fn a_request_that_finds_a_projects_folder_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let one = project(dir.path(), "one");
        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        let engine = &runs.service.engine;
        let open = || open_private(&runs, &one, &"a".repeat(64), "actor").unwrap();
        open();
        let run = accept(&runs, "waits", "", Some(&one));
        let (marker, anew) = (one.view_root.join(LOCAL_PRIVATE_MARKER), dir.path().join("anew"));
        std::fs::copy(&marker, &anew).unwrap();
        let silent = crate::execution::tests::Silent::at(&one.view_root);
        assert!(engine.folder_gone(&run, &crate::private_io::denied()));
        engine.look_for_folders();
        let waits = silent.looked();
        std::fs::rename(&anew, &marker).unwrap();
        assert!(engine.is_away(Some(&one)));
        open();
        assert!(!engine.is_away(Some(&one)));
        drop(waits);
    }

    /// A project's run ends as Status reads the runs. Status answers all the same (cl-1529).
    #[cfg(unix)]
    #[test]
    fn status_answers_as_a_projects_run_ends() {
        let dir = tempfile::tempdir().unwrap();
        let one = project(dir.path(), "one");
        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        open_private(&runs, &one, &"a".repeat(64), "actor").unwrap();
        let ends = accept(&runs, "ends", "", Some(&one));
        runs.service.engine.as_it_reads("public_terminals", move |journal| {
            // Another thread's, as an end is.
            std::thread::scope(|threads| {
                threads.spawn(|| {
                    journal.fail_unstarted(&ends, crate::journal::Failure::machine("failed", "it ended"))?;
                    journal.commit_public_terminal(&ends, crate::stored::encode(&crate::stored::LogPage::default())).map(drop)
                }).join().unwrap()
            })
        });
        let actor = crate::api::auth::VerifiedActor { public_key: [0x44; 32], owner: true, owns_machine: true };
        let status = crate::api::machine_status::held_by(&runs, actor, 0).map(|held| held.queue.len());
        assert!(status.is_ok(), "{:?}", status.err().map(|why| (why.code.clone(), why.message.clone())));
    }

    /// Each way a run of a project can end: no other program writes there before the run's outcome is written (cl-1518).
    #[test]
    fn a_runs_outcome_is_written_before_another_program_writes() {
        let dir = tempfile::tempdir().unwrap();
        let one = project(dir.path(), "one");
        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        open_private(&runs, &one, &"a".repeat(64), "actor").unwrap();
        let other = Arc::new(std::sync::Mutex::new(rusqlite::Connection::open(one.view_root.join(".vault-machine/objects.sqlite3")).unwrap()));
        other.lock().unwrap().busy_timeout(std::time::Duration::ZERO).unwrap();
        let writes = move || other.lock().unwrap().execute_batch("BEGIN IMMEDIATE; COMMIT").is_ok();
        let engine = &runs.service.engine;
        let failed = || Outcome::Failed(crate::journal::Failure::machine("failed", "it ended"));
        // A second run, which ends as the first one's outcome is written.
        let second = Arc::new(std::sync::Mutex::new(None::<String>));
        engine.on_settled(Box::new({
            let (runs, writes, second) = (Arc::downgrade(&runs), writes.clone(), second.clone());
            move |record| {
                let runs = runs.upgrade().unwrap();
                assert!(!writes(), "run {} ended, and its outcome isn't written", record.id);
                let ends = second.lock().unwrap().take();
                if let Some(id) = ends {
                    runs.service.engine.end_preparation(&id, failed()).unwrap();
                    assert!(!writes(), "another run's outcome was written, not that of {}", record.id);
                }
                runs.settled(record);
            }
        }));
        let running = |id: &str| {
            let run = engine.get(&accept(&runs, id, "", Some(&one))).unwrap();
            engine.bind_prepared(&run.id, run.invocation, "", Default::default(), None).unwrap();
            assert!(engine.claim_owned_for_test(&run.id).unwrap());
            // It has an executor, so a pass that settles what nobody runs leaves it alone, whenever that comes.
            engine.reconcile().unwrap();
            run.id
        };
        let let_go = |run: String| { engine.mark_owned_for_test(&run, false); run };
        let ends: [(&str, &dyn Fn() -> String); 10] = [
            ("finished", &|| let_go(engine.finish(&running("finished"), failed()).unwrap().id)),
            ("left by its executor", &|| { let run = let_go(running("left")); engine.reconcile().unwrap(); engine.cancel(&run, "actor").unwrap().id }),
            ("ended once its process has", &|| {
                let run = running("outlived");
                let mut process = std::process::Command::new("sleep").arg("600").spawn().unwrap();
                let birth = platform::process::Birth::of(process.id()).unwrap();
                engine.with_journal(|journal| journal.register_process(&run, birth.clone())).unwrap();
                engine.defer_completion(&run, failed(), vec![birth]).unwrap();
                let run = let_go(run);
                engine.reconcile().unwrap();
                assert!(!engine.get(&run).unwrap().state.terminal() && !writes());
                process.kill().and_then(|()| process.wait()).unwrap();
                engine.reconcile().unwrap();
                run
            }),
            ("not prepared", &|| engine.end_preparation(&accept(&runs, "unprepared", "", Some(&one)), failed()).unwrap().id),
            ("not started", &|| engine.fail_unstarted(&accept(&runs, "unstarted", "", Some(&one)), "gpu_lost", "it's gone").unwrap().id),
            ("stopped before it's sent again", &|| {
                let run = running("again");
                engine.with_journal(|journal| journal.cancel_observed(&run, "actor", None)).unwrap();
                assert!(!engine.redeliver(&run).unwrap());
                let_go(run)
            }),
            ("stopped as a worker has no memory for it", &|| {
                let run = running("too large");
                engine.with_journal(|journal| journal.cancel_observed(&run, "actor", None)).unwrap();
                engine.wait_for_vram(&run, 1).unwrap();
                let_go(run)
            }),
            ("answered from a memo", &|| {
                let run = engine.get(&accept(&runs, "memo", "", Some(&one))).unwrap();
                let answer = crate::journal::ResultRecord { value: serde_json::json!({}), artifacts: vec![], asset_bindings: vec![], adjustments: vec![] };
                engine.bind_prepared(&run.id, run.invocation, "", Default::default(), Some(answer)).unwrap().id
            }),
            ("canceled", &|| engine.cancel(&accept(&runs, "canceled", "", Some(&one)), "actor").unwrap().id),
            ("canceled before it came", &|| engine.cancel_run("actor", "never came").unwrap().id),
        ];
        for (how, end) in ends {
            let end = || crate::private_io::within(Some(one.clone()), || { let id = end(); (engine.public_terminal(&id).unwrap().is_some(), writes()) });
            assert_eq!(end(), (true, true), "{how}: its outcome is written, and then others may write");
        }
        *second.lock().unwrap() = Some(accept(&runs, "second", "", Some(&one)));
        engine.cancel(&accept(&runs, "first", "", Some(&one)), "actor").unwrap();
        assert!(second.lock().unwrap().is_none() && writes());

        // A thread of its own writes a run's lines, and has written them by then.
        let run = running("says something last");
        engine.append_log(&run, "info", "the last line").unwrap();
        engine.finish(&run, failed()).unwrap();
        let other = rusqlite::Connection::open(one.view_root.join(".vault-machine/objects.sqlite3")).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        let lines = crate::private_io::within(Some(one.clone()), || engine.logs(&run)).unwrap();
        assert!(lines.iter().any(|line| String::from_utf8_lossy(&line.product).contains("the last line")));
    }

    /// An engine is killed between a run's end and its outcome, and then another program writes to the project: the run's reader is told
    /// which file is open, and reads the outcome once that is over (cl-1518).
    #[tokio::test]
    async fn an_outcome_waits_for_a_program_that_writes_to_its_project() {
        let dir = tempfile::tempdir().unwrap();
        let one = project(dir.path(), "one");
        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        open_private(&runs, &one, &"a".repeat(64), "actor").unwrap();
        let run = accept(&runs, "run", "", Some(&one));
        runs.service.engine.end_preparation(&run, Outcome::Failed(crate::journal::Failure::machine("failed", "it ended"))).unwrap();
        let other = rusqlite::Connection::open(one.view_root.join(".vault-machine/objects.sqlite3")).unwrap();
        other.execute_batch("BEGIN IMMEDIATE").unwrap();
        let last = || async {
            let actor = VerifiedActor { public_key: [7; 32], owner: true, owns_machine: true };
            let follow = crate::api::machine_runs::follow(runs.clone(), actor, "run".into(), 0, None);
            let mut events = crate::private_io::request_optional(Some(one.clone()), follow).await.unwrap();
            let mut last = None;
            while let Some(event) = events.recv().await {
                last = Some(event.unwrap().event);
            }
            last.unwrap()
        };
        let v1::Event::State(state) = last().await else { panic!("its outcome was written beside another program's write") };
        let reason = state.reason.unwrap();
        assert_eq!((state.state.as_str(), reason.code.as_str()), ("failed", "file_held"));
        assert!(reason.message.contains("objects.sqlite3 is open in another program"), "{}", reason.message);
        other.execute_batch("ROLLBACK").unwrap();
        assert!(matches!(last().await, v1::Event::Outcome(_)));
    }

    /// An engine is killed as child runs prepare, in no project and in two. A project's records can't be read until it opens, which
    /// is after the next engine starts, and a record may be unreadable for good.
    #[test]
    fn child_runs_a_restart_interrupted_end_when_they_can_be_read() {
        let dir = tempfile::tempdir().unwrap();
        let open = |project: &LocalPrivateStorage| assert!(crate::private_io::register(project, &"a".repeat(64), "actor").unwrap());
        let state = |runs: &Runs, id: &str| runs.service.engine.get(id).unwrap().state;

        let (one, other) = (project(dir.path(), "one"), project(dir.path(), "other"));
        open(&one);
        open(&other);
        let (runs, pool) = test_runs_and_pool(dir.path());
        let mut children = vec![];
        for (name, project) in [("none", None), ("one", Some(&one)), ("other", Some(&other))] {
            let parent = accept(&runs, name, "", project);
            children.push([format!("{name}-lost"), format!("{name}-kept")].map(|id| accept(&runs, &id, &parent, project)));
        }
        let journal = runs.service.engine.root.join("executions.sqlite3");
        drop((runs, pool));
        for project in [&one, &other] {
            crate::private_io::close(project, "actor").unwrap();
        }
        let journal = rusqlite::Connection::open(journal).unwrap();
        for [lost, _] in &children {
            let broken = "UPDATE executions SET record=json_set(record,'$.state','?','$._private_payload','?') WHERE id=?1";
            assert_eq!(journal.execute(broken, [lost]).unwrap(), 1);
        }
        drop(journal);

        let (runs, _pool) = test_runs_and_pool(dir.path());
        let runs = Arc::new(runs);
        assert_eq!(state(&runs, &children[0][1]), State::Failed);
        open(&one);
        // Sent by a request that found the project open before its interrupted runs were taken up.
        let parent = runs.service.engine.get(&children[1][1]).unwrap().invocation.parent;
        let next = accept(&runs, "next", &parent, Some(&one));
        resume_private(&runs, &one.project_id).unwrap();
        let ended = runs.service.engine.get(&children[1][1]).unwrap();
        assert_eq!(ended.state, State::Failed);
        assert!(ended.failure.unwrap().contains("preparation_interrupted"));
        assert_eq!(state(&runs, &parent), State::Failed, "its other interrupted runs are taken up too");
        assert_eq!(state(&runs, &next), State::Queued);
        open(&other);
        assert_eq!(state(&runs, &children[2][1]), State::Queued, "a closed project's wait for it");
    }
}
