//! What a run's send carries for its Hub: where its machine reads the Hub (the Hub's own word,
//! kept per Hub: in a dev or CI Hub it is not the origin this computer dials) and, signed in, a run
//! capability (cl-675) this computer's device key signs offline for the machine's workload key:
//! the checkpoints its unsettled runs name, their private releases, unversioned models it may read,
//! the models they publish into,
//! and the rental the machine is, for at most a day. The machine redeems it at the
//! Hub itself (AuthKit's jwt-bearer grant), again while its runs need it, and the Hub decides each
//! time, so nothing more comes from this computer and its sign-in never leaves it. A run that reads
//! only public releases carries none. Signed out, a run reads public releases at its Hub's origin; a
//! run that publishes needs the sign-in.
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::{LazyLock, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use ::api::hub::Credential;
use api::{
    calcifer::Reason,
    config::Origin,
    error::{Error, Kind},
    machine as v1,
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde_json::json;

use crate::{
    machines::{Machines, lock},
    rentals::{Hubs, hub_refusal, reason},
    store::{RunJournal, RunRow},
};

/// A capability's life for this account's own machines (local or rental): AuthKit's most.
/// The Hub ends it sooner at each redemption once its rental has ended.
const LIFETIME_S: u64 = 24 * 60 * 60;

/// Maximum capability life for a joined peer (`Trust::Peer`): tightly bounded to <= 1 h,
/// carrying exact checkpoint reads only (never `tensorhub_write` or model-wide
/// `tensorhub_model_read`) and tagged with the peer's pinned TLS fingerprint (`peer` claim).
const PEER_LIFETIME_S: u64 = 60 * 60;

/// How long a model release the Hub said is public is taken as public without asking again (cl-1172): every send asked the Hub,
/// a round trip to it before each run. An owner who makes it private since is heard at the next ask.
const PUBLIC_FOR: Duration = Duration::from_secs(10 * 60);

/// Each (Hub origin, model, version) the Hub said is a public release, and when.
static PUBLIC: LazyLock<Mutex<HashMap<(String, String, String), Instant>>> = LazyLock::new(Mutex::default);

/// What a send carries besides the spec the run was submitted with.
#[derive(Default)]
pub(crate) struct Access {
    pub hub: Option<v1::HubAccess>,
    pub providers: Option<v1::ProviderAccess>,
    /// What it was signed for, for this computer's own machine.
    needs: Needs,
}

/// Why a run cannot be sent now.
pub(crate) enum Denied {
    /// For good: the run fails with this.
    Refused(Reason),
    /// The Hub or the machine did not answer: try again.
    Unreachable(String),
    /// No connection to the Hub came about: try again, but for what this computer runs of what it holds (`Machines::access_here`).
    NoConnection(String),
}

impl Denied {
    /// `error`, a call's to the Hub at `origin`.
    fn by_hub(origin: &Origin, error: ::api::hub::Error) -> Self {
        let connected = !matches!(error, ::api::hub::Error::Unreached(_));
        let error = hub_refusal(origin, error);
        match error.kind {
            Kind::Unavailable if connected => Self::Unreachable(error.into_message()),
            Kind::Unavailable => Self::NoConnection(error.into_message()),
            _ => refused(error),
        }
    }

    fn message(self) -> String {
        match self {
            Self::Refused(reason) => reason.message,
            Self::Unreachable(message) | Self::NoConnection(message) => message,
        }
    }
}

/// What a Hub says of this computer's account there, read once per device key: a login as
/// another account (a new key) reads it again.
#[derive(Clone)]
pub(crate) struct Facts {
    key: String,
    account: String,
    /// The AuthKit user a capability is for (`sub`).
    user: String,
    /// What the Hub's tokens are for (RFC 9728): a capability's `aud`.
    resource: String,
    /// Where machines read the Hub.
    reads: String,
    /// Both where machines read it and its public origin: the Hub's other names.
    names: Vec<Origin>,
    /// The CA a machine trusts for the Hub when a private one signs it (a test Hub).
    ca_der: Vec<u8>,
    /// The orgs the account is a member of, and whether it is a platform admin: whose models' private
    /// commits it reads.
    orgs: Vec<String>,
    admin: bool,
    /// The Hub grants model reads (`tensorhub_model_read`, xs-173); one before it refuses a
    /// capability naming them.
    model_reads: bool,
}

impl Facts {
    /// The CA its machines trust it by, DER; empty for a Hub a public CA signs.
    pub(crate) fn ca(&self) -> &[u8] {
        &self.ca_der
    }

    /// Whether the account may hold private checkpoints of model `org/name`.
    fn reads_privately(&self, model: &str) -> bool {
        let org = model.split('/').next().unwrap_or_default();
        self.model_reads && (self.admin || org == self.account || self.orgs.iter().any(|o| o == org))
    }
}

/// The checkpoints, private releases and unversioned models runs read, and the models they publish into.
#[derive(Clone, Default)]
pub(crate) struct Needs {
    reads: BTreeSet<String>,
    models: BTreeSet<String>,
    writes: BTreeSet<String>,
    named_releases: BTreeSet<(String, String)>,
    release_reads: BTreeSet<ReleaseRead>,
}

/// The immutable release roots a machine may resolve, never an org-wide credential.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ReleaseRead {
    model: String,
    release: String,
    checkpoints: Vec<String>,
}

/// The models `spec` names, those of its warm set too.
fn choices(spec: &v1::RunSpec) -> impl Iterator<Item = &v1::ModelChoice> {
    let warm = spec.set.iter().flat_map(|set| &set.items).flat_map(|item| &item.models);
    spec.models.iter().chain(warm)
}

/// The words in `value` that may name a model or a LoRA, as a call takes them from its request: `[slot=]<ref>[:components][,strength]`.
/// Words with a space in them are text.
fn references(value: &serde_json::Value, found: &mut Vec<String>) {
    use serde_json::Value;
    match value {
        Value::String(text) => {
            let text = text.trim();
            let slot = |name: &str| name.trim().bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
            let text = text.split_once('=').filter(|(name, _)| slot(name)).map_or(text, |(_, rest)| rest.trim());
            let text = text.rsplit_once(',').filter(|(_, strength)| strength.trim().parse::<f64>().is_ok()).map_or(text, |(rest, _)| rest.trim());
            if !text.contains(char::is_whitespace) {
                found.push(::api::model_ref::components(text).0.to_owned());
            }
        }
        Value::Array(items) => items.iter().for_each(|item| references(item, found)),
        Value::Object(fields) => fields.values().for_each(|field| references(field, found)),
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Of `tokens`, those of the sites that `spec` names a model or a LoRA at, in its choices or its request (a rewrite's `checkpoint`
/// and `loras`). None: it names none there.
fn for_its_sources(tokens: &v1::ProviderAccess, spec: &v1::RunSpec) -> Option<v1::ProviderAccess> {
    use tensorfs::hf_remote::{Spec, parse};
    let mut given = v1::ProviderAccess::default();
    let mut asked = vec![];
    if let Some(request) = spec.payload.as_ref().and_then(|payload| serde_json::from_str(payload.get()).ok()) {
        references(&request, &mut asked);
    }
    let sources = choices(spec).flat_map(|choice| std::iter::once(&choice.source).chain(choice.adapters.iter().map(|adapter| &adapter.source)));
    for source in sources.chain(&asked) {
        match parse(source) {
            Ok(Spec::Hf { .. } | Spec::HfDataset { .. }) => given.huggingface.clone_from(&tokens.huggingface),
            Ok(Spec::Civitai { .. }) => given.civitai.clone_from(&tokens.civitai),
            Ok(Spec::Url(_) | Spec::Local(_)) | Err(_) => {}
        }
    }
    (given != v1::ProviderAccess::default()).then_some(given)
}

impl Needs {
    fn add(&mut self, spec: &v1::RunSpec) {
        for choice in choices(spec) {
            self.named_release(
                &choice.model,
                &choice.release,
                &choice.manifest,
                &choice.source,
            );
            for adapter in &choice.adapters {
                self.named_release(
                    &adapter.model,
                    &adapter.release,
                    &adapter.manifest,
                    &adapter.source,
                );
            }
            let adapters = choice
                .adapters
                .iter()
                .map(|adapter| (&adapter.model, &adapter.release, &adapter.manifest, &adapter.source));
            for (model, release, manifest, source) in
                std::iter::once((&choice.model, &choice.release, &choice.manifest, &choice.source)).chain(adapters)
            {
                if !model.starts_with("local/") && is_digest(manifest) {
                    self.reads.insert(manifest.clone());
                } else if release.is_empty() && manifest.is_empty() && source.is_empty()
                    && let Some(model) = model_name(model)
                {
                    self.models.insert(model);
                }
            }
        }
        if !destination(spec).is_empty() {
            self.writes.insert(destination(spec).to_owned());
        }
    }

    fn is_empty(&self) -> bool {
        self.reads.is_empty() && self.models.is_empty() && self.writes.is_empty() && self.release_reads.is_empty()
    }

    fn named_release(&mut self, model: &str, release: &str, checkpoint: &str, source: &str) {
        if !checkpoint.is_empty()
            || !source.is_empty()
            || release.is_empty()
            || release.eq_ignore_ascii_case("latest")
        {
            return;
        }
        if let Ok(model) = api::model_ref::ModelId::parse(model)
            && model.org != "local"
        {
            self.named_releases
                .insert((model.to_string(), release.to_owned()));
        }
    }

    /// Public pinned versions retain their anonymous machine-side resolution path. Only
    /// an owner's explicitly private version needs a frozen release-read authorization.
    async fn private_releases(
        &mut self,
        client: &::api::hub::Client,
        origin: &Origin,
    ) -> Result<(), Denied> {
        let mut requested: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (model, release) in &self.named_releases {
            requested.entry(model).or_default().push(release);
        }
        let failure = |error| Denied::by_hub(origin, error);
        let known = |model: &str, version: &str| {
            let key = (origin.to_string(), model.to_owned(), version.to_owned());
            lock(&PUBLIC).get(&key).is_some_and(|said| said.elapsed() < PUBLIC_FOR)
        };
        for (model, versions) in requested {
            if versions.iter().all(|version| known(model, version)) {
                continue;
            }
            let id = api::model_ref::ModelId::parse(model).map_err(refused)?;
            let public = match client.anonymous().get_model(&id.org, &id.name).await {
                Ok(card) => Some(card),
                Err(::api::hub::Error::Hub { status: 404, .. }) => None,
                Err(error) => return Err(failure(error)),
            };
            let (said_public, missing): (Vec<_>, Vec<_>) = versions.into_iter().partition(|version| {
                public.as_ref().is_some_and(|card| {
                    card.releases.iter().any(|release| {
                        release.visibility == api::model_ref::ReleaseVisibility::Public && same_version(&release.version, version)
                    })
                })
            });
            remember_public(origin, model, said_public);
            if missing.is_empty() {
                continue;
            }
            let owner = client.get_model(&id.org, &id.name).await.map_err(failure)?;
            for version in missing {
                if let Some(release) = owner.releases.iter().find(|release| {
                    release.visibility == api::model_ref::ReleaseVisibility::Private
                        && same_version(&release.version, version)
                }) {
                    let canonical = api::model_ref::ModelId::parse(&format!(
                        "{}/{}",
                        owner.model.org, owner.model.name
                    ))
                    .map_err(refused)?;
                    self.release_reads
                        .insert(ReleaseRead::of(&canonical.to_string(), release).map_err(refused)?);
                }
            }
        }
        Ok(())
    }

    /// Their RFC 9396 `authorization_details`, in one order: the same needs sign the same.
    fn details(&self) -> serde_json::Value {
        let reads = self
            .reads
            .iter()
            .map(|commit| json!({"type": "tensorhub_read", "commit": commit}));
        let writes = self
            .writes
            .iter()
            .map(|model| json!({"type": "tensorhub_write", "model": model}));
        let releases = self.release_reads.iter().map(|release| {
            json!({
                "type": "tensorhub_release_read", "model": release.model,
                "release": release.release, "checkpoints": release.checkpoints,
            })
        });
        let models = self.models.iter().map(|model| json!({"type": "tensorhub_model_read", "model": model}));
        reads.chain(releases).chain(models).chain(writes).collect()
    }
}

/// Trust classification of a machine when minting a Hub capability.
/// Unknown machines fail closed as `Peer(None)` so they never receive own-machine grants.
enum CapabilityTarget {
    Own,
    Peer(Option<String>),
}

impl Machines {
    /// The Hub access and provider tokens the send of `run` as `spec` carries. A run on this computer carries no sign-in, and its Hub isn't
    /// asked: what's here runs. Only when its machine lacks a model (`asked`) does the Hub say what it may read, as for an install, a
    /// publish or another machine.
    pub(crate) async fn access(&self, run: &RunRow, spec: &v1::RunSpec, asked: bool) -> Result<Access, Denied> {
        // The tokens are this account's own: only its own machines are given them, and only with a run that fetches from their sites.
        let own = run.machine.as_deref().is_some_and(|machine| matches!(self.capability_target(machine), CapabilityTarget::Own));
        let providers = self.providers.as_ref().filter(|_| own).and_then(|tokens| for_its_sources(tokens, spec));
        let here = run.machine.as_deref() == Some("local") && spec.tensorfs.is_none();
        if let Some(hub) = run.hub.as_ref().filter(|_| here && !asked && spec.kind == v1::RunKind::Call && destination(spec).is_empty()) {
            return Ok(Access { hub: Some(self.bare(hub, true)), providers, ..Default::default() });
        }
        let origin = match &run.hub {
            Some(hub) => Some(self.hubs.resolve(hub).await),
            None => None,
        };
        let Some(origin) = origin.filter(|origin| {
            // Signed out, a run reads public releases at its Hub's origin (lib's finish_spec).
            self.hubs.client(origin).is_ok() || !destination(spec).is_empty()
        }) else {
            return Ok(Access {
                providers,
                ..Default::default()
            });
        };
        if here {
            let mut needs = self.needs(&origin, "local", Some(run));
            needs.add(spec);
            let hub = self.access_here(&origin, needs.clone(), !destination(spec).is_empty()).await?;
            return Ok(Access { hub: Some(hub), providers, needs });
        }
        let facts = self.hubs.facts(&origin).await?;
        // An explicit endpoint's own TensorFS options get none.
        let capability = match (spec.tensorfs.is_none(), &run.machine) {
            (true, Some(machine)) => self.capability(&origin, &facts, machine, run, spec).await?,
            _ => String::new(),
        };
        Ok(Access {
            hub: Some(v1::HubAccess {
                origin: facts.reads,
                ca_der: facts.ca_der,
                capability,
                ..Default::default()
            }),
            providers,
            ..Default::default()
        })
    }

    /// Whether `access`, got for `run`, is signed for what all unsettled runs here need now, if it's signed at all.
    pub(crate) fn covers(&self, run: &RunRow, access: &Access) -> bool {
        let signed = access.hub.as_ref().is_some_and(|hub| !hub.capability.is_empty());
        let Some(origin) = run.hub.as_ref().filter(|_| signed) else { return true };
        let origin = self.hubs.known(origin).unwrap_or_else(|| origin.clone());
        let (now, then) = (self.needs(&origin, "local", Some(run)), &access.needs);
        now.reads.is_subset(&then.reads) && now.models.is_subset(&then.models) && now.writes.is_subset(&then.writes) && now.named_releases.is_subset(&then.named_releases)
    }

    /// The Hub access of what this computer's own machine downloads. What only a sign-in reads needs the Hub's word; if no connection comes
    /// about or the Hub refuses, as a login that has run out, the machine takes what's public and says what else is missing. A Hub that's
    /// busy is waited for, and so is any by what publishes.
    async fn access_here(&self, origin: &Origin, needs: Needs, publishes: bool) -> Result<v1::HubAccess, Denied> {
        let signed = async {
            let facts = self.hubs.facts(origin).await?;
            let capability = self.sign_capability(origin, &facts, "local", needs).await?;
            Ok(v1::HubAccess { origin: facts.reads, ca_der: facts.ca_der, capability, name: origin.to_string(), ..Default::default() })
        };
        match signed.await {
            Err(Denied::NoConnection(_) | Denied::Refused(_)) if !publishes => Ok(self.bare(origin, false)),
            signed => signed,
        }
    }

    /// `origin`'s Hub without a sign-in, asking no one; `signs`: if this computer has one, its machine may ask for it.
    fn bare(&self, origin: &Origin, signs: bool) -> v1::HubAccess {
        let hub = self.hubs.known(origin).unwrap_or_else(|| origin.clone());
        let facts = lock(&self.hubs.facts).get(&hub).cloned();
        let (reads, ca_der) = facts.map_or_else(|| (origin.to_string(), vec![]), |facts| (facts.reads, facts.ca_der));
        v1::HubAccess { origin: reads, ca_der, name: hub.to_string(), signs: signs && self.hubs.client(&hub).is_ok(), ..Default::default() }
    }

    /// The Hub access a machine's list (`PUT /v1/upcoming`, `/v1/prepare`) of `specs` at `hub` carries: what this computer's
    /// unsettled runs there and they read, signed for its workload key; signed out, or for this computer's own, the Hub's origin alone, as a run's.
    pub(crate) async fn list_access(&self, hub: &str, machine: &str, specs: &[v1::RunSpec]) -> Result<Option<v1::HubAccess>, String> {
        let origin = Origin::parse(hub).unwrap_or_else(|_| self.hubs.hub.clone());
        if machine == "local" {
            return Ok(Some(self.bare(&origin, false)));
        }
        let origin = self.hubs.resolve(&origin).await;
        if self.hubs.client(&origin).is_err() {
            return Ok(Some(v1::HubAccess { origin: origin.to_string(), ..Default::default() }));
        }
        let mut needs = self.needs(&origin, machine, None);
        specs.iter().for_each(|spec| needs.add(spec));
        let facts = self.hubs.facts(&origin).await.map_err(Denied::message)?;
        let capability = self.sign_capability(&origin, &facts, machine, needs).await.map_err(Denied::message)?;
        Ok(Some(v1::HubAccess { origin: facts.reads, ca_der: facts.ca_der, capability, ..Default::default() }))
    }

    /// The capability `run`, sent to `machine` as `spec`, reads and writes `origin` under: what this
    /// computer's unsettled runs there need, signed for the machine's workload key; empty when they
    /// need nothing private.
    async fn capability(
        &self,
        origin: &Origin,
        facts: &Facts,
        machine: &str,
        run: &RunRow,
        spec: &v1::RunSpec,
    ) -> Result<String, Denied> {
        let mut needs = self.needs(origin, machine, Some(run));
        needs.add(spec);
        self.sign_capability(origin, facts, machine, needs).await
    }

    /// Signs a Hub capability for `machine` covering `needs`, enforcing peer trust bounds:
    /// - `Trust::Peer` machines NEVER receive `tensorhub_write` or model-wide
    ///   `tensorhub_model_read`; they receive only exact checkpoint reads (`tensorhub_read` and
    ///   frozen `tensorhub_release_read` lane checkpoints), bounded to `PEER_LIFETIME_S` (<= 1 h),
    ///   and tagged with `"peer": <sha256:fingerprint>`.
    /// - `Trust::Own` machines retain own-machine lifetime and rental binding.
    async fn sign_capability(
        &self,
        origin: &Origin,
        facts: &Facts,
        machine: &str,
        mut needs: Needs,
    ) -> Result<String, Denied> {
        let target = self.capability_target(machine);
        match &target {
            CapabilityTarget::Own => {
                needs.models.retain(|model| facts.reads_privately(model));
            }
            CapabilityTarget::Peer(_) => {
                needs.writes.clear();
                needs.models.clear();
            }
        }
        let client = self.hubs.client(origin).map_err(refused)?;
        needs.private_releases(&client, origin).await?;
        if needs.is_empty() {
            return Ok(String::new());
        }
        let key = self.workload_key(machine).await?;
        let Credential::User(session) = client.credential() else {
            unreachable!("a signed-in client speaks as its user")
        };
        let now = now_s();
        let lifetime = match &target {
            CapabilityTarget::Own => LIFETIME_S,
            CapabilityTarget::Peer(_) => PEER_LIFETIME_S,
        };
        let mut claims = json!({
            "sub": facts.user, "aud": facts.resource, "cnf": {"jkt": key},
            "authorization_details": needs.details(), "iat": now, "exp": now + lifetime,
        });
        match target {
            CapabilityTarget::Own => {
                if let Some(rental) = self.rental_at(origin, machine) {
                    claims["rental"] = rental.into();
                }
            }
            CapabilityTarget::Peer(Some(peer)) => {
                claims["peer"] = peer.into();
            }
            CapabilityTarget::Peer(None) => {}
        }
        Ok(session.key().capability(&claims))
    }

    /// Classifies `machine` as `Own` or `Peer` (with its pinned TLS leaf fingerprint).
    /// Fails closed as `Peer(None)` if the machine row is missing or unreadable.
    fn capability_target(&self, machine: &str) -> CapabilityTarget {
        match self.store().machine(machine).ok().flatten() {
            Some(row) if !row.trust.is_peer() => CapabilityTarget::Own,
            Some(row) => CapabilityTarget::Peer(
                row.endpoint
                    .as_ref()
                    .map(|endpoint| api::ids::Digest::from_bytes(endpoint.pin).to_string()),
            ),
            None => CapabilityTarget::Peer(None),
        }
    }

    /// `machine`'s workload key, as its status last said it, else as it says it now.
    async fn workload_key(&self, machine: &str) -> Result<String, Denied> {
        if let Some(key) = self.seen_workload_key(machine) {
            return Ok(key);
        }
        let (_, link) = self
            .linked(machine)
            .map_err(|error| Denied::Unreachable(error.into_message()))?;
        let frame = link
            .status()
            .await
            .map_err(|error| Denied::Unreachable(error.to_string()))?;
        match frame.workload_key.is_empty() {
            false => Ok(frame.workload_key),
            true => Err(Denied::Unreachable(format!(
                "{machine} has not said its workload key yet"
            ))),
        }
    }

    /// The rental `machine` is at `origin`: its capability stands only while that rental does.
    fn rental_at(&self, origin: &Origin, machine: &str) -> Option<String> {
        let row = self.store().machine(machine).ok().flatten()?;
        let hub = Origin::parse(&row.hub).ok()?;
        (self.hubs.known(&hub).as_ref().unwrap_or(&hub) == origin)
            .then_some(row.rental_id)
            .flatten()
    }

    /// What this computer's unsettled runs on `machine` at `origin` need, but `except`'s.
    fn needs(&self, origin: &Origin, machine: &str, except: Option<&RunRow>) -> Needs {
        let mut needs = Needs::default();
        let runs = self.calcifer.each_store(|store|store.unsettled()).unwrap_or_default().into_iter().flatten().collect::<Vec<_>>();
        for row in runs
            .iter()
            .filter_map(|id| self.calcifer.run_store(id.as_str()).and_then(|store|store.run(id.as_str())).ok().flatten())
        {
            let here = row.machine.as_deref() == Some(machine)
                && row
                    .hub
                    .as_ref()
                    .is_some_and(|hub| self.hubs.known(hub).as_ref().unwrap_or(hub) == origin);
            if here && except.is_none_or(|except| except.id != row.id) {
                needs.add(&row.spec);
            }
        }
        needs
    }
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A Hub model's one spelling (`org/name`, `_/name` for a first-party one, lowercase) as a
/// capability names it; none for a `local/` alias or a name the Hub would not read.
fn model_name(text: &str) -> Option<String> {
    let text = text.to_ascii_lowercase();
    let (org, name) = text.split_once('/').unwrap_or(("_", &text));
    let slug = |s: &str| (1..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b));
    (org != "local" && (org == "_" || slug(org)) && slug(name)).then(|| format!("{org}/{name}"))
}

fn is_digest(text: &str) -> bool {
    text.strip_prefix("sha256:").is_some_and(|hex| {
        hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    })
}

impl Hubs {
    /// Returns this signed-in computer's stable AuthKit user identifier (`account.user_id`) at
    /// `origin`, consulting cached [`Facts`] for the active device key before calling
    /// `GET /v1/accounts/current`.
    pub(crate) async fn account_user_id(&self, origin: &Origin) -> Result<String, Error> {
        let client = self.client(origin)?;
        let Credential::User(session) = client.credential() else {
            return Err(Error::credential(
                "hub_credential",
                format!("this computer is not signed in to {origin}"),
            ));
        };
        let key = session.key().public_key();
        if let Some(user) = lock(&self.facts)
            .get(origin)
            .filter(|facts| facts.key == key && !facts.user.trim().is_empty())
            .map(|facts| facts.user.clone())
        {
            return Ok(user);
        }
        let account = client
            .get_current_account()
            .await
            .map_err(|e| hub_refusal(origin, e))?;
        let user_id = account.user_id.trim();
        if user_id.is_empty() {
            return Err(Error::new(
                Kind::Unavailable,
                "account_id_unavailable",
                format!("the Hub at {origin} did not return an account user_id"),
            ));
        }
        Ok(user_id.to_owned())
    }

    /// This computer's account at `origin` and where machines read it: read once per device
    /// key, so a login, logout or account switch is seen at the next run with no Hub read.
    pub(crate) async fn facts(&self, origin: &Origin) -> Result<Facts, Denied> {
        let client = self.client(origin).map_err(refused)?;
        let Credential::User(session) = client.credential() else {
            unreachable!("a signed-in client speaks as its user")
        };
        let key = session.key().public_key();
        if let Some(facts) = lock(&self.facts)
            .get(origin)
            .filter(|facts| facts.key == key)
        {
            return Ok(facts.clone());
        }
        let hub = |error| Denied::by_hub(origin, error);
        let account = client.get_current_account().await.map_err(hub)?;
        let environment = client
            .get_execution_environment()
            .await
            .map_err(hub)?
            .environment;
        let metadata = client
            .get_protected_resource_metadata()
            .await
            .map_err(hub)?;
        let model_reads = metadata.authorization_details_types_supported.iter().any(|t| t == "tensorhub_model_read");
        let names = [
            &environment.tensorhub_origin,
            &environment.tensorhub_public_origin,
        ];
        let facts = Facts {
            key,
            account: account.name,
            user: account.user_id,
            resource: metadata.resource,
            orgs: account.orgs,
            admin: account.admin,
            model_reads,
            names: names.iter().filter_map(|o| Origin::parse(o).ok()).collect(),
            reads: environment.tensorhub_origin,
            ca_der: environment
                .tensorhub_ca_der_b64url
                .and_then(|ca| URL_SAFE_NO_PAD.decode(ca.trim()).ok())
                .unwrap_or_default(),
        };
        lock(&self.facts).insert(origin.clone(), facts.clone());
        Ok(facts)
    }

    /// The Hub `origin` names: itself when it is the configured Hub or one whose facts were read
    /// (a run's), else the one whose machines read it there or whose public origin it is (a dev
    /// Hub this computer dials on loopback is read elsewhere), as the facts read so far say.
    pub(crate) fn known(&self, origin: &Origin) -> Option<Origin> {
        let facts = lock(&self.facts);
        if *origin == self.hub || facts.contains_key(origin) {
            return Some(origin.clone());
        }
        facts
            .iter()
            .find(|(_, facts)| facts.names.contains(origin))
            .map(|(hub, _)| hub.clone())
    }

    /// `origin`'s Hub, reading the configured Hub's facts when not read yet and the ones read so
    /// far do not name it; `origin` itself when none does.
    pub(crate) async fn resolve(&self, origin: &Origin) -> Origin {
        if let Some(hub) = self.known(origin) {
            return hub;
        }
        self.learn().await;
        self.known(origin).unwrap_or_else(|| origin.clone())
    }

    /// Reads the configured Hub's facts when this computer is signed in there and has not.
    pub(crate) async fn learn(&self) {
        if !lock(&self.facts).contains_key(&self.hub) {
            let _ = self.facts(&self.hub).await;
        }
    }

    /// An installation's Hub as a machine records it, as this computer names that Hub: the
    /// known Hub's origin, else its one spelling; local code's stays empty.
    pub(crate) fn named(&self, hub: &str) -> String {
        match Origin::parse(hub) {
            Ok(origin) => self.known(&origin).unwrap_or(origin).into(),
            Err(_) => hub.to_owned(),
        }
    }
}

/// The existing outbound Hub context also names public model defaults resolved later by
/// Engine. Copying its transport acquires no credential and makes no network call.
pub(crate) fn anonymous_tensorfs(spec: &v1::RunSpec) -> Option<v1::TensorFSOptions> {
    let hub = spec.hub.as_ref().filter(|hub| !hub.origin.is_empty())?;
    Some(v1::TensorFSOptions {
        endpoint: hub.origin.clone(),
        ca_der: hub.ca_der.clone(),
        ..Default::default()
    })
}

/// The Hub model a run publishes into; empty for none or a `local/` one.
fn destination(spec: &v1::RunSpec) -> &str {
    let destination = spec.weights_destination.trim_start_matches("model://");
    match destination.starts_with("local/") {
        true => "",
        false => destination,
    }
}

fn refused(error: Error) -> Denied {
    Denied::Refused(reason(error))
}

/// `versions` of `model` at `origin`, which the Hub said now are public releases (`PUBLIC`).
fn remember_public(origin: &Origin, model: &str, versions: Vec<&str>) {
    let now = Instant::now();
    let mut held = lock(&PUBLIC);
    held.retain(|_, said| said.elapsed() < PUBLIC_FOR);
    held.extend(versions.into_iter().map(|version| ((origin.to_string(), model.to_owned(), version.to_owned()), now)));
}

fn same_version(left: &str, right: &str) -> bool {
    left == right
        || left
            .parse::<pep440_rs::Version>()
            .ok()
            .zip(right.parse::<pep440_rs::Version>().ok())
            .is_some_and(|(left, right)| left == right)
}

impl ReleaseRead {
    fn of(model: &str, release: &::api::hub::types::ModelRelease) -> Result<Self, Error> {
        let checkpoints: BTreeSet<_> = release
            .lanes
            .values()
            .map(|lane| lane.checkpoint.clone())
            .collect();
        if checkpoints.is_empty() || checkpoints.iter().any(|id| !is_digest(id)) {
            return Err(Error::new(
                Kind::Validation,
                "private_release_incomplete",
                format!(
                    "{model}@{} has no complete checkpoint mapping",
                    release.version
                ),
            ));
        }
        Ok(Self {
            model: model.to_owned(),
            release: release.version.clone(),
            checkpoints: checkpoints.into_iter().collect(),
        })
    }
}

#[cfg(test)]
mod provider_tests {
    use super::*;
    use crate::store::{MachineRow, NewRun, Task, Trust};
    use ::api::calcifer::{Kind as RunKind, MachineKind, MachineState};

    #[tokio::test]
    async fn credentials_go_only_with_the_runs_that_need_them() {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let config: ::api::config::Config =
            serde_json::from_value(json!({"huggingface_token": "hf_test", "civitai_token": "civitai_test"})).unwrap();
        let machines = Machines::start_with_resume(calcifer.clone(), home, dir.path(), &config, false);
        let store = calcifer.maintenance_store();
        for (name, kind, trust) in [("rented", MachineKind::Rental, Trust::Own), ("friend", MachineKind::Peer, Trust::Peer)] {
            store
                .put_machine(&MachineRow {
                    name: name.into(), kind, trust, hub: String::new(), rental_id: None, endpoint: None,
                    key: dir.path().join("key"), state: MachineState::Ready, served: true, reason: None, tier: None,
                })
                .unwrap();
        }
        let model = |source: &str| v1::RunSpec { models: vec![v1::ModelChoice { source: source.into(), ..Default::default() }], ..Default::default() };
        let adapters = |sources: &[&str]| {
            let adapters = sources.iter().map(|source| v1::Adapter { source: (*source).into(), ..Default::default() }).collect();
            v1::RunSpec { models: vec![v1::ModelChoice { model: "author/model".into(), release: "1.0".into(), adapters, ..Default::default() }], ..Default::default() }
        };
        let warm = |spec: v1::RunSpec| {
            let set = v1::WarmSet { items: vec![v1::WarmItem { models: spec.models, ..Default::default() }] };
            v1::RunSpec { kind: v1::RunKind::Warm, set: Some(set), ..Default::default() }
        };
        let request = |payload: serde_json::Value| v1::RunSpec { payload: Some(v1::Json::parse(payload.to_string()).unwrap()), ..Default::default() };
        let (hf, civitai) = (("hf_test", ""), ("", "civitai_test"));
        for (at, (machine, spec, given)) in [
            (Some("rented"), v1::RunSpec::default(), None),
            (Some("rented"), adapters(&[]), None),
            (Some("rented"), model("https://example.com/huggingface.co/a.safetensors"), None),
            (Some("rented"), model("object://sha256:00/a.safetensors"), None),
            (Some("rented"), model("hf://author/gated"), Some(hf)),
            (Some("rented"), model("https://huggingface.co/author/gated"), Some(hf)),
            (Some("rented"), adapters(&["civitai://123"]), Some(civitai)),
            (Some("rented"), adapters(&["hf://author/gated/a.safetensors", "civitai://123"]), Some(("hf_test", "civitai_test"))),
            (Some("rented"), warm(adapters(&["civitai://123"])), Some(civitai)),
            (Some("rented"), request(json!({"prompt": "a fox", "checkpoint": "hf://author/gated"})), Some(hf)),
            (Some("rented"), request(json!({"prompt": "a fox", "checkpoint": "civitai://123:text_encoder"})), Some(civitai)),
            (Some("rented"), request(json!({"prompt": "a fox", "loras": ["author/lora@1.0", "model=civitai://123,0.8"]})), Some(civitai)),
            (Some("rented"), request(json!({"prompt": "a fox", "loras": ["hf://author/gated/a.safetensors, 0.5"]})), Some(hf)),
            (Some("rented"), request(json!({"prompt": "a poster that says https://huggingface.co/author/gated", "checkpoint": "author/model@1.0"})), None),
            (Some("rented"), request(json!({"prompt": {"text": "hf://author/gated in neon", "references": []}, "seed": 7})), None),
            (Some("friend"), request(json!({"checkpoint": "hf://author/gated"})), None),
            (Some("friend"), model("hf://author/gated"), None),
            // On no machine yet.
            (None, model("hf://author/gated"), None),
        ].into_iter().enumerate() {
            let key = format!("providers-{at}");
            let (mut run, _) = store
                .submit(&key, &key, NewRun {
                    project: None, id: ::api::ids::RunId::mint([at as u8 + 1; 12]), kind: RunKind::Call, target: "qwen4/ask".into(),
                    hub: None, machine: machine.map(str::to_owned), pinned: false, spec: spec.clone(),
                    out_dir: dir.path().to_owned(), warnings: vec![], inputs: vec![], wants: None, agreed: None, stays: vec![],
                    batch: String::new(), job: None, task: Task::None,
                })
                .unwrap();
            // Tokens an earlier send left in the request don't travel either.
            run.spec.providers = Some(v1::ProviderAccess::default());
            let sent = calcifer.sent_spec(&run, "", None).await.unwrap_or_else(|_| panic!("{machine:?}: denied"));
            let sent = sent.providers.as_ref().map(|sent| (sent.huggingface.as_str(), sent.civitai.as_str()));
            assert_eq!(sent, given, "{machine:?}: {:?} {:?}", spec.models, spec.payload);
        }
    }
}

#[cfg(test)]
mod here_tests {
    use super::*;

    /// cr-798: signed in, a run here is sent without a sign-in and without a word to the Hub. Only when its machine asks, as a model is
    /// missing, does the Hub say what it may read. One that refuses, as a login that has run out, or that no connection comes about to
    /// ends no run; one that's busy is waited for, and so is any by a publish.
    #[tokio::test]
    async fn a_run_on_this_computer_asks_its_hub_only_for_what_is_missing() {
        use axum::http::StatusCode;
        let asked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hub = async |says: StatusCode| {
            let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let (hub, asked) = (format!("http://{}", listen.local_addr().unwrap()), asked.clone());
            let answer = move || {
                asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                async move { (says, "{}") }
            };
            tokio::spawn(async move { axum::serve(listen, axum::Router::new().fallback(answer)).await.unwrap() });
            hub
        };
        let access = async |hub: &str, destination: &str, needs: bool| {
            let model = v1::ModelChoice { model: "author/model".into(), release: "1.0.0".into(), ..Default::default() };
            let (_dir, machines, run) = sends_here(hub, v1::RunSpec { models: vec![model], weights_destination: destination.into(), ..Default::default() });
            let before = asked.load(std::sync::atomic::Ordering::SeqCst);
            let sent = machines.access(&run, &run.spec, needs).await.map(|access| access.hub.unwrap());
            (sent.map(|sent| (sent.origin == hub, sent.capability.is_empty(), sent.signs)), asked.load(std::sync::atomic::Ordering::SeqCst) - before)
        };
        let none = "https://nobody-at-home.invalid";
        let (busy, refuses, gone) = (hub(StatusCode::SERVICE_UNAVAILABLE).await, hub(StatusCode::UNAUTHORIZED).await, hub(StatusCode::NOT_FOUND).await);
        for hub in [none, &busy, &refuses, &gone] {
            let (sent, knocks) = access(hub, "", false).await;
            assert_eq!((sent.unwrap_or_else(|denied| panic!("{}", denied.message())), knocks), ((true, true, true), 0), "{hub}");
        }
        for hub in [none, &refuses, &gone] {
            assert_eq!(access(hub, "", true).await.0.unwrap_or_else(|denied| panic!("{}", denied.message())), (true, true, false), "{hub}");
        }
        assert!(matches!(access(&busy, "", true).await.0, Err(Denied::Unreachable(_))));
        assert!(matches!(access(none, "author/upload", false).await.0, Err(Denied::NoConnection(_))), "a publish waits");
    }

    /// A Hub is called the same before its facts are read, afterwards, and with a sign-in, though machines read it elsewhere: what's
    /// downloaded under one of these is found under the others.
    #[tokio::test]
    async fn a_hub_has_one_name_whatever_address_it_is_read_at() {
        let hub = "https://nobody-at-home.invalid";
        let (_dir, machines, run) = sends_here(hub, v1::RunSpec::default());
        let sent = async |asked| machines.access(&run, &run.spec, asked).await.unwrap_or_else(|denied| panic!("{}", denied.message())).hub.unwrap();
        let before = sent(false).await;
        let origin = Origin::parse(hub).unwrap();
        let inside = "https://inside.invalid";
        knows(&machines, hub, inside);
        let (after, signed) = (sent(false).await, sent(true).await);
        assert_eq!([&before, &after, &signed].map(|sent| (sent.origin.as_str(), sent.name.clone())), [(hub, origin.to_string()), (inside, origin.to_string()), (inside, origin.to_string())]);
    }

    /// Two runs lack a model. What the first one's send carries was asked for before there was a second: sent as it is, after the second
    /// one's, it would take that one's model away again. It's asked for anew, and then has both.
    #[tokio::test]
    async fn what_a_send_carries_covers_the_runs_that_came_meanwhile() {
        let by_hash = |of: char| v1::RunSpec {
            models: vec![v1::ModelChoice { model: "author/model".into(), manifest: format!("sha256:{}", of.to_string().repeat(64)), ..Default::default() }], ..Default::default()
        };
        let hub = "https://nobody-at-home.invalid";
        let (_dir, machines, first) = sends_here(hub, by_hash('a'));
        knows(&machines, hub, hub);
        machines.record_test_frame("local", v1::StatusFrame { workload_key: "a-key".into(), ..Default::default() });
        let signed = async || machines.access(&first, &first.spec, true).await.unwrap_or_else(|denied| panic!("{}", denied.message()));
        let before = signed().await;
        assert!(machines.covers(&first, &before));
        let store = machines.calcifer.maintenance_store();
        store.submit("second", "second", here(hub, 2, by_hash('b'))).unwrap();
        assert!(!machines.covers(&first, &before));
        let after = signed().await;
        assert!(machines.covers(&first, &after));
        let reads = |access: &Access| {
            let claims = access.hub.as_ref().unwrap().capability.split('.').nth(1).unwrap().to_owned();
            let claims: serde_json::Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(claims).unwrap()).unwrap();
            claims["authorization_details"].as_array().unwrap().len()
        };
        assert_eq!((reads(&before), reads(&after)), (1, 2));
        // One without a sign-in takes nothing from another.
        assert!(machines.covers(&first, &machines.access(&first, &first.spec, false).await.unwrap_or_else(|denied| panic!("{}", denied.message()))));
    }

    /// `machines` read the facts of `hub`, which machines read at `reads`.
    fn knows(machines: &Machines, hub: &str, reads: &str) {
        let origin = Origin::parse(hub).unwrap();
        let client = machines.hubs.client(&origin).unwrap();
        let Credential::User(session) = client.credential() else { unreachable!() };
        let facts = Facts {
            key: session.key().public_key(), account: "author".into(), user: "author".into(), resource: String::new(), reads: reads.into(), names: vec![],
            ca_der: vec![], orgs: vec![], admin: false, model_reads: true,
        };
        lock(&machines.hubs.facts).insert(origin, facts);
    }

    /// The `nth` run of `spec` for this computer's own machine, at `hub`.
    fn here(hub: &str, nth: u8, spec: v1::RunSpec) -> crate::store::NewRun {
        crate::store::NewRun {
            project: None, id: ::api::ids::RunId::mint([nth; 12]), kind: ::api::calcifer::Kind::Call, target: "qwen4/ask".into(),
            hub: Some(Origin::parse(hub).unwrap()), machine: Some("local".into()), pinned: false, spec, out_dir: std::env::temp_dir(), warnings: vec![], inputs: vec![],
            wants: None, agreed: None, stays: vec![], batch: String::new(), job: None, task: crate::store::Task::None,
        }
    }

    /// A computer signed in at `hub`, and a run of `spec` for its own machine.
    fn sends_here(hub: &str, spec: v1::RunSpec) -> (tempfile::TempDir, std::sync::Arc<Machines>, RunRow) {
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let origin = Origin::parse(hub).unwrap();
        crate::runs::tests::signed_in(&home, &origin);
        let config = ::api::config::Config { hub_url: origin, ..Default::default() };
        let machines = Machines::start_with_resume(calcifer.clone(), home, dir.path(), &config, false);
        let store = calcifer.maintenance_store();
        let own = crate::store::MachineRow {
            name: "local".into(), kind: ::api::calcifer::MachineKind::Local, trust: crate::store::Trust::Own, hub: String::new(), rental_id: None, endpoint: None,
            key: dir.path().join("key"), state: ::api::calcifer::MachineState::Ready, served: true, reason: None, tier: None,
        };
        store.put_machine(&own).unwrap();
        let (run, _) = store.submit("run", "run", here(hub, 1, spec)).unwrap();
        (dir, machines, run)
    }

    /// Another call that just found no network doesn't hold up the end of a rental, which bills until its Hub hears of it.
    #[tokio::test]
    async fn the_end_of_a_rental_is_asked_for_right_after_a_failed_connection() {
        let listen = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hub = Origin::parse(&format!("http://{}", listen.local_addr().unwrap())).unwrap();
        let answer = || async { axum::http::StatusCode::SERVICE_UNAVAILABLE };
        let serving = tokio::spawn(async move { axum::serve(listen, axum::Router::new().fallback(answer)).await.unwrap() });
        let dir = tempfile::tempdir().unwrap();
        let home = platform::paths::Home::under(dir.path());
        home.open().unwrap();
        crate::runs::tests::signed_in(&home, &hub);
        let hubs = Hubs::new(&home, hub.clone());
        tensorfs::fetch::unreached(hub.as_str(), true);
        let others = hubs.client(&hub).unwrap().release_rental("rental-1", false).await;
        assert!(matches!(others, Err(::api::hub::Error::Unreached(_))));
        let ends = hubs.insisting(&hub).unwrap().release_rental("rental-1", false).await;
        assert!(matches!(ends, Err(::api::hub::Error::Hub { status: 503, .. })));
        serving.abort();
    }
}

#[cfg(test)]
mod release_read_tests {
    use super::*;

    #[test]
    fn private_release_authorization_freezes_all_lanes_without_granting_a_namespace() {
        let id = format!("sha256:{}", "a".repeat(64));
        let release: ::api::hub::types::ModelRelease =
            serde_json::from_value(json!({"version":"1.0.0", "visibility":"private", "lanes":{
                "f16":{"checkpoint":id,"header":{"sha256":"header","length":1}},
                "bf16":{"checkpoint":id,"header":{"sha256":"header","length":1}}
            }}))
            .unwrap();
        let mut needs = Needs::default();
        needs
            .release_reads
            .insert(ReleaseRead::of("author/model", &release).unwrap());
        assert_eq!(
            needs.details(),
            json!([{"type":"tensorhub_release_read", "model":"author/model", "release":"1.0.0", "checkpoints":[id]}])
        );
        assert!(needs.reads.is_empty());
        assert!(needs.writes.is_empty());
        assert!(same_version("1.0", "1.0.0"));
    }

    #[test]
    fn exact_checkpoints_local_names_and_provider_sources_need_no_named_release_scope() {
        let mut needs = Needs::default();
        needs.named_release("author/model", "1", "sha256:already-exact", "");
        needs.named_release("local/model", "1", "", "");
        needs.named_release("author/model", "1", "", "hf://author/model");
        assert!(needs.named_releases.is_empty());
    }

    #[test]
    fn local_base_model_does_not_hide_a_private_hub_lora() {
        let local_checkpoint = format!("sha256:{}", "b".repeat(64));
        let spec = v1::RunSpec {
            models: vec![v1::ModelChoice {
                model: "local/base".into(),
                manifest: local_checkpoint,
                adapters: vec![v1::Adapter {
                    model: "author/lora".into(),
                    release: "1.0".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut needs = Needs::default();
        needs.add(&spec);
        assert_eq!(
            needs.named_releases,
            BTreeSet::from([("author/lora".into(), "1.0".into())])
        );
        assert!(needs.reads.is_empty());
    }
}
