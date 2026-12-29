//! `/v1/account`: this computer's device key at each Hub. A key is enrolled by a code the Hub
//! emails (`codes`), kept in `~/.cozy/keys`, and signs every later call silently. An exported key
//! is answered to the client and kept nowhere here: it is another computer's own key, which that
//! computer installs (`PUT /v1/account/key`). Signing out revokes a key this computer enrolled; an
//! installed one may sign in elsewhere too, so it is only forgotten here.
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{
    Json,
    body::Bytes,
    extract::{
        Path, Query, State,
        rejection::{BytesRejection, QueryRejection},
    },
};
use ::api::hub::{Bearer, Client, Credential, DeviceKey, DeviceKeyFile, Enrollment, LEGACY_KEY_HINT, UserSession};
use api::{
    config::Origin,
    error::{Error, Kind},
    calcifer::hub::{Account, At, Code, CodeAnswer, CodeRequest, CodeStep, ExportedKey, KeyInstall, Naming, Proven, Purpose, SignedOut},
};

use super::{key, origin, refusal, signed_in};
use crate::api::{Api, Refusal, parse, refuse};

/// The label a Hub shows for this computer's key, and for an exported one.
const LABEL: &str = "cozy";
const EXPORT_LABEL: &str = "cozy-export";
/// How long a code waits for what arrived: the Hub's own last this long.
const WAITS: Duration = Duration::from_secs(600);
/// How many of a mailbox's codes an answer is tried on. Each miss spends the Hub's budget for guesses.
const TRIED: usize = 3;

/// The codes sent and not yet answered, by id.
#[derive(Default)]
pub(crate) struct Codes(Mutex<HashMap<String, Arc<Pending>>>);

struct Pending {
    hub: Origin,
    purpose: Purpose,
    enrollment: Enrollment,
    sent: Instant,
    /// The code the Hub answered with a step of its own (a refusal carrying `metadata`): the
    /// enrollment is still live there, and finishes with this code once the step is taken.
    stepped: Mutex<Option<String>>,
}

impl Pending {
    fn to(&self, hub: &Origin, purpose: Purpose, email: &str) -> bool {
        self.hub == *hub && self.purpose == purpose && self.enrollment.email().eq_ignore_ascii_case(email)
    }
}

impl Codes {
    fn keep(&self, pending: Pending) -> String {
        let id = format!("code-{}", hex::encode(crate::random()));
        let mut codes = self.0.lock().expect("codes");
        codes.retain(|_, waiting| waiting.sent.elapsed() < WAITS);
        codes.insert(id.clone(), Arc::new(pending));
        id
    }

    /// What's live for this mailbox and reason, newest first.
    fn sent_to(&self, hub: &Origin, purpose: Purpose, email: &str) -> Vec<(String, Arc<Pending>)> {
        let codes = self.0.lock().expect("codes");
        let live = codes.iter().filter(|(_, waiting)| waiting.sent.elapsed() < WAITS && waiting.to(hub, purpose, email));
        let mut found: Vec<_> = live.map(|(id, waiting)| (id.clone(), waiting.clone())).collect();
        found.sort_by_key(|(_, waiting)| waiting.sent.elapsed());
        found
    }

    /// `id`'s code, then the newest others to its mailbox: each email has its own, and someone holding two may type either.
    fn answers(&self, id: &str) -> Option<Vec<Arc<Pending>>> {
        let named = self.0.lock().expect("codes").get(id).filter(|waiting| waiting.sent.elapsed() < WAITS)?.clone();
        let others = self.sent_to(&named.hub, named.purpose, named.enrollment.email());
        let others = others.into_iter().filter(|(other, _)| other != id).map(|(_, waiting)| waiting);
        Some(std::iter::once(named).chain(others).take(TRIED).collect())
    }

    /// `pending`'s code reached a step: `id`, the one the client proved, now names it.
    fn step(&self, id: &str, pending: &Arc<Pending>, code: &str) {
        *pending.stepped.lock().expect("stepped") = Some(code.to_owned());
        self.0.lock().expect("codes").insert(id.to_owned(), pending.clone());
    }

    /// `id`'s code waiting on a step, and that code.
    fn stepping(&self, id: &str) -> Option<(Arc<Pending>, String)> {
        let pending = self.0.lock().expect("codes").get(id).filter(|waiting| waiting.sent.elapsed() < WAITS)?.clone();
        let code = pending.stepped.lock().expect("stepped").clone()?;
        Some((pending, code))
    }

    /// One answered settles every code to that mailbox for that reason.
    fn answered(&self, pending: &Pending) {
        let email = pending.enrollment.email();
        self.0.lock().expect("codes").retain(|_, waiting| !waiting.to(&pending.hub, pending.purpose, email));
    }
}

/// `GET /v1/account`: who this computer signs in as, its credit, and where to buy more.
pub(super) async fn show(
    State(api): State<Arc<Api>>,
    query: Result<Query<At>, QueryRejection>,
) -> Result<Json<Account>, Refusal> {
    let hub = origin(&api, query?.0.hub.as_deref())?;
    let key_path = hub.device_key(api.machines.hubs.home());
    match DeviceKey::inspect(&key_path) {
        DeviceKeyFile::Missing => return Ok(Json(Account::default())),
        DeviceKeyFile::LegacyEd25519 => {
            return Ok(Json(Account {
                key_refused: true,
                key_refused_reason: Some(LEGACY_KEY_HINT.into()),
                ..Account::default()
            }));
        }
        DeviceKeyFile::Unusable(_) => {
            return Ok(Json(Account { key_refused: true, ..Account::default() }));
        }
        DeviceKeyFile::Valid(_) => {}
    }
    let user = match signed_in(&api, &hub) {
        Ok(user) => user,
        Err(e) if e.0.kind == Kind::Credential => {
            return Ok(Json(Account { key_refused: true, ..Account::default() }));
        }
        Err(e) => return Err(e),
    };
    let named = match user.get_current_account().await.map_err(|e| refusal(&hub, e).0) {
        Ok(account) => Some(account),
        Err(e) if e.code == "account.name_required" => None,
        // Revoked from another computer.
        Err(e) if e.kind == Kind::Credential => {
            return Ok(Json(Account { key_refused: true, ..Account::default() }));
        }
        Err(e) => return Err(Refusal(e)),
    };
    let mut answer = accepted(&user);
    if let Some(account) = named {
        let credit = user.get_credit().await.map_err(|e| refusal(&hub, e))?.credit;
        answer.billing = Some(if credit.is_some() { "metered" } else { "unmetered" }.into());
        answer.balance_usd_micros = credit.map(|c| c.available_usd_micros);
        answer.buy_credits = Some(format!("{hub}/account"));
        answer.account = Some(account.name);
        answer.orgs = account.orgs;
    }
    Ok(Json(answer))
}

/// An accepted key's account, before its name and credit are read.
fn accepted(user: &Client) -> Account {
    let key = key(user);
    Account {
        logged_in: true,
        email: Some(key.email.clone()),
        device_key: Some(key.id.clone()),
        ..Account::default()
    }
}

/// The account a key just enrolled or installed signs in as: unnamed until `PUT
/// /v1/account/name`. No credit is read.
async fn enrolled(api: &Api, hub: &Origin) -> Result<Account, Refusal> {
    let user = signed_in(api, hub)?;
    let mut answer = accepted(&user);
    match user.get_current_account().await.map_err(|e| refusal(hub, e).0) {
        Ok(account) => {
            answer.account = Some(account.name);
            answer.orgs = account.orgs;
        }
        Err(e) if e.code == "account.name_required" => {}
        Err(e) => return Err(Refusal(e)),
    }
    Ok(answer)
}

/// `POST /v1/account/codes`: the Hub emails a code proving the mailbox; its id finishes it.
pub(super) async fn send_code(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Code>, Refusal> {
    let ask: CodeRequest = parse(&body?)?;
    let hub = origin(&api, ask.hub.as_deref())?;
    let anonymous = api.machines.hubs.anonymous(&hub).map_err(Refusal)?;
    let email = ask.email.as_deref().map(str::trim).filter(|e| !e.is_empty());
    // Proves the mailbox of the key this computer holds.
    let session = match ask.purpose {
        Purpose::SignOutEverywhere => {
            Some(UserSession::open(&hub, api.machines.hubs.home(), || crate::rentals::login(&hub)).map_err(Refusal)?)
        }
        Purpose::SignIn | Purpose::Export => None,
    };
    let email = match (&session, email) {
        (Some(session), _) => session.key().email.clone(),
        (None, Some(email)) => email.to_owned(),
        (None, None) => return Err(refuse(Kind::Usage, "email_required", "Enter your account's email so Cozy can send you a code.")),
    };
    let label = if ask.purpose == Purpose::Export { EXPORT_LABEL } else { LABEL };
    let enrollment = match Enrollment::begin(&anonymous, &email, label, session.as_ref().map(UserSession::key)).await {
        Ok(enrollment) => enrollment,
        Err(e) => {
            // Asked again too soon is an answer, not a refusal: the code already out still works, and the Hub's wait says
            // when it sends another, which a client counts down.
            let wait = e.stated_wait().map(|wait| wait.as_secs());
            let id = (api.codes.sent_to(&hub, ask.purpose, &email).into_iter().next()).map(|(id, _)| id);
            if !matches!(e, ::api::hub::Error::Hub { status: 429, .. }) || (id.is_none() && wait.is_none()) {
                return Err(refusal(&hub, e));
            }
            return Ok(Json(Code { id, email, retry_after_s: wait }));
        }
    };
    let id = api.codes.keep(Pending { hub, purpose: ask.purpose, enrollment, sent: Instant::now(), stepped: Mutex::default() });
    Ok(Json(Code { id: Some(id), email, retry_after_s: None }))
}

/// The Hub's word that this isn't the code: 401, which isn't this computer's sign-in failing.
fn wrong_code(error: &::api::hub::Error) -> bool {
    matches!(error, ::api::hub::Error::Hub { status: 401, code, .. } if code == "invalid_code" || code == "code_expired")
}

/// `POST /v1/account/codes/{id}`: what arrived, which does what the code was sent for. Either of
/// two emails' codes works, and a wrong one leaves them waiting.
pub(super) async fn prove(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Proven>, Refusal> {
    let CodeAnswer { code } = parse(&body?)?;
    let waiting = api.codes.answers(&id).ok_or_else(|| {
        Refusal(Error::not_found("code_not_found", "Cozy isn't waiting for that code anymore.").remedy("Ask for a new code."))
    })?;
    let (hub, purpose) = (waiting[0].hub.clone(), waiting[0].purpose);
    let anonymous = api.machines.hubs.anonymous(&hub).map_err(Refusal)?;
    for pending in &waiting {
        match pending.enrollment.finish(&anonymous, &code).await {
            Ok((key, bearer)) => {
                api.codes.answered(pending);
                return to_its_end(async move { finished(&api, &hub, purpose, key, bearer).await }).await;
            }
            Err(e) if wrong_code(&e) => {}
            Err(e) => return Err(stepped(&api, &id, pending, &code, e)),
        }
    }
    Err(Refusal(
        Error::new(Kind::Validation, "code_wrong", "That code isn't right.").remedy("Use the code from your latest email, or ask for another."),
    ))
}

/// `POST /v1/account/codes/{id}/step`: the step a Hub named, refusing `id`'s code with its details, sent
/// under AuthKit's mount as asked; then that code again, which finishes as `prove` does.
pub(super) async fn step(
    State(api): State<Arc<Api>>,
    Path(id): Path<String>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Proven>, Refusal> {
    let CodeStep { path, body } = parse(&body?)?;
    let plain = |segment: &str| !segment.is_empty() && segment.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_');
    if !path.split('/').all(plain) {
        return Err(refuse(Kind::Validation, "step_path_invalid", format!("{path:?} isn't a sign-in step Cozy can send.")));
    }
    let (pending, code) = api.codes.stepping(&id).ok_or_else(|| {
        Refusal(Error::not_found("code_not_found", "Cozy isn't waiting on a sign-in step for that code.").remedy("Ask for a new code."))
    })?;
    let anonymous = api.machines.hubs.anonymous(&pending.hub).map_err(Refusal)?;
    anonymous.authkit_step(&path, &body).await.map_err(|e| refusal(&pending.hub, e))?;
    match pending.enrollment.finish(&anonymous, &code).await {
        Ok((key, bearer)) => {
            api.codes.answered(&pending);
            to_its_end(async move { finished(&api, &pending.hub, pending.purpose, key, bearer).await }).await
        }
        Err(e) => Err(stepped(&api, &id, &pending, &code, e)),
    }
}

/// A refusal of a code that names a step of the Hub's own (one with `metadata`) leaves the
/// enrollment waiting on it, under `id`.
fn stepped(api: &Api, id: &str, pending: &Arc<Pending>, code: &str, error: ::api::hub::Error) -> Refusal {
    if matches!(&error, ::api::hub::Error::Hub { metadata: Some(_), .. }) {
        api.codes.step(id, pending, code);
    }
    refusal(&pending.hub, error)
}

/// What a finished code does: keeps this computer's key, answers an exported one, or signs out
/// every other key.
async fn finished(api: &Api, hub: &Origin, purpose: Purpose, key: DeviceKey, bearer: Bearer) -> Result<Proven, Refusal> {
    Ok(match purpose {
        Purpose::SignIn => {
            keep(api, hub, &key, Some(&bearer)).await?;
            Proven::SignIn(enrolled(api, hub).await?)
        }
        Purpose::Export => Proven::Export(ExportedKey {
            email: key.email.clone(),
            device_key: key.id.clone(),
            key: String::from_utf8(key.document()).expect("a key is JSON"),
        }),
        Purpose::SignOutEverywhere => {
            let proven = api.machines.hubs.anonymous(hub).map_err(Refusal)?.with(Credential::Bearer(bearer.token)).at_once(false);
            proven.revoke_other_device_keys().await.map_err(|e| refusal(hub, e))?;
            Proven::SignOutEverywhere(erase(api, hub, true).await?)
        }
    })
}

/// `PUT /v1/account/name`: names the account a new key signs in as.
pub(super) async fn name(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Account>, Refusal> {
    let Naming { hub, name } = parse(&body?)?;
    let hub = origin(&api, hub.as_deref())?;
    let user = signed_in(&api, &hub)?;
    let account = user.register_account(name.trim()).await.map_err(|e| refusal(&hub, e))?;
    let mut answer = accepted(&user);
    answer.account = Some(account.name);
    answer.orgs = account.orgs;
    Ok(Json(answer))
}

/// `PUT /v1/account/key`: an exported key becomes this computer's at its Hub, proven by naming
/// its account. It is kept as installed: signing out here never revokes it.
pub(super) async fn install(
    State(api): State<Arc<Api>>,
    body: Result<Bytes, BytesRejection>,
) -> Result<Json<Account>, Refusal> {
    let KeyInstall { hub, key } = parse(&body?)?;
    let hub = origin(&api, hub.as_deref())?;
    let mut key = DeviceKey::read(key.as_bytes(), "the key").map_err(|e| refusal(&hub, e))?;
    key.installed = true;
    if key.hub.trim_end_matches('/') != hub.as_str().trim_end_matches('/') {
        return Err(refuse(Kind::Usage, "key_other_hub", format!("That key is for {}, not {hub}.", key.hub)));
    }
    to_its_end(async move {
        keep(&api, &hub, &key, None).await?;
        enrolled(&api, &hub).await
    })
    .await
}

/// `DELETE /v1/account`: this computer's key, erased here, and revoked at the Hub when this
/// computer enrolled it.
pub(super) async fn sign_out(
    State(api): State<Arc<Api>>,
    query: Result<Query<At>, QueryRejection>,
) -> Result<Json<SignedOut>, Refusal> {
    let hub = origin(&api, query?.0.hub.as_deref())?;
    to_its_end(async move { erase(&api, &hub, false).await }).await
}

/// Signing in or out, once begun, goes on to its end when its caller leaves.
async fn to_its_end<T: Send + 'static>(work: impl Future<Output = Result<T, Refusal>> + Send + 'static) -> Result<Json<T>, Refusal> {
    tokio::spawn(work).await.map_err(|e| Refusal(Error::internal("account_task", e.to_string())))?.map(Json)
}

/// Erases this computer's key, whatever the Hub answers. A key this computer enrolled is revoked at
/// the Hub too: no other computer holds it. One installed from a file (`cozy login --key`) may
/// sign in elsewhere (CI jobs share one exported key; a copied key is another computer's), so it
/// is revoked only when signing out everywhere.
async fn erase(api: &Api, hub: &Origin, everywhere: bool) -> Result<SignedOut, Refusal> {
    enum RevokeOutcome {
        Confirmed,
        Failed(::api::hub::Error),
        InstalledSkipped,
        UnusableLocal,
    }

    let home = api.machines.hubs.home();
    let mut out = SignedOut {
        email: None,
        everywhere: false,
        hub: hub.to_string(),
        notes: vec![],
        status: "not signed in".into(),
    };
    let key_path = hub.device_key(home);
    let bearer_path = hub.bearer(home);
    if !key_path.exists() {
        let _ = std::fs::remove_file(&bearer_path);
        api.machines.account_signed_out(hub).await;
        return Ok(out);
    }
    let user = match signed_in(api, hub) {
        // Asked once, as its key goes here either way: tried even if no connection came about a moment ago.
        Ok(user) => Some(user.at_once(false)),
        // Retired legacy Ed25519 or corrupted local key: erase local files cleanly without failing.
        Err(e) if e.0.kind == Kind::Credential => None,
        Err(e) => return Err(e),
    };
    // The file goes first, so no new connection is made with the key. The rentals still take it over the ones there are, to lock what's
    // open on them, until the Hub revokes it.
    let erased = std::fs::remove_file(&key_path);
    let unlocked = match &erased {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => vec![],
        _ => api.machines.account_signed_out(hub).await,
    };
    let (email, outcome) = match user {
        Some(user) => {
            let key = key(&user);
            let email = Some(key.email.clone());
            let outcome = match everywhere || !key.installed {
                true => match user.revoke_sign_in_key(&key.id).await {
                    Ok(()) => RevokeOutcome::Confirmed,
                    Err(e) => RevokeOutcome::Failed(e),
                },
                false => RevokeOutcome::InstalledSkipped,
            };
            (email, outcome)
        }
        None => (None, RevokeOutcome::UnusableLocal),
    };
    for (path, erased) in [(&key_path, erased), (&bearer_path, std::fs::remove_file(&bearer_path))] {
        if let Err(e) = erased
            && e.kind() != std::io::ErrorKind::NotFound
        {
            return Err(refuse(Kind::Internal, "key_unremovable", format!("Cozy couldn't delete this computer's key at {}: {e}.", path.display())));
        }
    }
    out.notes.extend(unlocked.iter().map(|name| {
        format!(
            "Cozy couldn't reach {name} to lock your open project there. {name} locks it by itself once it notices that this \
             computer is gone, and when nothing runs in it any more."
        )
    }));
    match outcome {
        RevokeOutcome::Failed(e) => {
            let code = refusal(hub, e).0.into_code();
            out.notes.push(format!("The Hub at {hub} didn't confirm it revoked this computer's key ({code}), but Cozy deleted the key here."));
        }
        RevokeOutcome::InstalledSkipped => out.notes.push(
            "This computer's key was added by hand, so Cozy forgot it here but didn't revoke it, and another computer \
             can still sign in with it. Sign out everywhere to revoke every key."
                .into(),
        ),
        RevokeOutcome::UnusableLocal => {
            out.notes.push("Removed expired or unreadable local device key.".into());
        }
        RevokeOutcome::Confirmed => {}
    }
    out.email = email;
    out.everywhere = everywhere;
    out.status = "signed out".into();
    Ok(out)
}

/// Keeps `key` as this computer's at `hub`, with the Bearer its enrollment minted (none for an
/// installed key: its first call mints one).
async fn keep(api: &Api, hub: &Origin, key: &DeviceKey, bearer: Option<&Bearer>) -> Result<(), Refusal> {
    let home = api.machines.hubs.home();
    let unwritable = |e: String| Refusal(Error::new(Kind::Internal, "key_unwritable", e));
    platform::durable::private_dir(&home.keys()).map_err(|e| unwritable(e.to_string()))?;
    // Remove any stale bearer before replacing the device key so a legacy key's bearer never lingers.
    if let Err(e) = std::fs::remove_file(hub.bearer(home))
        && e.kind() != std::io::ErrorKind::NotFound
    {
        return Err(unwritable(e.to_string()));
    }
    key.save(&hub.device_key(home)).map_err(|e| refusal(hub, e))?;
    if let Some(bearer) = bearer {
        let bytes = serde_json::to_vec(bearer).expect("a bearer serializes");
        platform::durable::replace(&hub.bearer(home), &bytes, 0o600)
            .map_err(|e| unwritable(e.to_string()))?;
    }
    api.machines.account_signed_in(hub).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
    use serde_json::json;

    fn test_api(root: &std::path::Path, hub_url: &str) -> (Arc<Api>, Origin) {
        let home = platform::paths::Home::under(root);
        home.open().unwrap();
        let calcifer = crate::Calcifer::open(&home.calcifer()).unwrap();
        let hub = Origin::parse(hub_url).unwrap();
        let mut cfg = ::api::config::Config::default();
        cfg.hub_url = hub.clone();
        let machines = crate::machines::Machines::start_with_resume(
            calcifer.clone(),
            home,
            root,
            &cfg,
            false,
        );
        let api = Api::new(calcifer, machines, "account-test");
        (api, hub)
    }

    fn sample_mldsa65_device_key(hub: &Origin, id: &str) -> DeviceKey {
        let kp = ::api::machine::capability::MlDsa65Keypair::generate().unwrap();
        let pkcs8 = kp.to_pkcs8().unwrap();
        let raw = serde_json::to_vec(&json!({
            "version": 2,
            "algorithm": "ml-dsa-65",
            "hub": hub.as_str(),
            "email": "alice@example.com",
            "device_key_id": id,
            "private_key": URL_SAFE_NO_PAD.encode(pkcs8.as_slice()),
        }))
        .unwrap();
        DeviceKey::read(&raw, "test-mldsa65").unwrap()
    }

    fn legacy_v1_device_key_bytes(hub: &Origin) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "version": 1,
            "hub": hub.as_str(),
            "email": "alice@example.com",
            "device_key_id": "dk_legacy_ed25519",
            "private_key": URL_SAFE_NO_PAD.encode([0x42u8; 32]),
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn show_treats_legacy_ed25519_and_corrupted_keys_as_signed_out_with_hint() {
        let dir = tempfile::tempdir().unwrap();
        let (api, hub) = test_api(dir.path(), "https://hub.example");
        let home = api.machines.hubs.home();
        std::fs::create_dir_all(home.keys()).unwrap();

        // Missing key -> signed out, no refusal.
        let missing = show(State(api.clone()), Ok(Query(At { hub: Some(hub.to_string()) })))
            .await
            .unwrap()
            .0;
        assert!(!missing.logged_in);
        assert!(!missing.key_refused);
        assert!(missing.key_refused_reason.is_none());

        // Legacy v1 Ed25519 key -> signed out with upgrade hint (never crashes with hub_credential).
        std::fs::write(hub.device_key(home), legacy_v1_device_key_bytes(&hub)).unwrap();
        let legacy = show(State(api.clone()), Ok(Query(At { hub: Some(hub.to_string()) })))
            .await
            .unwrap()
            .0;
        assert!(!legacy.logged_in);
        assert!(legacy.key_refused);
        assert_eq!(legacy.key_refused_reason.as_deref(), Some(LEGACY_KEY_HINT));
        assert!(!DeviceKey::is_valid_on_disk(&hub.device_key(home)));

        // Corrupted key file -> signed out with key_refused, never crashes.
        std::fs::write(hub.device_key(home), b"{not-json").unwrap();
        let corrupt = show(State(api.clone()), Ok(Query(At { hub: Some(hub.to_string()) })))
            .await
            .unwrap()
            .0;
        assert!(!corrupt.logged_in);
        assert!(corrupt.key_refused);
        assert!(corrupt.key_refused_reason.is_none());

        api.machines.close();
    }

    #[tokio::test]
    async fn keep_replaces_legacy_ed25519_key_removes_stale_bearer_and_clears_signed_out() {
        let dir = tempfile::tempdir().unwrap();
        let (api, hub) = test_api(dir.path(), "https://hub.example");
        let home = api.machines.hubs.home();
        std::fs::create_dir_all(home.keys()).unwrap();

        // Seed legacy v1 Ed25519 key + stale bearer + cached signed_out state in Calcifer.
        std::fs::write(hub.device_key(home), legacy_v1_device_key_bytes(&hub)).unwrap();
        std::fs::write(hub.bearer(home), br#"{"token":"stale","expires":9999999999,"device_key_id":"dk_legacy_ed25519"}"#).unwrap();
        api.machines.hubs.mark_signed_out(hub.as_str());
        assert!(api.machines.hubs.listing().2.contains(&hub.to_string()));

        // Saving a fresh ML-DSA-65 key with no bearer overwrites the legacy key, deletes the
        // stale bearer, and immediately clears cached `signed_out` without restarting Calcifer.
        let fresh = sample_mldsa65_device_key(&hub, "dk_mldsa65_fresh");
        keep(&api, &hub, &fresh, None).await.unwrap();
        assert!(!hub.bearer(home).exists(), "stale legacy bearer must be removed");
        assert!(DeviceKey::is_valid_on_disk(&hub.device_key(home)));
        assert_eq!(DeviceKey::load(&hub.device_key(home)).unwrap().id, "dk_mldsa65_fresh");
        assert!(
            !api.machines.hubs.listing().2.contains(&hub.to_string()),
            "signed_out must clear immediately after login without restarting Calcifer"
        );

        // Saving with a fresh bearer writes the new bearer for the ML-DSA-65 key.
        let new_bearer = Bearer {
            token: "tok_mldsa65".into(),
            expires: 9_999_999_999,
            device_key_id: "dk_mldsa65_fresh".into(),
        };
        keep(&api, &hub, &fresh, Some(&new_bearer)).await.unwrap();
        let stored_bearer: Bearer =
            serde_json::from_slice(&std::fs::read(hub.bearer(home)).unwrap()).unwrap();
        assert_eq!(stored_bearer.token, "tok_mldsa65");
        assert_eq!(stored_bearer.device_key_id, "dk_mldsa65_fresh");

        api.machines.close();
    }

    #[tokio::test]
    async fn erase_removes_legacy_ed25519_key_and_stale_bearer_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let (api, hub) = test_api(dir.path(), "https://hub.example");
        let home = api.machines.hubs.home();
        std::fs::create_dir_all(home.keys()).unwrap();

        std::fs::write(hub.device_key(home), legacy_v1_device_key_bytes(&hub)).unwrap();
        std::fs::write(hub.bearer(home), b"stale").unwrap();

        let out = erase(&api, &hub, false).await.unwrap();
        assert_eq!(out.status, "signed out");
        assert!(!hub.device_key(home).exists());
        assert!(!hub.bearer(home).exists());
        assert!(api.machines.hubs.listing().2.contains(&hub.to_string()));

        api.machines.close();
    }

    /// Signing out locks the projects open on a rental another computer ordered over the connection it has, before the Hub revokes its key.
    /// A rental that doesn't answer doesn't hold it up, and is named.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn signing_out_locks_open_projects_before_the_connection_ends() {
        use crate::project::vault::{locking_tests, note_remote_scope_used, worker_scope_for_project};
        use std::sync::atomic::Ordering;

        let _serial = locking_tests::VAULT_TEST_SERIAL.lock().await;
        let rental = crate::rentals::tests::Elsewhere::new().await;
        let dir = tempfile::tempdir().unwrap();
        let (api, hub) = test_api(dir.path(), rental.hub.as_str());
        let vault = locking_tests::open_test_vault(&api, dir.path(), "signed-out", "a passphrase");

        for answers in [true, false] {
            let key = rental.sign_in(api.machines.hubs.home());
            rental.admit(&key);
            api.machines.account_signed_in(&hub).await;
            api.machines.list_hubs().await;
            assert!(api.calcifer.link("ryuk").unwrap().unwrap().status().await.is_ok());
            note_remote_scope_used(&worker_scope_for_project(&vault.root).unwrap(), rental.pin, "project:film");
            rental.silent.store(!answers, Ordering::Release);
            rental.calls.lock().unwrap().clear();

            let out = erase(&api, &hub, false).await.unwrap();
            assert_eq!(out.status, "signed out");
            assert!(!hub.device_key(api.machines.hubs.home()).exists());
            assert_eq!(out.notes.iter().any(|note| note.contains("ryuk")), !answers, "{:?}", out.notes);
            let calls = rental.calls.lock().unwrap().clone();
            let at = |what: &str| calls.iter().position(|(call, _)| call.starts_with(what)).unwrap_or_else(|| panic!("no {what} in {calls:?}"));
            let lock = at("POST /v1/vault-scopes/");
            assert!(lock < at("revoked"), "{calls:?}");
            assert_eq!(calls[lock].1.as_ref(), Some(&key));
            rental.silent.store(false, Ordering::Release);
        }

        // An unlock is under way, and its caller leaves while the rental is asked: signing out still revokes the key, and signing in follows the rentals again.
        let sent = |what: &str, signer: Option<&String>| rental.calls.lock().unwrap().iter().any(|(call, by)| call == what && by.as_ref() == signer);
        for signs_in in [false, true] {
            let old = rental.sign_in(api.machines.hubs.home());
            rental.admit(&old);
            api.machines.account_signed_in(&hub).await;
            assert!(api.calcifer.link("ryuk").unwrap().unwrap().status().await.is_ok());
            rental.calls.lock().unwrap().clear();
            let scoped = api.calcifer.link("ryuk").unwrap().unwrap().with_project_scope(worker_scope_for_project(&vault.root));
            let opening = tokio::spawn(async move { scoped.runs(u64::MAX, 1).await.map(|_| ()) });
            let unlock = || rental.calls.lock().unwrap().iter().find(|(call, _)| call.ends_with("/unlock")).map(|(call, _)| call.clone());
            rental.soon("no unlock was sent", || unlock().is_some()).await;
            let lock = unlock().unwrap().replace("/unlock", "/lock");
            rental.silent.store(true, Ordering::Release);

            let new = sample_mldsa65_device_key(&hub, "dk_new");
            let body = json!({"hub": hub.as_str(), "key": String::from_utf8(new.document()).unwrap()}).to_string();
            let (state, at) = (State(api.clone()), At { hub: Some(hub.to_string()) });
            let caller = match signs_in {
                true => tokio::spawn(async move { install(state, Ok(body.into())).await.map(|_| ()) }),
                false => tokio::spawn(async move { sign_out(state, Ok(Query(at))).await.map(|_| ()) }),
            };
            rental.soon("it didn't begin", || DeviceKey::load(&hub.device_key(api.machines.hubs.home())).ok().is_none_or(|key| key.public_key() != old)).await;
            rental.soon("what an unlock under way opened isn't locked", || sent(&lock, Some(&old))).await;
            caller.abort();
            assert!(caller.await.err().is_some_and(|e| e.is_cancelled()), "it was done before its caller left");
            if signs_in {
                rental.admit(&new.public_key());
            }
            rental.silent.store(false, Ordering::Release);
            assert!(opening.await.unwrap().is_err());
            match signs_in {
                true => rental.soon("the rental isn't followed again", || sent("GET /v1/status", Some(&new.public_key()))).await,
                false => rental.soon("the key wasn't revoked", || sent("revoked", None) && !hub.bearer(api.machines.hubs.home()).exists()).await,
            }
        }
        api.machines.close();
    }
}
