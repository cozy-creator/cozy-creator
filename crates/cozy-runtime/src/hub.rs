//! Hub access (th-245). A run reads its Hub's package catalog anonymously, and its models through
//! TensorFS's distribution `Endpoint` (`origin`) under its signer's run capability when its request
//! carried one (cl-675: a workload token bound to this machine's key), or anonymously without one. A
//! machine never holds an account's sign-in.
use base64::Engine as _;
use ::api::hub::{workload::WorkloadKey, Credential};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::watch;
use tensorfs::{
    err::{refuse, Code},
    fetch::{Backoff, HeaderMap, Request, TokenProvider},
};

use crate::stop::Stop;

pub(crate) use ::api::hub::types;

/// `scheme://host:port`, lowercase, default port spelled: one key per origin.
pub(crate) fn origin_key(origin: &str) -> Option<String> {
    let origin = origin.trim_end_matches('/');
    let (scheme, rest) = origin.split_once("://")?;
    let scheme = scheme.to_ascii_lowercase();
    if rest.is_empty() || rest.contains(['/', '?', '#', '@']) {
        return None;
    }
    let (host, port) = match rest.rsplit_once(':') {
        Some((host, port)) if !port.contains(']') => (host, Some(port.parse::<u16>().ok()?)),
        _ => (rest, None),
    };
    let port = match (port, scheme.as_str()) {
        (Some(port), _) => port,
        (None, "https") => 443,
        (None, "http") => 80,
        _ => return None,
    };
    Some(format!("{scheme}://{}:{port}", host.to_ascii_lowercase()))
}

/// A public HTTPS origin, or an origin this machine's operator explicitly declared local
/// (`local_origins`, `hub_url`, or `TENSORHUB_ORIGIN`): never a loopback, private, link-local, or
/// metadata origin a request names on its own.
pub(crate) fn valid_origin(origin: &str) -> bool {
    origin_key(origin).is_some() && tensorfs::fetch::check_origin(origin).is_ok()
}

/// The origin of an absolute URL: everything before its path.
fn origin_of(url: &str) -> &str {
    let after = url.find("://").map_or(0, |at| at + 3);
    url[after..]
        .find(['/', '?', '#'])
        .map_or(url, |end| &url[..after + end])
}

/// Whether `url` is a file the run's Hub publishes (its index's file door).
pub(crate) fn publishes(source: &Source, url: &str) -> bool {
    origin_key(origin_of(url)).is_some_and(|key| origin_key(&source.origin) == Some(key))
}

pub(crate) fn pem(der: &[u8]) -> String {
    let body = base64::engine::general_purpose::STANDARD.encode(der);
    let lines: Vec<_> = body
        .as_bytes()
        .chunks(64)
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect();
    format!(
        "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
        lines.join("\n")
    )
}

/// A Hub refusal: the HTTP-level detail, never a token.
#[derive(Debug, Clone)]
pub(crate) struct Refusal(pub String);

/// Blocks on one Hub call. Engine's run code is synchronous; its Hub calls share one
/// current-thread runtime, made once. A thread already inside an async context hands the call
/// to a helper thread instead.
///
/// The seam xs-040 U11's runtime unification folds into Engine's main runtime.
pub(crate) fn block<T: Send>(call: impl Future<Output = T> + Send) -> T {
    static HUB: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    let runtime = HUB.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("the Hub runtime")
    });
    if tokio::runtime::Handle::try_current().is_err() {
        return runtime.block_on(call);
    }
    std::thread::scope(|scope| {
        scope
            .spawn(|| runtime.block_on(call))
            .join()
            .expect("a Hub call")
    })
}

/// HTTPS to one Hub (`api::hub::http`): the public roots and its granted CA. For calls on the Hub
/// runtime (`block`) only. A pooled client belongs to one runtime: hyper drives each connection on the
/// runtime that opened it, and this one runs only inside `block_on`, so a connection it left idle in a
/// pool another runtime draws from is never driven for that runtime's request, which waits out its
/// whole bound (th-378: a pod's speed reports, 30 s each, never reached the Hub).
pub(crate) fn http(ca_der: Option<&[u8]>) -> Result<reqwest::Client, Refusal> {
    static CLIENTS: Mutex<Vec<(Option<Vec<u8>>, reqwest::Client)>> = Mutex::new(Vec::new());
    pooled(&CLIENTS, ca_der)
}

/// `http` for the machine's own Hub calls (`machine::hub::Hub`: its speed reports and its release), on the machine's runtime.
pub(crate) fn rental_http(ca_der: Option<&[u8]>) -> Result<reqwest::Client, Refusal> {
    static CLIENTS: Mutex<Vec<(Option<Vec<u8>>, reqwest::Client)>> = Mutex::new(Vec::new());
    pooled(&CLIENTS, ca_der)
}

/// `http` for a rental's check-ins (`machine::lifecycle::keep_authority`), which run on their own thread and runtime: nothing the
/// machine's API or work does can hold them up (cl-977).
pub(crate) fn check_in_http(ca_der: Option<&[u8]>) -> Result<reqwest::Client, Refusal> {
    static CLIENTS: Mutex<Vec<(Option<Vec<u8>>, reqwest::Client)>> = Mutex::new(Vec::new());
    pooled(&CLIENTS, ca_der)
}

/// `http` for the executors' gateway (`gateway`), which runs on its own runtime.
pub(crate) fn gateway_http(ca_der: Option<&[u8]>) -> Result<reqwest::Client, Refusal> {
    static CLIENTS: Mutex<Vec<(Option<Vec<u8>>, reqwest::Client)>> = Mutex::new(Vec::new());
    pooled(&CLIENTS, ca_der)
}

type Pool = Mutex<Vec<(Option<Vec<u8>>, reqwest::Client)>>;

/// Upper bound on distinct CA-keyed clients held per runtime pool (LRU eviction).
const MAX_POOLED_CLIENTS: usize = 16;

fn pooled(pool: &Pool, ca_der: Option<&[u8]>) -> Result<reqwest::Client, Refusal> {
    let mut clients = pool.lock().unwrap();
    if let Some(index) = clients.iter().position(|(ca, _)| ca.as_deref() == ca_der) {
        let entry = clients.remove(index);
        let client = entry.1.clone();
        clients.push(entry);
        return Ok(client);
    }
    let client = ::api::hub::http(ca_der).map_err(Refusal)?;
    if clients.len() >= MAX_POOLED_CLIENTS {
        // Evict the least-recently-used custom-CA entry first so the default public-roots client stays pooled.
        let evict = clients.iter().position(|(ca, _)| ca.is_some()).unwrap_or(0);
        clients.remove(evict);
    }
    clients.push((ca_der.map(<[u8]>::to_vec), client.clone()));
    Ok(client)
}

/// This machine's workload key (cl-675): made at its start, held in memory only, never given to an
/// executor. Every run capability it redeems binds it, and every token it holds proves it.
pub(crate) fn workload_key() -> &'static WorkloadKey {
    static KEY: OnceLock<WorkloadKey> = OnceLock::new();
    KEY.get_or_init(WorkloadKey::generate)
}

/// One signer's run capability at one Hub (cl-675): the newest its computer signed for this
/// machine, redeemed for a token bound to the workload key (AuthKit's jwt-bearer grant), and again
/// before each token expires while a run it serves is not over; the Hub decides each time. Every
/// read and upload for the signer's runs there presents the token with a fresh DPoP proof, its
/// executors' through the gateway (`gateway`), which they reach with `secret`. In memory only.
pub(crate) struct Capability {
    actor: String,
    origin: String,
    ca_der: Option<Vec<u8>>,
    /// What the signer's executors present at the gateway for it.
    secret: String,
    /// SHA-256 of `secret`, for constant-time gateway lookup (`by_secret`).
    secret_digest: [u8; 32],
    held: Mutex<Held>,
    /// Its Hub's token endpoint, once found.
    endpoint: Mutex<Option<String>>,
    /// Wakes its renewal: a capability that grants more, a run that needs it.
    changed: Condvar,
    token: watch::Sender<Token>,
    runs: Mutex<Served>,
}

#[derive(Default)]
struct Held {
    /// The newest capability, when it was signed and what it grants (its operations and rental).
    signed: String,
    issued: i64,
    grants: String,
    /// What the token held was redeemed for.
    redeemed: String,
    /// When to redeem again (unix ms).
    renew_at: i64,
}

/// Key for a served run: `(private_project_id, sealed_vault_scope, caller_id)`.
type ServedKey = (Option<String>, Option<String>, String);

/// The runs a capability serves: renewed while one of them is not over.
#[derive(Default)]
struct Served {
    /// Each keyed by `(project_id, vault_scope, caller_id)` with the private scope it was sent in:
    /// two projects or vault scopes can share a caller run key (`PRO-1`), and each run is journaled
    /// and found only within its own scope.
    runs: BTreeMap<ServedKey, Option<api::machine::LocalPrivateStorage>>,
    /// Runs being accepted, which the engine knows of only once they are: live meanwhile.
    accepting: BTreeSet<ServedKey>,
    /// A renewal runs for them.
    renewing: bool,
}

/// A run being accepted under a capability: live to its renewal until it is dropped, once the
/// engine holds the run (or refused it).
pub(crate) struct Accepting(Arc<Capability>, ServedKey);

impl Drop for Accepting {
    fn drop(&mut self) {
        self.0.runs.lock().unwrap().accepting.remove(&self.1);
    }
}

/// The token a capability was last redeemed for, and why there is none.
#[derive(Clone, Default)]
struct Token {
    access: String,
    expires_unix_ms: i64,
    /// A renewal runs: an expired or absent token is waited for.
    renewing: bool,
    /// The Hub's last refusal of the capability.
    refused: Option<String>,
    /// The renewal's last attempt the Hub didn't answer, as said (`…; attempt 2/5 in 3 s`).
    failing: Option<String>,
    /// Its attempts in a row ran out (`Backoff::call`, the rule for a call a person waits on): reads go anonymously until it
    /// is redeemed, while the renewal goes on asking (cl-1189).
    spent: Option<String>,
}

impl Token {
    /// A token to present: not within 5 s of expiring.
    fn live(&self) -> bool {
        !self.access.is_empty() && self.expires_unix_ms > now_ms() + 5_000
    }

    /// No token is coming for a read to wait on: refused, its attempts ran out, or no run renews it.
    fn settled(&self) -> bool {
        self.refused.is_some() || self.spent.is_some() || !self.renewing
    }
}

/// The longest a read waits for its capability's token: its renewal's attempts (`Backoff::call`, a minute) and the one in
/// flight then (each Hub call ends after 30 s with nothing), and a margin. Past it the read goes anonymously.
const GRANT_WAIT: Duration = Duration::from_secs(150);

/// What a capability says of itself, unverified: the Hub checks its signature.
struct Claims {
    issued: i64,
    key: String,
    grants: String,
}

fn claims(capability: &str) -> Option<Claims> {
    let payload = capability.split('.').nth(1)?;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(payload).ok()?;
    let claims: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    Some(Claims {
        issued: claims["iat"].as_i64()?,
        key: claims["cnf"]["jkt"].as_str()?.to_owned(),
        grants: serde_json::json!([claims["sub"], claims["aud"], claims["authorization_details"], claims["rental"]]).to_string(),
    })
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

impl Capability {
    /// What names this capability alone, for what is kept for it and never another's (`Publisher::resolve`'s answers).
    pub(crate) fn identity(&self) -> String {
        tensorfs::sha256::hex_digest(format!("{}\n{}\n{}", self.actor, self.origin, self.secret).as_bytes())
    }

    /// `actor`'s at `hub`, given `hub.capability` unless the one held was signed later; one that
    /// grants more is redeemed before its runs read. None for a request that carries none. A
    /// capability signed for another workload key (this machine's engine started again since) is
    /// refused: its computer signs one for this key.
    pub(crate) fn offer(actor: &str, hub: &api::machine::HubAccess) -> Result<Option<Arc<Capability>>, (&'static str, String)> {
        if !valid_origin(&hub.origin) {
            return Err(("hub_access_invalid", format!("{} is not an allowed Hub origin", hub.origin)));
        }
        let Some(origin) = origin_key(&hub.origin).filter(|_| !hub.capability.is_empty()) else {
            return Ok(None);
        };
        let offered = claims(&hub.capability).ok_or(("invalid_capability", "the run capability is not a signed capability".into()))?;
        if offered.key != workload_key().thumbprint() {
            return Err(("workload_key_changed", "the run capability binds another workload key: this machine's engine started again since".into()));
        }
        let capability = HELD.lock().unwrap().entry((actor.to_string(), origin)).or_insert_with(|| {
            let mut raw = [0u8; 32];
            aws_lc_rs::rand::SecureRandom::fill(&aws_lc_rs::rand::SystemRandom::new(), &mut raw).expect("random bytes");
            let secret = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw);
            let mut secret_digest = [0u8; 32];
            secret_digest.copy_from_slice(aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, secret.as_bytes()).as_ref());
            Arc::new(Capability {
                actor: actor.into(),
                origin: hub.origin.trim_end_matches('/').into(),
                ca_der: Some(hub.ca_der.clone()).filter(|der| !der.is_empty()),
                secret,
                secret_digest,
                held: Mutex::default(),
                endpoint: Mutex::default(),
                changed: Condvar::new(),
                token: watch::Sender::new(Token::default()),
                runs: Mutex::default(),
            })
        }).clone();
        let mut held = capability.held.lock().unwrap();
        // Its computer sends one at a time, each signed for what all its unsettled runs here need then: whichever of two stands, it has both
        // runs' reads. Of two signed in one second, the later to arrive is the newer.
        if offered.issued >= held.issued && hub.capability != held.signed {
            // One that grants otherwise, or follows a refused one, is redeemed before anything reads
            // again: the token held is for the old grant, and reads wait for the new one once `serves`
            // starts or wakes the renewal (never flipping `renewing` true before a thread runs or
            // waking an idle renewal before the new run is registered).
            if offered.grants != held.redeemed || capability.token.borrow().refused.is_some() {
                held.renew_at = 0;
                capability.token.send_modify(|token| *token = Token { renewing: token.renewing, ..Token::default() });
            }
            (held.signed, held.issued, held.grants) = (hub.capability.clone(), offered.issued, offered.grants);
        }
        drop(held);
        Ok(Some(capability))
    }

    /// The one the gateway's `secret` names, compared by digest in constant time so timing says nothing about the secret.
    pub(crate) fn by_secret(secret: &str) -> Option<Arc<Capability>> {
        if secret.is_empty() {
            return None;
        }
        let presented = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, secret.as_bytes());
        let held = HELD.lock().unwrap();
        let mut matched = None;
        for capability in held.values() {
            let equal = presented
                .as_ref()
                .iter()
                .zip(&capability.secret_digest)
                .fold(0u8, |differ, (a, b)| differ | (a ^ b))
                == 0;
            if equal {
                matched = Some(capability.clone());
            }
        }
        matched
    }

    pub(crate) fn origin(&self) -> &str {
        &self.origin
    }

    pub(crate) fn secret(&self) -> &str {
        &self.secret
    }

    pub(crate) fn ca_der(&self) -> Option<&[u8]> {
        self.ca_der.as_deref()
    }

    /// The account its runs read as: the one the Hub named in the token it redeemed this
    /// capability for (never the capability's own claims), waited for while a renewal runs; none
    /// once the Hub refused it, its attempts ran out or no run renews it, or `stop` ended the wait.
    pub(crate) fn account(&self, stop: &Stop) -> Option<String> {
        token_account(&block(stop.unless(self.current())).flatten()?)
    }

    /// It serves run `run` of `engine` too, from before the run is accepted (its preparation reads
    /// at once): it is renewed until every run it serves is over.
    pub(crate) fn serves(self: &Arc<Self>, run: &str, engine: &Arc<crate::execution::Engine>) -> Accepting {
        let scope = crate::private_io::current();
        let vault_scope = crate::sealed_vault::current_scope();
        let key = (scope.as_ref().map(|s| s.project_id.clone()), vault_scope, run.to_string());
        let mut runs = self.runs.lock().unwrap();
        runs.runs.insert(key.clone(), scope);
        runs.accepting.insert(key.clone());
        let accepting = Accepting(self.clone(), key);
        if runs.renewing {
            self.token.send_modify(|token| {
                token.renewing = true;
                token.spent = None;
            });
            drop(runs);
            // Synchronize with `renew`'s `held` check so `notify_all` cannot land between it and `wait_timeout`.
            let _held = self.held.lock().unwrap();
            self.changed.notify_all();
            return accepting;
        }
        runs.renewing = true;
        // A renewal asks the Hub again: its reads wait for that answer, its attempts counted afresh.
        self.token.send_modify(|token| (token.renewing, token.refused, token.failing, token.spent) = (true, None, None, None));
        let (capability, engine) = (self.clone(), Arc::downgrade(engine));
        let spawned = std::thread::Builder::new().name("capability-renewal".into()).spawn(move || capability.renew(engine));
        if let Err(error) = spawned {
            runs.renewing = false;
            self.token.send_modify(|token| token.renewing = false);
            tracing::warn!(origin = %self.origin, "renewing the run capability: {error}");
        }
        accepting
    }

    /// Redeems the capability when a token is due, while a run it serves is not over: a refusal
    /// stands until a newer capability comes; a Hub that does not answer is asked again, backing
    /// off to a minute. Its own lifetime is the token's: it renews two thirds into it. The attempts in a
    /// row the Hub doesn't answer go by the one rule for a call a person waits on (`Backoff::call`), each
    /// said to the reads waiting on it; once they run out those reads go anonymously, and it goes on asking
    /// (cl-1189: a Hub that never answered held a run's first read 43 minutes, saying nothing).
    fn renew(self: Arc<Self>, engine: std::sync::Weak<crate::execution::Engine>) {
        // The last pause after an ask the Hub didn't answer and when the next may go (unix ms), and the attempts in a row it
        // didn't answer for the capability `asked`.
        let (mut failing, mut retry_at, mut streak, mut asked) = (Duration::ZERO, 0i64, None::<Backoff>, String::new());
        loop {
            {
                let mut served = self.runs.lock().unwrap();
                let engine = engine.upgrade();
                let Served { runs, accepting, .. } = &mut *served;
                // A run by its caller's id, as its signer named it, read in the scope it was sent in: this thread has none, and a
                // project's run read outside its own was never found, so a renewal that first looked once its run was accepted ended
                // unredeemed and its reads went anonymous (44636417703).
                runs.retain(|key, scope| {
                    accepting.contains(key)
                        || engine.as_ref().is_some_and(|engine| {
                            crate::sealed_vault::within_optional_scope(key.1.clone(), || {
                                crate::private_io::within(scope.clone(), || engine.get_public(Some(&self.actor), &key.2))
                            })
                            .is_ok_and(|run| !run.state.terminal())
                        })
                });
                if served.runs.is_empty() {
                    served.renewing = false;
                    self.token.send_modify(|token| token.renewing = false);
                    return;
                }
            }
            let held = self.held.lock().unwrap();
            // A newer capability is asked at once, its attempts counted afresh.
            if held.signed != asked {
                (failing, retry_at, streak, asked) = (Duration::ZERO, 0, None, held.signed.clone());
            }
            // Due at its token's renewal, and not before its pause after an ask the Hub didn't answer is over. The pause was a
            // floor on every wait: once the Hub missed one ask it was never asked again, and every read waited forever (cl-1189).
            let wait = Duration::from_millis(held.renew_at.max(retry_at).saturating_sub(now_ms()).max(0) as u64);
            if !wait.is_zero() {
                let _ = self.changed.wait_timeout(held, wait).unwrap();
                continue;
            }
            let (signed, grants) = (held.signed.clone(), held.grants.clone());
            drop(held);
            let backoff = streak.get_or_insert_with(Backoff::call);
            match self.redeem(&signed) {
                Ok(token) => {
                    (failing, retry_at, streak) = (Duration::ZERO, 0, None);
                    let mut held = self.held.lock().unwrap();
                    // A newer capability came meanwhile: its own redemption is due.
                    if held.signed != signed {
                        continue;
                    }
                    let life = token.expires_unix_ms - now_ms();
                    held.renew_at = now_ms() + life * 2 / 3;
                    held.redeemed = grants;
                    drop(held);
                    tracing::info!(origin = %self.origin, expires_in_s = life / 1000, "redeemed the run capability");
                    self.token.send_modify(|held| {
                        (held.access, held.expires_unix_ms) = (token.access, token.expires_unix_ms);
                        (held.refused, held.failing, held.spent) = (None, None, None);
                    });
                }
                // A refusal of one a newer capability replaced meanwhile is not that one's.
                Err(_) if self.held.lock().unwrap().signed != signed => continue,
                // It stands until a newer capability comes, whose run starts another renewal.
                Err(error) if !error.retry() => {
                    let mut served = self.runs.lock().unwrap();
                    if self.held.lock().unwrap().signed != signed {
                        continue;
                    }
                    tracing::warn!(origin = %self.origin, "the Hub refused the run capability: {error}");
                    served.renewing = false;
                    self.token.send_modify(|token| (token.refused, token.renewing) = (Some(error.to_string()), false));
                    return;
                }
                Err(error) => {
                    let why = format!("{} didn't redeem the run's capability: {error}", self.origin);
                    // A person's own computer may have no network: its reads don't wait for one.
                    let own = engine.upgrade().is_some_and(|engine| !engine.is_zero_trace());
                    let again = match error {
                        ::api::hub::Error::Unreached(_) if own => None,
                        _ => backoff.again(&why, false, error.stated_wait()),
                    };
                    match again {
                        Some((pause, said)) => {
                            (failing, retry_at) = (pause, now_ms() + pause.as_millis() as i64);
                            tracing::warn!(origin = %self.origin, "{said}");
                            self.token.send_modify(|token| token.failing = Some(said));
                        }
                        None => {
                            failing = error.stated_wait().unwrap_or(failing * 2).clamp(Duration::from_secs(1), Duration::from_secs(60));
                            retry_at = now_ms() + failing.as_millis() as i64;
                            let spent = backoff.spent(&why);
                            tracing::warn!(origin = %self.origin, retry_s = failing.as_secs(), "{spent}: its reads go anonymously meanwhile");
                            self.token.send_modify(|token| (token.failing, token.spent) = (None, Some(spent)));
                        }
                    }
                }
            }
        }
    }

    /// `signed` redeemed at this Hub's token endpoint for a token bound to the workload key.
    fn redeem(&self, signed: &str) -> Result<Token, ::api::hub::Error> {
        let http = http(self.ca_der.as_deref()).map_err(|e| ::api::hub::Error::Call(e.0))?;
        let hub = ::api::hub::Client::connect(&self.origin, http, Credential::Anonymous);
        let known = self.endpoint.lock().unwrap().clone();
        let endpoint = match known {
            Some(endpoint) => endpoint,
            None => {
                let endpoint = block(hub.token_endpoint())?;
                self.endpoint.lock().unwrap().insert(endpoint).clone()
            }
        };
        let token = block(hub.redeem(workload_key(), &endpoint, signed))?;
        Ok(Token {
            access: token.access_token,
            expires_unix_ms: now_ms() + token.expires_in * 1000,
            ..Default::default()
        })
    }

    /// The token to present now: a live one, waited for while a renewal runs; none once the Hub
    /// refused the capability, its attempts ran out (`spent`) or no run renews it, when the read goes
    /// anonymously (public releases). Never waited for longer than `GRANT_WAIT` (cl-1189).
    async fn current(&self) -> Option<String> {
        let mut token = self.token.subscribe();
        let until = tokio::time::Instant::now() + GRANT_WAIT;
        loop {
            {
                let held = token.borrow_and_update();
                if held.live() {
                    return Some(held.access.clone());
                }
                if held.settled() {
                    return None;
                }
            }
            match tokio::time::timeout_at(until, token.changed()).await {
                Ok(changed) => changed.ok()?,
                Err(_) => {
                    tracing::warn!(origin = %self.origin, "the run capability wasn't redeemed in {} s: this read goes anonymously", GRANT_WAIT.as_secs());
                    return None;
                }
            }
        }
    }

    /// Waits, as a read does (`current`), for the token its run's reads present, saying what it waits on as it changes:
    /// the Hub's grant, then each attempt the Hub didn't answer (cl-1189). `stop` ends the wait.
    pub(crate) fn granted(&self, stop: &Stop, say: &dyn Fn(String)) {
        let mut token = self.token.subscribe();
        let (until, mut said) = (tokio::time::Instant::now() + GRANT_WAIT, None::<String>);
        loop {
            let line = {
                let held = token.borrow_and_update();
                if held.live() || held.settled() {
                    return;
                }
                held.failing.clone().unwrap_or_else(|| format!("waiting for {} to grant the run's reads", self.origin))
            };
            if said.as_ref() != Some(&line) {
                say(line.clone());
                said = Some(line);
            }
            let changed = block(stop.unless(async { tokio::time::timeout_at(until, token.changed()).await }));
            if !matches!(changed, Some(Ok(Ok(())))) {
                return;
            }
        }
    }

    /// Why a read under it was refused: the Hub's refusal, attempts it didn't answer, or a token no run renews.
    fn why(&self) -> String {
        let held = self.token.borrow();
        match (&held.refused, &held.spent, held.expires_unix_ms) {
            (Some(refused), _, _) => format!("the Hub refused the run's capability: {refused}: `cozy login <email>` on the computer that sent it, then run it again"),
            (None, Some(spent), _) => format!("{spent}, and this can't be read without it: run it again once the Hub answers"),
            (None, None, 0) => "the run's capability was never redeemed: `cozy login <email>` on the computer that sent it, then run it again".into(),
            (None, None, at) if at > now_ms() => "the Hub refused the run's live capability token (401): run it again".into(),
            (None, None, at) => format!("the run's capability token expired at {}, and no run of its signer here renews it: run it again", utc(at)),
        }
    }

    /// The headers that present the token for `method url`: `DPoP <token>` and a fresh proof; none
    /// without a live token.
    pub(crate) async fn authorize(&self, method: &str, url: &str) -> Vec<(String, String)> {
        let Some(token) = self.current().await else { return vec![] };
        let proof = workload_key().proof(method, url, Some(&token));
        vec![("authorization".into(), format!("DPoP {token}")), ("dpop".into(), proof)]
    }

    /// Whether a request refused with `status` after presenting `sent` (its authorization) may be
    /// asked again: a token renewed since it was sent.
    pub(crate) fn renewed_since(&self, status: u16, sent: &str) -> bool {
        let access = &self.token.borrow().access;
        status == 401 && !sent.is_empty() && !access.is_empty() && sent != format!("DPoP {access}")
    }
}

/// The claim naming the account a workload token reads as (the Hub's `AccountClaim`).
const ACCOUNT_CLAIM: &str = "https://tensorhub.com/claims/account";

/// The account workload token `token` reads as, as the Hub named it.
fn token_account(token: &str) -> Option<String> {
    let payload = token.split('.').nth(1)?;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(payload).ok()?;
    let claims: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    claims[ACCOUNT_CLAIM].as_str().filter(|account| !account.is_empty()).map(str::to_owned)
}

/// Each signer's capability at each Hub, for the life of the process.
static HELD: Mutex<BTreeMap<(String, String), Arc<Capability>>> = Mutex::new(BTreeMap::new());

/// `unix_ms` as UTC, to the second.
fn utc(unix_ms: i64) -> String {
    match jiff::Timestamp::from_second(unix_ms / 1000) {
        Ok(t) => t.strftime("%Y-%m-%dT%H:%M:%SZ").to_string(),
        Err(_) => format!("unix {unix_ms} ms"),
    }
}

impl TokenProvider for Capability {
    fn headers<'a>(&'a self, request: &'a Request<'a>) -> tensorfs::fetch::Boxed<'a, tensorfs::err::Result<Vec<(String, String)>>> {
        Box::pin(async move { Ok(self.authorize(request.method, request.url).await) })
    }

    /// A 401 for a token renewed since is asked once more; the newest refused fails the read.
    fn retry(&self, sent: &Request<'_>, status: u16, _: &HeaderMap) -> tensorfs::err::Result<bool> {
        if status != 401 {
            return Ok(false);
        }
        let presented = sent.headers.iter().find(|(name, _)| name.eq_ignore_ascii_case("authorization")).map(|(_, value)| value.as_str()).unwrap_or_default();
        if self.renewed_since(status, presented) {
            return Ok(true);
        }
        refuse(Code::CREDENTIAL_REQUIRED, self.why())
    }
}

/// Where a run reads a Hub, and its signer's capability there when its request carried one.
#[derive(Clone)]
pub(crate) struct Source {
    pub origin: String,
    pub ca_der: Option<Vec<u8>>,
    pub capability: Option<Arc<Capability>>,
    pub local: Local,
    /// What its models' names are kept under, where that isn't its origin (`Source::names`).
    pub known_as: String,
}

/// Whether what a person's own computer holds of the Hub's models serves a run without asking the Hub.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Local {
    /// The Hub says who may read it: another's run.
    #[default]
    Asked,
    /// The run is its computer's owner's: private or public counts only for a download.
    Serves,
    /// As `Serves`, and for what isn't here the run waits for its sender's sign-in ([`crate::published::NEEDS_SIGN_IN`]).
    Signs,
}

impl Source {
    pub(crate) fn new(origin: &str, ca_der: Option<Vec<u8>>, capability: Option<Arc<Capability>>) -> Result<Self, Refusal> {
        if !valid_origin(origin) {
            return Err(Refusal(format!("{origin} is not an HTTPS origin")));
        }
        Ok(Self { origin: origin.trim_end_matches('/').to_string(), ca_der, capability, local: Local::default(), known_as: String::new() })
    }

    /// What its models' names are kept under (`held_models::names`).
    pub(crate) fn names(&self) -> &str {
        if self.known_as.is_empty() { &self.origin } else { &self.known_as }
    }

    /// As a call of its run reads it: nobody sends that again with a sign-in.
    pub(crate) fn for_calls(mut self) -> Self {
        if self.local == Local::Signs {
            self.local = Local::Serves;
        }
        self
    }

    /// Its capability, for `endpoint` only when that is this Hub.
    pub(crate) fn capability_at(&self, endpoint: &str) -> Option<Arc<Capability>> {
        let here = origin_key(endpoint).is_some_and(|key| origin_key(&self.origin) == Some(key));
        self.capability.clone().filter(|_| here)
    }
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Source")
            .field("origin", &self.origin)
            .finish_non_exhaustive()
    }
}

/// A Hub's package catalog, read anonymously.
pub(crate) struct Catalog {
    origin: String,
    hub: ::api::hub::Client,
    stop: Stop,
}

impl Catalog {
    /// `stop` ends its reads.
    pub(crate) fn new(source: &Source, stop: &Stop) -> Result<Self, Refusal> {
        let http = http(source.ca_der.as_deref())?;
        let hub = ::api::hub::Client::connect(&source.origin, http, Credential::Anonymous);
        Ok(Self { origin: source.origin.clone(), hub, stop: stop.clone() })
    }

    fn read<T: Send>(&self, call: impl Future<Output = Result<T, ::api::hub::Error>> + Send) -> Result<T, ::api::hub::Error> {
        block(self.stop.unless(call)).unwrap_or_else(|| Err(::api::hub::Error::Call("the machine is stopping".into())))
    }

    pub(crate) fn origin(&self) -> &str {
        &self.origin
    }

    /// Its reads aren't waited for where a connection didn't come about, if `own`: a person's own computer, which may have no network.
    pub(crate) fn at_once(mut self, own: bool) -> Self {
        self.hub = self.hub.at_once(own);
        self
    }

    /// The software machines run, PyTorch among it.
    pub(crate) fn software(&self) -> Result<types::Software, ::api::hub::Error> {
        self.read(self.hub.get_software())
    }

    /// A package and its releases.
    pub(crate) fn package(&self, org: &str, name: &str) -> Result<types::PackageCard, ::api::hub::Error> {
        self.read(self.hub.get_package(org, name))
    }

    /// A model and its public releases.
    pub(crate) fn model(&self, org: &str, name: &str) -> Result<types::ModelCard, ::api::hub::Error> {
        self.read(self.hub.get_model(org, name))
    }

    /// The exact files of one committed release for this machine's CPU architecture:
    /// its manifest and optional `.wasm`/kernel downloads behind presigned URLs.
    pub(crate) fn install_plan(
        &self,
        org: &str,
        name: &str,
        release: &str,
    ) -> Result<types::PackageInstallPlan, ::api::hub::Error> {
        self.read(self.hub.get_package_download_plan(org, name, release, Some(std::env::consts::ARCH)))
    }
}

#[cfg(test)]
#[path = "hub_package_plan_tests.rs"]
mod package_plan_tests;
