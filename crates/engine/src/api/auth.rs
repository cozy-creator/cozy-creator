//! Authorized FIPS 204 `ML-DSA-65` signing keys and the lifetimes of capability-authenticated streams.
use api::{
    error::Error,
    machine::{
        capability::{verify, verify_for, MlDsa65VerifyingKey},
        pair::{decode_public_key, encode_public_key},
        PeerTier,
    },
};
use futures_util::Stream;
use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
    task::{Context, Poll},
    time::{Duration, Instant},
};

/// Minimum interval between fallback disk reloads triggered by an unknown/invalid capability
/// when the file stat stamp (`peers.json` / `owner.pem`) has not changed.
const MISS_RELOAD_COOLDOWN: Duration = Duration::from_secs(2);

#[derive(Clone)]
pub(crate) struct Authority {
    /// Fingerprint (`sha256:<64 hex>`) on home machines; Hub-assigned worker id on rentals.
    pub worker_id: String,
    /// This machine's TLS leaf SHA-256 fingerprint (`sha256:<64 hex>`).
    pub fingerprint: String,
    /// Whether this machine is a rental (accepts `worker_id` alongside `fingerprint`).
    pub rental: bool,
    pub boot_id: String,
    pub keys: Keys,
}

impl Authority {
    /// Single capability verifier shared by HTTP API, vault sync, and WebRTC `hello`.
    /// Home machines accept ONLY their own TLS leaf fingerprint as audience `m`;
    /// rentals also accept their Hub-assigned `worker_id`.
    pub(crate) fn verify(
        &self,
        token: &str,
        now: i64,
        binding: &str,
    ) -> Result<(api::machine::capability::Grant, VerifiedActor), api::machine::capability::Refusal> {
        let fp = if self.fingerprint.is_empty() {
            self.worker_id.as_str()
        } else {
            self.fingerprint.as_str()
        };
        let (grant, signer) = self.keys.check(|keys| {
            if self.rental && !self.worker_id.is_empty() && self.worker_id != fp {
                verify_for(token, &[fp, self.worker_id.as_str()], keys, now, binding)
            } else {
                verify(token, fp, keys, now, binding)
            }
        })?;
        let actor = VerifiedActor {
            public_key: signer.actor_bytes(),
            owner: self.keys.granted(&signer),
            owns_machine: self.keys.owns(&signer.actor_bytes()),
        };
        Ok((grant, actor))
    }
}

/// Home-sourced FIPS 204 `ML-DSA-65` keys and their peer trust tiers, loaded from `owner.pem` and `peers.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct HomeKeys {
    pub(crate) keys: Vec<MlDsa65VerifyingKey>,
    /// Unpadded base64url 1952-byte `ML-DSA-65` public key -> trust tier.
    pub(crate) tiers: HashMap<String, PeerTier>,
}

/// Host-enforced owner key pin for rentals (`COZY_PINNED_OWNER_PUBLIC_KEY`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum PinnedOwner {
    #[default]
    Unpinned,
    Pinned(MlDsa65VerifyingKey),
    /// Configured pin was malformed: fail closed and admit zero leased keys.
    Malformed,
}

/// The `ML-DSA-65` signing keys this machine admits, shared by every clone of its Authority.
#[derive(Clone)]
pub(crate) struct Keys {
    granted: Arc<RwLock<Vec<MlDsa65VerifyingKey>>>,
    pinned_owner: PinnedOwner,
    home: Arc<RwLock<Vec<MlDsa65VerifyingKey>>>,
    tiers: Arc<RwLock<HashMap<String, PeerTier>>>,
    changes: Arc<tokio::sync::watch::Sender<u64>>,
    source: Option<Arc<dyn Fn() -> std::io::Result<HomeKeys> + Send + Sync>>,
    /// When the home's files changed last, as `stamp` reads it, and as it was when read.
    stamp: Option<Arc<dyn Fn() -> Stamp + Send + Sync>>,
    stamped: Arc<RwLock<Stamp>>,
    /// Cooldown timestamp bounding fallback disk reads on repeated invalid-capability attempts.
    last_miss_reload: Arc<Mutex<Option<Instant>>>,
    /// The home's owner key (`keys/owner.pem`: this computer's Calcifer, a pod's own shell), as it reads now.
    home_owner: Option<Arc<dyn Fn() -> Option<MlDsa65VerifyingKey> + Send + Sync>>,
}
pub(crate) type Stamp = [(u64, Option<std::time::SystemTime>); 2];
impl Keys {
    pub(crate) fn fixed(keys: Vec<MlDsa65VerifyingKey>) -> Self {
        Self {
            granted: Arc::new(RwLock::new(keys)),
            pinned_owner: PinnedOwner::Unpinned,
            home: Arc::default(),
            tiers: Arc::default(),
            changes: Arc::new(tokio::sync::watch::channel(0).0),
            source: None,
            stamp: None,
            stamped: Arc::default(),
            last_miss_reload: Arc::default(),
            home_owner: None,
        }
    }
    /// Pins leased keys to the exact `ML-DSA-65` owner public key (`COZY_PINNED_OWNER_PUBLIC_KEY`).
    /// If `raw` is malformed, fails closed and admits zero leased keys.
    pub(crate) fn with_pinned_owner_key(mut self, raw: Option<&str>) -> Self {
        self.pinned_owner = match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => PinnedOwner::Unpinned,
            Some(trimmed) => match decode_public_key(trimmed) {
                Ok(vk) => PinnedOwner::Pinned(vk),
                Err(err) => {
                    tracing::error!(
                        "COZY_PINNED_OWNER_PUBLIC_KEY is malformed ({err}); failing closed with zero leased keys"
                    );
                    PinnedOwner::Malformed
                }
            },
        };
        let filtered = {
            let current = self.granted.read().unwrap().clone();
            self.filter_leased(current)
        };
        *self.granted.write().unwrap() = filtered;
        self
    }
    fn filter_leased(&self, keys: Vec<MlDsa65VerifyingKey>) -> Vec<MlDsa65VerifyingKey> {
        match &self.pinned_owner {
            PinnedOwner::Unpinned => keys,
            PinnedOwner::Pinned(pinned) => keys.into_iter().filter(|k| k == pinned).collect(),
            PinnedOwner::Malformed => Vec::new(),
        }
    }
    /// These keys, the home's owner key read by `owner`.
    pub(crate) fn with_home_owner(
        self,
        owner: impl Fn() -> Option<MlDsa65VerifyingKey> + Send + Sync + 'static,
    ) -> Self {
        Self {
            home_owner: Some(Arc::new(owner)),
            ..self
        }
    }
    /// Whether `key` (`VerifiedActor::public_key`) is the machine owner's: one the grant names
    /// or the home's owner key, never a paired peer.
    pub(crate) fn owns(&self, key: &[u8; 32]) -> bool {
        self.granted.read().unwrap().iter().any(|k| &k.actor_bytes() == key)
            || self
                .home_owner
                .as_ref()
                .and_then(|owner| owner())
                .is_some_and(|k| &k.actor_bytes() == key)
    }
    /// Whether `key` is the machine owner's, or a computer's they joined with `--tier vault`: theirs too.
    pub(crate) fn trusts(&self, key: &[u8; 32]) -> bool {
        self.owns(key) || self.tier_for_actor(key) == Some(PeerTier::VaultPeer)
    }
    /// Trust tier for `public_key` (unpadded base64url `ML-DSA-65` key), reloading home key files
    /// when `peers.json` or `owner.pem` changed.
    pub(crate) fn tier_for(&self, public_key: &str) -> Option<PeerTier> {
        self.fresh();
        let trimmed = public_key.trim();
        if let Some(&tier) = self.tiers.read().unwrap().get(trimmed) {
            return Some(tier);
        }
        if let Ok(vk) = decode_public_key(trimmed) {
            if self.granted.read().unwrap().contains(&vk) {
                return Some(PeerTier::Compute);
            }
        }
        None
    }
    /// Trust tier for an authenticated actor (`VerifiedActor::public_key`, 32-byte actor key).
    pub(crate) fn tier_for_actor(&self, actor_key: &[u8; 32]) -> Option<PeerTier> {
        self.fresh();
        if self
            .granted
            .read()
            .unwrap()
            .iter()
            .any(|k| &k.actor_bytes() == actor_key)
        {
            return Some(PeerTier::Compute);
        }
        let home = self.home.read().unwrap();
        let vk = home.iter().find(|k| &k.actor_bytes() == actor_key)?;
        let encoded = encode_public_key(vk);
        self.tiers.read().unwrap().get(&encoded).copied()
    }
    /// `granted`, and the home's keys `source` reads: read again when `stamp` says the home's
    /// files changed (`peers.json`, `owner.pem`), and when a signer is unknown.
    pub(crate) fn read(
        granted: Vec<MlDsa65VerifyingKey>,
        source: impl Fn() -> std::io::Result<HomeKeys> + Send + Sync + 'static,
        stamp: impl Fn() -> Stamp + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        let (at, home) = (stamp(), source()?);
        let keys = Self {
            source: Some(Arc::new(source)),
            stamp: Some(Arc::new(stamp)),
            ..Self::fixed(granted)
        };
        *keys.home.write().unwrap() = home.keys;
        *keys.tiers.write().unwrap() = home.tiers;
        *keys.stamped.write().unwrap() = at;
        Ok(keys)
    }
    /// The home's keys again when its files changed since they were read.
    fn fresh(&self) {
        let (Some(stamp), Some(source)) = (&self.stamp, &self.source) else {
            return;
        };
        let at = stamp();
        if at == *self.stamped.read().unwrap() {
            return;
        }
        match source() {
            Ok(home) => {
                *self.stamped.write().unwrap() = at;
                let keys_changed = home.keys != *self.home.read().unwrap();
                let tiers_changed = home.tiers != *self.tiers.read().unwrap();
                if keys_changed || tiers_changed {
                    *self.home.write().unwrap() = home.keys;
                    *self.tiers.write().unwrap() = home.tiers;
                    self.changed();
                }
            }
            Err(error) => tracing::warn!("authorized keys unreadable: {error}"),
        }
    }
    /// Unconditionally reloads the home's key files (`peers.json`, `owner.pem`)
    /// so a newly paired peer takes effect immediately regardless of filesystem mtime granularity.
    pub(crate) fn reload(&self) {
        let Some(source) = &self.source else { return };
        let at = self.stamp.as_ref().map(|stamp| stamp());
        match source() {
            Ok(home) => {
                if let Some(at) = at {
                    *self.stamped.write().unwrap() = at;
                }
                let keys_changed = home.keys != *self.home.read().unwrap();
                let tiers_changed = home.tiers != *self.tiers.read().unwrap();
                if keys_changed || tiers_changed {
                    *self.home.write().unwrap() = home.keys;
                    *self.tiers.write().unwrap() = home.tiers;
                    self.changed();
                }
            }
            Err(error) => tracing::warn!("authorized keys unreadable: {error}"),
        }
    }
    /// Told each time the admitted set changes.
    pub(crate) fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.changes.subscribe()
    }
    /// `check` over the admitted `ML-DSA-65` keys; reloads on file stamp changes (`fresh`) and
    /// rate-limits fallback disk reloads on repeated invalid capabilities so an unauthenticated
    /// flood cannot trigger a disk read per request.
    pub(crate) fn check<T, E>(&self, check: impl Fn(&[MlDsa65VerifyingKey]) -> Result<T, E>) -> Result<T, E> {
        self.fresh();
        let first = check(&self.admitted());
        let (Err(_), Some(source)) = (&first, &self.source) else {
            return first;
        };
        let stamp_changed = self
            .stamp
            .as_ref()
            .is_some_and(|stamp| stamp() != *self.stamped.read().unwrap());
        if !stamp_changed {
            let now = Instant::now();
            let mut last = self.last_miss_reload.lock().unwrap();
            if last.is_some_and(|prev| now.duration_since(prev) < MISS_RELOAD_COOLDOWN) {
                return first;
            }
            *last = Some(now);
        }
        let before_keys = self.home.read().unwrap().clone();
        let before_tiers = self.tiers.read().unwrap().clone();
        let at = self.stamp.as_ref().map(|stamp| stamp());
        match source() {
            Ok(home) if home.keys != before_keys || home.tiers != before_tiers => {
                if let Some(at) = at {
                    *self.stamped.write().unwrap() = at;
                }
                let keys_changed = home.keys != *self.home.read().unwrap();
                let tiers_changed = home.tiers != *self.tiers.read().unwrap();
                if keys_changed || tiers_changed {
                    *self.home.write().unwrap() = home.keys;
                    *self.tiers.write().unwrap() = home.tiers;
                    self.changed();
                }
                check(&self.admitted())
            }
            Ok(_) => first,
            Err(error) => {
                tracing::warn!("authorized keys unreadable: {error}");
                first
            }
        }
    }
    fn changed(&self) {
        self.changes.send_modify(|generation| *generation += 1);
    }
    /// The Hub's current answer: these keys (restricted to the pinned owner key when configured).
    pub(crate) fn renew(&self, keys: Vec<MlDsa65VerifyingKey>) {
        *self.granted.write().unwrap() = self.filter_leased(keys);
        self.changed();
    }
    /// The Hub denied this rental: its keys go; the home's stay.
    pub(crate) fn revoke(&self) {
        self.renew(vec![]);
    }
    /// Whether `key` is one the grant names: on a rental, the Hub's, all of them its one owner's.
    pub(crate) fn granted(&self, key: &MlDsa65VerifyingKey) -> bool {
        self.granted.read().unwrap().contains(key)
    }
    /// All `ML-DSA-65` keys that may authorize a new control now.
    pub(crate) fn admitted(&self) -> Vec<MlDsa65VerifyingKey> {
        [
            self.granted.read().unwrap().as_slice(),
            self.home.read().unwrap().as_slice(),
        ]
        .concat()
    }
    /// Resolves once `key` left the set. Ends only that key's open transports; accepted work
    /// is never cancelled.
    pub(crate) async fn revoked(&self, key: [u8; 32]) {
        let mut changes = self.changes.subscribe();
        while self.admitted().iter().any(|k| k.actor_bytes() == key) {
            if changes.changed().await.is_err() {
                return std::future::pending().await;
            }
        }
    }
}
impl From<Vec<MlDsa65VerifyingKey>> for Keys {
    fn from(keys: Vec<MlDsa65VerifyingKey>) -> Self {
        Self::fixed(keys)
    }
}

/// Why an open transport lost its authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lapse {
    /// The key that opened it left the admitted set.
    Revoked,
    /// The expiry its signer chose passed (a play link's `--expires`).
    Expired,
}
impl Lapse {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Lapse::Revoked => "revoked",
            Lapse::Expired => "expired",
        }
    }
    pub(crate) fn message(self) -> &'static str {
        match self {
            Lapse::Revoked => "the key that opened this stream no longer authorizes it",
            Lapse::Expired => "the capability that opened this stream has expired",
        }
    }
}
impl From<Lapse> for Error {
    fn from(lapse: Lapse) -> Self {
        Error::credential(format!("capability_{}", lapse.code()), lapse.message())
    }
}

type Transport<T> = Pin<Box<dyn Stream<Item = Result<T, Error>> + Send + 'static>>;

/// One open transport's authority.
#[derive(Clone)]
pub(crate) struct StreamAuthority {
    keys: Keys,
    key: [u8; 32],
    expires: Option<i64>,
}
impl StreamAuthority {
    pub(crate) fn new(keys: Keys, actor: VerifiedActor, expires: Option<i64>) -> Self {
        Self {
            keys,
            key: actor.public_key,
            expires,
        }
    }
    pub(crate) fn check(&self) -> Result<(), Lapse> {
        if self.expires.is_some_and(|expires| unix_now() >= expires) {
            return Err(Lapse::Expired);
        }
        match self.keys.admitted().iter().any(|key| key.actor_bytes() == self.key) {
            true => Ok(()),
            false => Err(Lapse::Revoked),
        }
    }
    pub(crate) async fn ended(self) -> Lapse {
        let expiry = async {
            let Some(expires) = self.expires else {
                return std::future::pending().await;
            };
            while unix_now() < expires {
                let left = (expires - unix_now()).clamp(1, 86_400) as u64;
                tokio::time::sleep(Duration::from_secs(left)).await;
            }
        };
        tokio::select! {
            _ = self.keys.revoked(self.key) => Lapse::Revoked,
            _ = expiry => Lapse::Expired,
        }
    }
    pub(crate) fn wrap<T: Send + 'static>(&self, stream: Transport<T>) -> Transport<T> {
        Box::pin(Authorized {
            stream: Some(stream),
            ended: Box::pin(self.clone().ended()),
        })
    }
}
fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs() as i64)
}
struct Authorized<T> {
    stream: Option<Transport<T>>,
    ended: Pin<Box<dyn Future<Output = Lapse> + Send>>,
}
impl<T> Stream for Authorized<T> {
    type Item = Result<T, Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.stream.is_none() {
            return Poll::Ready(None);
        }
        if let Poll::Ready(lapse) = self.ended.as_mut().poll(cx) {
            self.stream = None;
            return Poll::Ready(Some(Err(lapse.into())));
        }
        self.stream.as_mut().unwrap().as_mut().poll_next(cx)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VerifiedActor {
    /// 32-byte domain-separated actor fingerprint (`SHA-256("cozy-actor-mldsa65/1\0" || pk)`).
    pub public_key: [u8; 32],
    /// A key the grant names: on a rental its owner's (each device the account signed in on, and
    /// the order's own key), so it reads every run on the machine, whichever of them sent it.
    pub owner: bool,
    /// The machine owner's key (`Keys::owns`), never a paired peer's: what's kept for the owner alone asks this.
    pub owns_machine: bool,
}
