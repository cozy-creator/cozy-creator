//! A user's device key for external AuthKit (`open-rails/authkit`) enrollment & login:
//! enrollment by emailed code, and silent login to a short Bearer.
//!
//! NOTE (2026-12-17): External `github.com/open-rails/authkit` (`v1.67.0`..`v1.74.0`) hardcodes
//! `/v1/auth/v1/device-keys/{enroll,login}/{begin,finish}` and its DB schema
//! (`CHECK (octet_length(public_key) = 32)`) to 32-byte Ed25519. This external AuthKit login
//! boundary is therefore isolated here (using `aws-lc-rs::signature::Ed25519KeyPair`, zero
//! `ed25519-dalek` crate), while ALL Cozy Creator machine, rental (`creator_public_key`),
//! capability (`Cozy-Cap`), pairing, TLS 1.3 (`MLKEM1024` + `ML-DSA-65`), and workerauth crypto
//! is 100% pure post-quantum FIPS 203/204 (`ML-KEM-1024` + `ML-DSA-65`).
use aws_lc_rs::{
    rand::{SecureRandom, SystemRandom},
    signature::{Ed25519KeyPair, KeyPair as _},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
use zeroize::{Zeroize as _, Zeroizing};

use crate::hub::types::AuthResult;
use crate::hub::{Client, Error};
use crate::{config::Origin, error::Error as Refusal};
use platform::paths::Home;

const ENROLL_DOMAIN: &str = "authkit.device-key-enrollment/1";
const LOGIN_DOMAIN: &str = "authkit.device-key-login/1";
/// A capability's JWS `typ` (AuthKit's `devicekey.CapabilityType`).
const CAPABILITY_TYPE: &str = "authkit-capability+jwt";
/// A Bearer this close to its expiry is minted again rather than sent.
const MARGIN: u64 = 30;

/// A device key and the account it signs in, as kept in its file (mode 0600).
pub struct DeviceKey {
    pub hub: String,
    pub email: String,
    pub id: String,
    /// Installed from a file (`cozy login --key`), not enrolled here: other computers may hold
    /// it too, so signing out here forgets it rather than revoking it.
    pub installed: bool,
    seed: Zeroizing<[u8; 32]>,
    key: Arc<Ed25519KeyPair>,
}

#[derive(Deserialize, Serialize)]
struct Kept {
    version: u32,
    hub: String,
    email: String,
    device_key_id: String,
    /// The external AuthKit Ed25519 32-byte seed, unpadded base64url.
    private_key: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    installed: bool,
}

impl DeviceKey {
    pub(crate) fn load(path: &Path) -> Result<Self, Error> {
        let raw = Zeroizing::new(
            std::fs::read(path)
                .map_err(|e| Error::Credential(format!("{}: {e}", path.display())))?,
        );
        Self::read(&raw, &path.display().to_string())
    }

    /// A key from its file's bytes (`document`); `what` names them in a refusal.
    pub fn read(raw: &[u8], what: &str) -> Result<Self, Error> {
        let mut kept: Kept = serde_json::from_slice(raw)
            .map_err(|e| Error::Credential(format!("{what}: {e}")))?;
        let seed_res: Option<[u8; 32]> = unb64(&kept.private_key)
            .and_then(|seed| seed.try_into().ok())
            .filter(|_| kept.version == 1 && !kept.device_key_id.is_empty());
        kept.private_key.zeroize();
        let seed = Zeroizing::new(
            seed_res.ok_or_else(|| Error::Credential(format!("{what}: not a device key")))?,
        );
        let key = Arc::new(
            Ed25519KeyPair::from_seed_unchecked(seed.as_ref())
                .map_err(|_| Error::Credential(format!("{what}: invalid device key")))?,
        );
        Ok(Self {
            hub: kept.hub,
            email: kept.email,
            id: kept.device_key_id,
            installed: kept.installed,
            seed,
            key,
        })
    }

    /// Writes the key to `path`, owner-only, replacing any key there.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let doc = Zeroizing::new(self.document());
        write_private(path, &doc)
    }

    /// The key's file as bytes: what `save` writes and `read` reads.
    pub fn document(&self) -> Vec<u8> {
        let mut kept = Kept {
            version: 1,
            hub: self.hub.clone(),
            email: self.email.clone(),
            device_key_id: self.id.clone(),
            private_key: b64(self.seed.as_ref()),
            installed: self.installed,
        };
        let bytes = serde_json::to_vec(&kept).expect("a key serializes");
        kept.private_key.zeroize();
        bytes
    }

    /// The external AuthKit public key, unpadded base64url.
    pub fn public_key(&self) -> String {
        b64(self.key.public_key().as_ref())
    }

    /// `claims` as a capability this key signs for its user (AuthKit's `devicekey.SignCapability`),
    /// with a fresh `jti`: what a workload may do for them, redeemed with the jwt-bearer grant.
    pub fn capability(&self, claims: &serde_json::Value) -> String {
        let mut claims = claims.clone();
        claims["jti"] = crate::hub::workload::jti().into();
        let header = crate::hub::workload::Header {
            typ: CAPABILITY_TYPE,
            alg: "EdDSA",
            jwk: None,
            kid: Some(&self.id),
        };
        crate::hub::workload::jws(&header, &claims, |signed| {
            self.key.sign(signed).as_ref().to_vec()
        })
    }

    fn sign_challenge(key: &Ed25519KeyPair, domain: &str, challenge: &str) -> Result<String, Error> {
        let challenge = unb64(challenge)
            .filter(|bytes| bytes.len() == 32)
            .ok_or_else(|| Error::Answer("a malformed device-key challenge".into()))?;
        let message = [domain.as_bytes(), &[0], &challenge].concat();
        Ok(b64(key.sign(&message).as_ref()))
    }
}

/// A short user Bearer.
#[derive(Clone, Deserialize, Serialize)]
pub struct Bearer {
    pub token: String,
    /// Unix seconds.
    pub expires: u64,
    pub device_key_id: String,
}

impl Bearer {
    fn from_answer(answer: &AuthResult, started: u64) -> Result<Self, Error> {
        let set = answer
            .token_set
            .as_ref()
            .ok_or_else(|| Error::Answer("no access token".into()))?;
        if !set.token_type.eq_ignore_ascii_case("bearer")
            || set.access_token.is_empty()
            || set.expires_in <= 0
        {
            return Err(Error::Answer("an unusable access token".into()));
        }
        let device_key_id = answer
            .device_key
            .as_ref()
            .map(|key| key.id.clone())
            .unwrap_or_default();
        Ok(Self {
            token: set.access_token.clone(),
            expires: started + set.expires_in as u64,
            device_key_id,
        })
    }

    fn live(&self) -> bool {
        self.expires > now() + MARGIN
    }
}

/// One user signed in by a device key: a Bearer kept in memory and, if given a path, beside
/// the key for the next process, minted again when stale or refused.
pub struct UserSession {
    key: DeviceKey,
    cache: Option<PathBuf>,
    bearer: Mutex<Option<Bearer>>,
}

impl UserSession {
    pub(crate) fn new(key: DeviceKey, cache: Option<PathBuf>) -> Self {
        Self {
            key,
            cache,
            bearer: Mutex::new(None),
        }
    }

    /// This computer's session at `hub`: its device key and the Bearer kept beside it. Refused
    /// when it holds no key there, `login` (asked only then) signing it in.
    pub fn open(
        hub: &Origin,
        home: &Home,
        login: impl FnOnce() -> String,
    ) -> Result<Self, Refusal> {
        let path = hub.device_key(home);
        if !path.exists() {
            let message = format!("this computer is not signed in to {hub}");
            return Err(Refusal::credential("not_logged_in", message).next(login()));
        }
        match DeviceKey::load(&path) {
            Ok(key) => Ok(Self::new(key, Some(hub.bearer(home)))),
            Err(e) => Err(e.refusal(login)),
        }
    }

    pub fn key(&self) -> &DeviceKey {
        &self.key
    }

    /// A live Bearer: held, kept, or from a fresh login at `hub`.
    pub async fn bearer(&self, hub: &Client) -> Result<Bearer, Error> {
        let mut held = self.bearer.lock().await;
        let ours = |b: &Bearer| b.live() && b.device_key_id == self.key.id;
        if let Some(bearer) = held.as_ref().filter(|b| ours(b)) {
            return Ok(bearer.clone());
        }
        let kept = self
            .cache
            .as_deref()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|raw| serde_json::from_slice::<Bearer>(&raw).ok())
            .filter(ours);
        let bearer = match kept {
            Some(bearer) => bearer,
            None => {
                let bearer = self.login(hub).await?;
                if let Some(path) = &self.cache
                    && let Err(error) = write_private(
                        path,
                        &serde_json::to_vec(&bearer).expect("a bearer serializes"),
                    )
                {
                    tracing::warn!(%error, "keeping the session");
                }
                bearer
            }
        };
        *held = Some(bearer.clone());
        Ok(bearer)
    }

    /// The Hub refused `token`: the next request logs in again.
    pub(crate) async fn refused(&self, token: &str) {
        let mut held = self.bearer.lock().await;
        if held.as_ref().is_some_and(|b| b.token == token) {
            *held = None;
            if let Some(path) = &self.cache {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// A login at `hub`. Its refusal is the key's (revoked, unknown): final.
    async fn login(&self, hub: &Client) -> Result<Bearer, Error> {
        let refused = |e: Error| match e.retry() {
            true => e,
            false => Error::Credential(format!("sign-in refused: {e}")),
        };
        let begun = hub
            .begin_device_key_login(&self.key.id)
            .await
            .map_err(refused)?;
        let signature = DeviceKey::sign_challenge(&self.key.key, LOGIN_DOMAIN, &begun.challenge)?;
        let started = now();
        let answer = hub
            .finish_device_key_login(&begun.challenge_id, &signature)
            .await
            .map_err(refused)?;
        Bearer::from_answer(&answer, started)
    }
}

/// A device key's enrollment, waiting for the code AuthKit emailed.
pub struct Enrollment {
    id: String,
    challenge: String,
    seed: Zeroizing<[u8; 32]>,
    key: Arc<Ed25519KeyPair>,
    email: String,
    hub: String,
}

impl Enrollment {
    /// Asks `hub` to email `email` a code that enrolls a new device key, or proves the mailbox
    /// for `existing` (to revoke the account's other keys).
    pub async fn begin(
        hub: &Client,
        email: &str,
        label: &str,
        existing: Option<&DeviceKey>,
    ) -> Result<Self, Error> {
        let (seed, key) = match existing {
            Some(existing) => (existing.seed.clone(), existing.key.clone()),
            None => {
                let seed = Zeroizing::new(random::<32>());
                let key = Arc::new(
                    Ed25519KeyPair::from_seed_unchecked(seed.as_ref())
                        .map_err(|_| Error::Credential("device key generation failed".into()))?,
                );
                (seed, key)
            }
        };
        let public_key = b64(key.public_key().as_ref());
        let begun = hub
            .begin_device_key_enrollment(email, &public_key, label)
            .await?;
        Ok(Self {
            id: begun.enrollment_id,
            challenge: begun.challenge,
            seed,
            key,
            email: email.to_string(),
            hub: hub.origin().to_string(),
        })
    }

    /// The mailbox the code went to.
    pub fn email(&self) -> &str {
        &self.email
    }

    /// Completes enrollment with the emailed `code`: the key, and its first Bearer. A wrong code
    /// leaves it to be finished again.
    pub async fn finish(&self, hub: &Client, code: &str) -> Result<(DeviceKey, Bearer), Error> {
        let signature = DeviceKey::sign_challenge(&self.key, ENROLL_DOMAIN, &self.challenge)?;
        let started = now();
        let answer = hub
            .finish_device_key_enrollment(&self.id, code.trim(), &signature)
            .await?;
        let bearer = Bearer::from_answer(&answer, started)?;
        let key = DeviceKey {
            hub: self.hub.clone(),
            email: self.email.clone(),
            id: bearer.device_key_id.clone(),
            installed: false,
            seed: self.seed.clone(),
            key: self.key.clone(),
        };
        Ok((key, bearer))
    }
}

/// Writes `bytes` to `path` owner-only, through a rename so a reader never sees half.
fn b64(bytes: impl AsRef<[u8]>) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

fn unb64(text: &str) -> Option<Vec<u8>> {
    URL_SAFE_NO_PAD.decode(text).ok()
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

fn random<const N: usize>() -> [u8; N] {
    let mut raw = [0u8; N];
    SystemRandom::new()
        .fill(&mut raw)
        .expect("the system random source");
    raw
}

fn write_private(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let fail = |e: std::io::Error| Error::Credential(format!("{}: {e}", path.display()));
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).map_err(fail)?;
    let staged = dir.join(format!(".{}.tmp", b64(random::<24>())));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let written = options.open(&staged).and_then(|mut file| {
        std::io::Write::write_all(&mut file, bytes)?;
        file.sync_all()
    });
    let renamed = written.and_then(|()| std::fs::rename(&staged, path));
    if renamed.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    renamed.map_err(fail)
}
