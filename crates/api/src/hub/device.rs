//! A user's device key for AuthKit (`open-rails/authkit`) enrollment & login:
//! enrollment by emailed code, silent login to a short Bearer, and offline capability JWTs.
//!
//! Pure post-quantum NIST FIPS 204 `ML-DSA-65` (zero ECC, `cl-1388`, matching `open-rails/authkit`
//! `rc/1.75.0` / `#634`): 1952-byte public keys (2603-char unpadded base64url) and 3309-byte
//! signatures (4412-char unpadded base64url).
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
use zeroize::{Zeroize as _, Zeroizing};

use crate::hub::types::AuthResult;
use crate::hub::{Client, Error};
use crate::machine::capability::{ML_DSA_65_ALG, MlDsa65Keypair};
use crate::{config::Origin, error::Error as Refusal};
use platform::paths::Home;

const ENROLL_DOMAIN: &str = "authkit.device-key-enrollment/1";
const LOGIN_DOMAIN: &str = "authkit.device-key-login/1";
/// A capability's JWS `typ` (AuthKit's `devicekey.CapabilityType`).
const CAPABILITY_TYPE: &str = "authkit-capability+jwt";
/// A capability's JWS `alg` (AuthKit's `devicekey.SignCapability`, FIPS 204 `ML-DSA-65`).
const CAPABILITY_ALG: &str = "ML-DSA-65";
/// Persisted device-key file format version for pure FIPS 204 `ML-DSA-65`.
const KEPT_VERSION: u32 = 2;
/// A Bearer this close to its expiry is minted again rather than sent.
const MARGIN: u64 = 30;
/// Human-readable hint shown when a retired legacy Ed25519 device key is found on disk.
pub const LEGACY_KEY_HINT: &str = "legacy key expired — sign in to upgrade to ML-DSA-65";

/// Outcome of inspecting a Hub's persisted device-key file on disk.
pub enum DeviceKeyFile {
    /// No device-key file exists at the path.
    Missing,
    /// A valid FIPS 204 `ML-DSA-65` device key is present and loaded.
    Valid(DeviceKey),
    /// A legacy Ed25519 (v1, `algorithm: "ed25519"`, or 32-byte) device key exists and must be
    /// replaced via fresh ML-DSA-65 enrollment.
    LegacyEd25519,
    /// A file exists on disk, but is unreadable, corrupted, or not a valid ML-DSA-65 device key.
    Unusable(Error),
}

/// A device key and the account it signs in, as kept in its file (mode 0600).
pub struct DeviceKey {
    pub hub: String,
    pub email: String,
    pub id: String,
    /// Installed from a file (`cozy login --key`), not enrolled here: other computers may hold
    /// it too, so signing out here forgets it rather than revoking it.
    pub installed: bool,
    key: MlDsa65Keypair,
}

#[derive(Deserialize, Serialize)]
struct Kept {
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    algorithm: Option<String>,
    hub: String,
    email: String,
    device_key_id: String,
    /// The FIPS 204 `ML-DSA-65` private key (PKCS#8 v1 DER, unpadded base64url).
    private_key: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    installed: bool,
}

impl DeviceKey {
    /// Inspects a Hub's persisted device-key file on disk, distinguishing a missing file, a valid
    /// FIPS 204 `ML-DSA-65` key, a retired legacy Ed25519 key, and any other unreadable/corrupted
    /// file.
    pub fn inspect(path: &Path) -> DeviceKeyFile {
        let raw = match std::fs::read(path) {
            Ok(bytes) => Zeroizing::new(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return DeviceKeyFile::Missing,
            Err(e) => {
                return DeviceKeyFile::Unusable(Error::Credential(format!(
                    "{}: {e}",
                    path.display()
                )));
            }
        };
        match Self::read(&raw, &path.display().to_string()) {
            Ok(key) => DeviceKeyFile::Valid(key),
            Err(_) if Self::is_legacy_ed25519_bytes(&raw) => DeviceKeyFile::LegacyEd25519,
            Err(e) => DeviceKeyFile::Unusable(e),
        }
    }

    /// Returns `true` only when `path` holds a valid, loadable FIPS 204 `ML-DSA-65` device key.
    pub fn is_valid_on_disk(path: &Path) -> bool {
        matches!(Self::inspect(path), DeviceKeyFile::Valid(_))
    }

    fn is_legacy_ed25519_bytes(raw: &[u8]) -> bool {
        let Ok(mut kept) = serde_json::from_slice::<Kept>(raw) else {
            return false;
        };
        let decoded_len = unb64(&kept.private_key)
            .map(Zeroizing::new)
            .map(|bytes| bytes.len());
        kept.private_key.zeroize();
        kept.version == 1
            || kept
                .algorithm
                .as_deref()
                .is_some_and(|alg| alg.eq_ignore_ascii_case("ed25519"))
            || decoded_len == Some(32)
    }

    pub fn load(path: &Path) -> Result<Self, Error> {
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
        let decoded = unb64(&kept.private_key).map(Zeroizing::new);
        kept.private_key.zeroize();
        if kept.version == 1
            || kept
                .algorithm
                .as_deref()
                .is_some_and(|alg| alg.eq_ignore_ascii_case("ed25519"))
        {
            return Err(Error::Credential(format!(
                "{what}: legacy Ed25519 device keys are no longer supported; run `cozy login` to enroll a new ML-DSA-65 device key"
            )));
        }
        if kept.version != KEPT_VERSION
            || kept.algorithm.as_deref() != Some(ML_DSA_65_ALG)
            || kept.device_key_id.is_empty()
        {
            return Err(Error::Credential(format!("{what}: not a device key")));
        }
        let der = decoded.ok_or_else(|| Error::Credential(format!("{what}: not a device key")))?;
        if der.len() == 32 {
            return Err(Error::Credential(format!(
                "{what}: legacy 32-byte device keys are no longer supported; run `cozy login` to enroll a new ML-DSA-65 device key"
            )));
        }
        let key = MlDsa65Keypair::from_pkcs8(&der)
            .map_err(|_| Error::Credential(format!("{what}: invalid device key")))?;
        Ok(Self {
            hub: kept.hub,
            email: kept.email,
            id: kept.device_key_id,
            installed: kept.installed,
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
        let pkcs8 = self
            .key
            .to_pkcs8()
            .expect("an ML-DSA-65 device key serializes to PKCS#8");
        let mut kept = Kept {
            version: KEPT_VERSION,
            algorithm: Some(ML_DSA_65_ALG.to_owned()),
            hub: self.hub.clone(),
            email: self.email.clone(),
            device_key_id: self.id.clone(),
            private_key: b64(pkcs8.as_slice()),
            installed: self.installed,
        };
        let bytes = serde_json::to_vec(&kept).expect("a key serializes");
        kept.private_key.zeroize();
        bytes
    }

    /// The FIPS 204 `ML-DSA-65` public key (1952 bytes), unpadded base64url (2603 chars).
    pub fn public_key(&self) -> String {
        b64(self.key.public_key())
    }

    /// What signs this computer's calls to a rental another client of the account ordered: the Hub grants each of its live devices there.
    pub fn signer(&self) -> MlDsa65Keypair {
        self.key.clone()
    }

    /// `claims` as a capability this key signs for its user (AuthKit's `devicekey.SignCapability`),
    /// with a fresh `jti`: what a workload may do for them, redeemed with the jwt-bearer grant.
    pub fn capability(&self, claims: &serde_json::Value) -> String {
        let mut claims = claims.clone();
        claims["jti"] = crate::hub::workload::jti().into();
        let header = crate::hub::workload::Header {
            typ: CAPABILITY_TYPE,
            alg: CAPABILITY_ALG,
            jwk: None,
            kid: Some(&self.id),
        };
        crate::hub::workload::jws(&header, &claims, |signed| {
            self.key.sign(signed).expect("ML-DSA-65 signs")
        })
    }

    fn sign_challenge(key: &MlDsa65Keypair, domain: &str, challenge: &str) -> Result<String, Error> {
        let challenge = unb64(challenge)
            .filter(|bytes| bytes.len() == 32)
            .ok_or_else(|| Error::Answer("a malformed device-key challenge".into()))?;
        let message = [domain.as_bytes(), &[0], &challenge].concat();
        let signature = key
            .sign(&message)
            .map_err(|_| Error::Credential("device key signing failed".into()))?;
        Ok(b64(signature))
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
    /// when it holds no valid ML-DSA-65 key there, `login` (asked only then) signing it in.
    pub fn open(
        hub: &Origin,
        home: &Home,
        login: impl FnOnce() -> String,
    ) -> Result<Self, Refusal> {
        let path = hub.device_key(home);
        match DeviceKey::inspect(&path) {
            DeviceKeyFile::Valid(key) => Ok(Self::new(key, Some(hub.bearer(home)))),
            DeviceKeyFile::Missing => {
                let message = format!("this computer is not signed in to {hub}");
                Err(Refusal::credential("not_logged_in", message).next(login()))
            }
            DeviceKeyFile::LegacyEd25519 => {
                let message = format!("this computer is not signed in to {hub} ({LEGACY_KEY_HINT})");
                Err(Refusal::credential("not_logged_in", message).next(login()))
            }
            DeviceKeyFile::Unusable(e) => Err(e.refusal(login)),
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
    key: MlDsa65Keypair,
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
        let key = match existing {
            Some(existing) => existing.key.clone(),
            None => MlDsa65Keypair::generate()
                .map_err(|_| Error::Credential("device key generation failed".into()))?,
        };
        let public_key = b64(key.public_key());
        let begun = hub
            .begin_device_key_enrollment(email, &public_key, label)
            .await?;
        Ok(Self {
            id: begun.enrollment_id,
            challenge: begun.challenge,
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
    let fail = |e: &dyn std::fmt::Display| Error::Credential(format!("{}: {e}", path.display()));
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    platform::durable::private_dir(dir).map_err(|e| fail(&e))?;
    let staged = dir.join(format!(".{}.tmp", b64(random::<24>())));
    let written = platform::durable::create_private_new(&staged)
        .map_err(|e| fail(&e))
        .and_then(|mut file| {
            std::io::Write::write_all(&mut file, bytes).map_err(|e| fail(&e))?;
            file.sync_all().map_err(|e| fail(&e))
        });
    let renamed = written
        .and_then(|()| platform::durable::rename_over(&staged, path).map_err(|e| fail(&e)))
        .and_then(|()| platform::durable::sync_dir(dir).map_err(|e| fail(&e)));
    if renamed.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    renamed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hub::Credential;
    use crate::machine::capability::{
        ML_DSA_65_PUBLIC_KEY_BYTES, ML_DSA_65_SIGNATURE_BYTES, MlDsa65VerifyingKey,
    };
    use serde_json::json;

    const EXPECTED_PUBLIC_KEY_B64_LEN: usize = 2603;
    const EXPECTED_SIGNATURE_B64_LEN: usize = 4412;

    fn sample_device_key() -> DeviceKey {
        DeviceKey {
            hub: "https://hub.example".into(),
            email: "alice@example.com".into(),
            id: "dk_0123456789abcdef".into(),
            installed: false,
            key: MlDsa65Keypair::generate().expect("generate ML-DSA-65 device key"),
        }
    }

    #[test]
    fn device_key_save_load_and_document_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys").join("device.json");
        let original = sample_device_key();
        assert_eq!(original.public_key().len(), EXPECTED_PUBLIC_KEY_B64_LEN);
        assert_eq!(
            URL_SAFE_NO_PAD.decode(original.public_key()).unwrap().len(),
            ML_DSA_65_PUBLIC_KEY_BYTES
        );

        original.save(&path).expect("save device key");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let loaded = DeviceKey::load(&path).expect("load device key");
        assert_eq!(loaded.hub, original.hub);
        assert_eq!(loaded.email, original.email);
        assert_eq!(loaded.id, original.id);
        assert_eq!(loaded.installed, original.installed);
        assert_eq!(loaded.public_key(), original.public_key());

        // Document round-trips cleanly after load too.
        let reloaded = DeviceKey::read(&loaded.document(), "reloaded").expect("re-read");
        assert_eq!(reloaded.public_key(), original.public_key());
    }

    #[test]
    fn legacy_ed25519_v1_device_key_is_rejected_with_relogin_prompt() {
        let legacy_v1 = serde_json::to_vec(&json!({
            "version": 1,
            "hub": "https://hub.example",
            "email": "alice@example.com",
            "device_key_id": "dk_legacy",
            "private_key": URL_SAFE_NO_PAD.encode([0x42u8; 32]),
        }))
        .unwrap();

        let err = match DeviceKey::read(&legacy_v1, "device.json") {
            Ok(_) => panic!("expected legacy v1 Ed25519 device key to fail"),
            Err(err) => err,
        };
        match err {
            Error::Credential(msg) => {
                assert!(
                    msg.contains("cozy login"),
                    "expected `cozy login` guidance in error, got: {msg}"
                );
                assert!(
                    msg.contains("Ed25519") || msg.contains("ML-DSA-65"),
                    "expected algorithm migration detail in error, got: {msg}"
                );
            }
            other => panic!("expected Error::Credential, got {other:?}"),
        }

        // Also reject a tampered v2 file containing a raw 32-byte key.
        let tampered_v2 = serde_json::to_vec(&json!({
            "version": 2,
            "algorithm": "ml-dsa-65",
            "hub": "https://hub.example",
            "email": "alice@example.com",
            "device_key_id": "dk_tampered",
            "private_key": URL_SAFE_NO_PAD.encode([0x42u8; 32]),
        }))
        .unwrap();
        assert!(matches!(
            DeviceKey::read(&tampered_v2, "device.json"),
            Err(Error::Credential(_))
        ));

        // Wrong algorithm is rejected.
        let wrong_alg = serde_json::to_vec(&json!({
            "version": 2,
            "algorithm": "ed25519",
            "hub": "https://hub.example",
            "email": "alice@example.com",
            "device_key_id": "dk_wrong_alg",
            "private_key": URL_SAFE_NO_PAD.encode([0x42u8; 64]),
        }))
        .unwrap();
        assert!(matches!(
            DeviceKey::read(&wrong_alg, "device.json"),
            Err(Error::Credential(_))
        ));
    }

    #[test]
    fn device_key_signs_verifiable_mldsa65_capability_jwt() {
        let dk = sample_device_key();
        let claims = json!({
            "sub": "usr_123",
            "aud": "https://hub.example",
            "cnf": {"jkt": "thumbprint"},
            "iat": 1_800_000_000,
            "exp": 1_800_000_300,
        });
        let jwt = dk.capability(&claims);
        let parts: Vec<&str> = jwt.split('.').collect();
        assert_eq!(parts.len(), 3);

        let header: serde_json::Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[0]).unwrap()).unwrap();
        assert_eq!(header["alg"], "ML-DSA-65");
        assert_eq!(header["typ"], "authkit-capability+jwt");
        assert_eq!(header["kid"], "dk_0123456789abcdef");
        assert!(header.get("jwk").is_none());

        let payload: serde_json::Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(parts[1]).unwrap()).unwrap();
        assert_eq!(payload["sub"], "usr_123");
        assert!(payload["jti"].as_str().is_some_and(|s| !s.is_empty()));

        assert_eq!(parts[2].len(), EXPECTED_SIGNATURE_B64_LEN);
        let sig = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        assert_eq!(sig.len(), ML_DSA_65_SIGNATURE_BYTES);

        let signing_input = format!("{}.{}", parts[0], parts[1]);
        let vk = MlDsa65VerifyingKey::from_bytes(
            &URL_SAFE_NO_PAD.decode(dk.public_key()).unwrap(),
        )
        .unwrap();
        vk.verify_strict(signing_input.as_bytes(), &sig)
            .expect("ML-DSA-65 capability JWT verifies");
    }

    #[test]
    fn challenge_signing_matches_authkit_domain_separator_contract() {
        let dk = sample_device_key();
        let raw_challenge = [0xABu8; 32];
        let challenge_b64 = URL_SAFE_NO_PAD.encode(raw_challenge);
        let vk = dk.key.verifying_key();

        for domain in [ENROLL_DOMAIN, LOGIN_DOMAIN] {
            let sig_b64 = DeviceKey::sign_challenge(&dk.key, domain, &challenge_b64).unwrap();
            assert_eq!(sig_b64.len(), EXPECTED_SIGNATURE_B64_LEN);
            let sig = URL_SAFE_NO_PAD.decode(&sig_b64).unwrap();
            assert_eq!(sig.len(), ML_DSA_65_SIGNATURE_BYTES);
            let message = [domain.as_bytes(), &[0], &raw_challenge].concat();
            vk.verify_strict(&message, &sig)
                .expect("challenge signature verifies");
        }

        // Non-32-byte challenge is rejected.
        let short_challenge = URL_SAFE_NO_PAD.encode([0x01u8; 16]);
        assert!(matches!(
            DeviceKey::sign_challenge(&dk.key, LOGIN_DOMAIN, &short_challenge),
            Err(Error::Answer(_))
        ));
    }

    #[tokio::test]
    async fn enrollment_and_login_wire_format_matches_authkit_mldsa65_contract() {
        use std::io::{BufRead as _, Read as _, Write as _};

        fn read_http_json(stream: &mut std::net::TcpStream) -> (String, serde_json::Value) {
            let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
            let mut first_line = String::new();
            reader.read_line(&mut first_line).unwrap();
            let mut content_len = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                    break;
                }
                if let Some((name, value)) = line.split_once(':')
                    && name.eq_ignore_ascii_case("content-length")
                {
                    content_len = value.trim().parse().unwrap();
                }
            }
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body).unwrap();
            let json = serde_json::from_slice(&body).unwrap();
            (first_line.trim().to_owned(), json)
        }

        fn respond_json(stream: &mut std::net::TcpStream, body: &serde_json::Value) {
            let text = body.to_string();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                text.len()
            )
            .unwrap();
        }

        let enroll_challenge = [0x11u8; 32];
        let login_challenge = [0x22u8; 32];
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            // 1) POST /v1/auth/v1/device-keys/enroll/begin
            let (mut sock, _) = listener.accept().unwrap();
            let (req, body) = read_http_json(&mut sock);
            assert!(req.starts_with("POST /v1/auth/v1/device-keys/enroll/begin "));
            let pk_b64 = body["public_key"].as_str().unwrap().to_owned();
            assert_eq!(pk_b64.len(), EXPECTED_PUBLIC_KEY_B64_LEN);
            let pk_bytes = URL_SAFE_NO_PAD.decode(&pk_b64).unwrap();
            let vk = MlDsa65VerifyingKey::from_bytes(&pk_bytes).unwrap();
            respond_json(
                &mut sock,
                &json!({
                    "enrollment_id": "enr_123",
                    "challenge": URL_SAFE_NO_PAD.encode(enroll_challenge),
                }),
            );

            // 2) POST /v1/auth/v1/device-keys/enroll/finish
            let (mut sock, _) = listener.accept().unwrap();
            let (req, body) = read_http_json(&mut sock);
            assert!(req.starts_with("POST /v1/auth/v1/device-keys/enroll/finish "));
            let sig_b64 = body["signature"].as_str().unwrap();
            assert_eq!(sig_b64.len(), EXPECTED_SIGNATURE_B64_LEN);
            let sig = URL_SAFE_NO_PAD.decode(sig_b64).unwrap();
            let msg = [ENROLL_DOMAIN.as_bytes(), &[0], &enroll_challenge].concat();
            vk.verify_strict(&msg, &sig)
                .expect("enroll challenge signature verifies");
            respond_json(
                &mut sock,
                &json!({
                    "token_set": {
                        "token_type": "Bearer",
                        "access_token": "tok_enroll",
                        "expires_in": 300,
                    },
                    "device_key": {
                        "id": "dk_mldsa65",
                    },
                }),
            );

            // 3) POST /v1/auth/v1/device-keys/login/begin
            let (mut sock, _) = listener.accept().unwrap();
            let (req, body) = read_http_json(&mut sock);
            assert!(req.starts_with("POST /v1/auth/v1/device-keys/login/begin "));
            assert_eq!(body["device_key_id"], "dk_mldsa65");
            respond_json(
                &mut sock,
                &json!({
                    "challenge_id": "chl_456",
                    "challenge": URL_SAFE_NO_PAD.encode(login_challenge),
                }),
            );

            // 4) POST /v1/auth/v1/device-keys/login/finish
            let (mut sock, _) = listener.accept().unwrap();
            let (req, body) = read_http_json(&mut sock);
            assert!(req.starts_with("POST /v1/auth/v1/device-keys/login/finish "));
            let sig_b64 = body["signature"].as_str().unwrap();
            assert_eq!(sig_b64.len(), EXPECTED_SIGNATURE_B64_LEN);
            let sig = URL_SAFE_NO_PAD.decode(sig_b64).unwrap();
            let msg = [LOGIN_DOMAIN.as_bytes(), &[0], &login_challenge].concat();
            vk.verify_strict(&msg, &sig)
                .expect("login challenge signature verifies");
            respond_json(
                &mut sock,
                &json!({
                    "token_set": {
                        "token_type": "Bearer",
                        "access_token": "tok_login",
                        "expires_in": 300,
                    },
                    "device_key": {
                        "id": "dk_mldsa65",
                    },
                }),
            );
        });

        let client = Client::connect(
            &format!("http://{addr}"),
            reqwest::Client::new(),
            Credential::Anonymous,
        );
        let enrollment = Enrollment::begin(&client, "alice@example.com", "workstation", None)
            .await
            .expect("begin enrollment");
        let (device_key, enroll_bearer) = enrollment
            .finish(&client, "123456")
            .await
            .expect("finish enrollment");
        assert_eq!(device_key.id, "dk_mldsa65");
        assert_eq!(enroll_bearer.token, "tok_enroll");

        let session = UserSession::new(device_key, None);
        let login_bearer = session.bearer(&client).await.expect("device key login");
        assert_eq!(login_bearer.token, "tok_login");
        assert_eq!(login_bearer.device_key_id, "dk_mldsa65");

        server.join().unwrap();
    }

    #[test]
    fn device_key_inspect_and_user_session_open_treat_legacy_ed25519_as_signed_out() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        let hub = Origin::parse("https://hub.example").unwrap();
        let key_path = hub.device_key(&home);

        // Missing file -> Missing, not valid.
        assert!(matches!(DeviceKey::inspect(&key_path), DeviceKeyFile::Missing));
        assert!(!DeviceKey::is_valid_on_disk(&key_path));

        std::fs::create_dir_all(home.keys()).unwrap();

        // Legacy v1 Ed25519 key -> LegacyEd25519, not valid, UserSession::open returns not_logged_in + hint.
        let legacy_v1 = serde_json::to_vec(&json!({
            "version": 1,
            "hub": "https://hub.example",
            "email": "alice@example.com",
            "device_key_id": "dk_legacy",
            "private_key": URL_SAFE_NO_PAD.encode([0x42u8; 32]),
        }))
        .unwrap();
        std::fs::write(&key_path, &legacy_v1).unwrap();
        assert!(matches!(DeviceKey::inspect(&key_path), DeviceKeyFile::LegacyEd25519));
        assert!(!DeviceKey::is_valid_on_disk(&key_path));
        let err = match UserSession::open(&hub, &home, || "cozy login".into()) {
            Ok(_) => panic!("expected legacy v1 key to be treated as signed out"),
            Err(err) => err,
        };
        assert_eq!(err.code, "not_logged_in");
        assert!(
            err.message.contains(LEGACY_KEY_HINT),
            "expected legacy hint in refusal, got: {}",
            err.message
        );

        // v2 with raw 32-byte key -> LegacyEd25519.
        let raw_32 = serde_json::to_vec(&json!({
            "version": 2,
            "algorithm": "ml-dsa-65",
            "hub": "https://hub.example",
            "email": "alice@example.com",
            "device_key_id": "dk_raw32",
            "private_key": URL_SAFE_NO_PAD.encode([0x11u8; 32]),
        }))
        .unwrap();
        std::fs::write(&key_path, &raw_32).unwrap();
        assert!(matches!(DeviceKey::inspect(&key_path), DeviceKeyFile::LegacyEd25519));

        // Corrupted JSON -> Unusable, not valid.
        std::fs::write(&key_path, b"{corrupt").unwrap();
        assert!(matches!(DeviceKey::inspect(&key_path), DeviceKeyFile::Unusable(_)));
        assert!(!DeviceKey::is_valid_on_disk(&key_path));

        // Overwriting with a valid ML-DSA-65 key -> Valid and UserSession::open succeeds.
        let fresh = sample_device_key();
        fresh.save(&key_path).expect("overwrite legacy/corrupt key with ML-DSA-65");
        assert!(DeviceKey::is_valid_on_disk(&key_path));
        let session = UserSession::open(&hub, &home, || "cozy login".into())
            .expect("open session after replacing legacy key");
        assert_eq!(session.key().id, fresh.id);
    }
}
