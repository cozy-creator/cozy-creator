//! Cozy-Cap: the signed grant a client presents to one machine (`authorization: Cozy-Cap <token>`,
//! or a media session's hello). An authorized key permits reading a run's outputs, or every
//! `cozy.machine.v1` call, until an expiry. Machines verify offline and store no bearer.
//!
//! Pure post-quantum NIST FIPS 204 `ML-DSA-65` (zero ECC):
//! `base64url(payload) "." base64url(ML-DSA-65("cozy-capability-mldsa65/1\0" || payload))`
//! where `payload` is the grant's JSON (`grant.key = "mldsa65:" || hex(sha256(pk))[..16]`).
use std::{fmt, fs, io, path::Path, sync::Arc};

use aws_lc_rs::{
    encoding::AsRawBytes as _,
    signature::{KeyPair as _, ML_DSA_65, ML_DSA_65_SIGNING, PqdsaKeyPair, UnparsedPublicKey},
};
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use rustls::pki_types::{PrivatePkcs8KeyDer, pem::PemObject as _};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use zeroize::{Zeroize as _, Zeroizing};

const DOMAIN_MLDSA65: &[u8] = b"cozy-capability-mldsa65/1\0";
const ACTOR_DOMAIN_MLDSA65: &[u8] = b"cozy-actor-mldsa65/1\0";
const ML_DSA_65_KEYPAIR_FILE_VERSION: u32 = 1;

/// Canonical algorithm identifier for NIST FIPS 204 `ML-DSA-65` keys.
pub const ML_DSA_65_ALG: &str = "ml-dsa-65";
/// FIPS 204 `ML-DSA-65` raw public key length in bytes.
pub const ML_DSA_65_PUBLIC_KEY_BYTES: usize = 1952;
/// FIPS 204 `ML-DSA-65` signature length in bytes.
pub const ML_DSA_65_SIGNATURE_BYTES: usize = 3309;
/// Key-ID prefix identifying FIPS 204 `ML-DSA-65` capability tokens (`"mldsa65:<16 hex>"`).
pub const ML_DSA_65_KEY_ID_PREFIX: &str = "mldsa65:";

/// Maximum seconds ahead of the machine's own clock a machine-scope capability's expiry may sit.
/// Caps are minted per request on the machine's observed clock (~300 s ahead), so anything past
/// `expires` or more than 600 s ahead is refused as expired (prompting a single retry after reading
/// the machine's `Date` header).
pub const MAX_MACHINE_CAP_AHEAD_SECONDS: i64 = 600;

/// The scheme of the `authorization` metadata value.
pub const SCHEME: &str = "Cozy-Cap ";

/// The machine-wide scope: every `cozy.machine.v1` call.
pub const MACHINE: &str = "machine";

/// What a capability allows. A member this verifier does not know refuses the whole grant: a
/// restriction an older machine cannot read must not be dropped.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Grant {
    /// The audience machine's pinned TLS leaf fingerprint (`sha256:<64 hex>`), or a rental's
    /// Hub worker id.
    #[serde(rename = "m")]
    pub machine: String,
    /// A run id on that machine, or empty for an action.
    #[serde(rename = "r", default, skip_serializing_if = "String::is_empty")]
    pub run: String,
    /// A machine-wide action ([`MACHINE`]), never with `run`.
    #[serde(rename = "a", default, skip_serializing_if = "String::is_empty")]
    pub action: String,
    /// `name` (every index) or `name/i`; empty: every output of `run`.
    #[serde(rename = "p", default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
    /// The project workspace `run` was made in on this computer's machine (its private storage's project id), whose outputs the
    /// machine opens there, as long as the signer has it open, unencrypted; empty: the machine's own runs. Only with a `run`.
    #[serde(rename = "s", default, skip_serializing_if = "String::is_empty")]
    pub scope: String,
    /// `scope`'s generation as the link was made: an encryption or a rekey since ends the link.
    #[serde(rename = "g", default, skip_serializing_if = "is_zero")]
    pub generation: u64,
    /// Unix seconds on the target machine's clock.
    #[serde(rename = "e")]
    pub expires: i64,
    /// The signer's [`mldsa65_key_id`]; [`mint`] fills it.
    #[serde(rename = "k")]
    pub key: String,
    /// The client's DTLS certificate (`sha-256 AB:…`), WebRTC only.
    #[serde(rename = "x", default, skip_serializing_if = "String::is_empty")]
    pub binding: String,
    /// Object-scoped selective read grant: specific `sha256:<64 lowercase hex>` digests
    /// readable via `GET`/`HEAD /v1/objects/{digest}`. Mutually exclusive with `run` and `action`.
    #[serde(rename = "o", default, skip_serializing_if = "Vec::is_empty")]
    pub digests: Vec<String>,
    /// Grantor actor id (`hex(SHA-256("cozy-actor-mldsa65/1\0" || pk))`) whose object namespace
    /// an object-scoped grant shares. [`mint`] fills it automatically; [`verify`] enforces that it
    /// matches the signer.
    #[serde(rename = "u", default, skip_serializing_if = "String::is_empty")]
    pub grantor: String,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// Why [`verify`] refused a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error("the capability is malformed or not signed by an authorized key")]
    Invalid,
    #[error("the capability has expired")]
    Expired,
    #[error("the capability does not grant this")]
    Scope,
    #[error("this machine requires fingerprint-bound capabilities; run `cozy update`")]
    LegacyLocal,
}

/// Errors produced when generating, loading, signing with, or verifying FIPS 204 `ML-DSA-65` keys.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MlDsaError {
    #[error("ML-DSA-65 key generation failed")]
    KeyGeneration,
    #[error("invalid ML-DSA-65 private key")]
    InvalidPrivateKey,
    #[error("invalid ML-DSA-65 public key (expected {ML_DSA_65_PUBLIC_KEY_BYTES} bytes)")]
    InvalidPublicKey,
    #[error("ML-DSA-65 signing failed")]
    SigningFailed,
    #[error("ML-DSA-65 signature verification failed")]
    InvalidSignature,
    #[error("ML-DSA-65 private key serialization failed")]
    SerializationFailed,
}

/// NIST FIPS 204 `ML-DSA-65` verifying (public) key (1952 raw bytes), backed by `aws-lc-rs`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct MlDsa65VerifyingKey {
    bytes: Box<[u8]>,
}

impl fmt::Debug for MlDsa65VerifyingKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MlDsa65VerifyingKey")
            .field(&self.key_id())
            .finish()
    }
}

impl MlDsa65VerifyingKey {
    /// Validates and wraps a raw 1952-byte FIPS 204 `ML-DSA-65` public key.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MlDsaError> {
        if bytes.len() != ML_DSA_65_PUBLIC_KEY_BYTES {
            return Err(MlDsaError::InvalidPublicKey);
        }
        Ok(Self {
            bytes: bytes.to_vec().into_boxed_slice(),
        })
    }

    /// Raw 1952-byte FIPS 204 `ML-DSA-65` public key bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Deterministic compact key identifier: `"mldsa65:" + hex(sha256(pk))[..16]`.
    pub fn key_id(&self) -> String {
        mldsa65_key_id(&self.bytes)
    }

    /// Domain-separated 32-byte actor fingerprint (`SHA-256("cozy-actor-mldsa65/1\0" || pk)`),
    /// matching `VerifiedActor::public_key` and `Grant::grantor` (`hex`).
    pub fn actor_bytes(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(ACTOR_DOMAIN_MLDSA65);
        h.update(&self.bytes);
        h.finalize().into()
    }

    /// 64-char lowercase hex actor identifier for this `ML-DSA-65` key.
    pub fn actor_id(&self) -> String {
        hex::encode(self.actor_bytes())
    }

    /// Strictly verifies a FIPS 204 `ML-DSA-65` signature over `msg` using `aws-lc-rs`.
    pub fn verify_strict(&self, msg: &[u8], signature: &[u8]) -> Result<(), MlDsaError> {
        if signature.len() != ML_DSA_65_SIGNATURE_BYTES {
            return Err(MlDsaError::InvalidSignature);
        }
        UnparsedPublicKey::new(&ML_DSA_65, self.as_bytes())
            .verify(msg, signature)
            .map_err(|_| MlDsaError::InvalidSignature)
    }
}

/// NIST FIPS 204 `ML-DSA-65` signing keypair backed by `aws-lc-rs::signature::PqdsaKeyPair`.
#[derive(Clone)]
pub struct MlDsa65Keypair {
    inner: Arc<PqdsaKeyPair>,
}

impl fmt::Debug for MlDsa65Keypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlDsa65Keypair")
            .field("algorithm", &ML_DSA_65_ALG)
            .field("key_id", &self.key_id())
            .field("private_key", &"[REDACTED]")
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredMlDsa65Keypair {
    version: u32,
    algorithm: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pkcs8_b64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    raw_private_key_b64: Option<String>,
}

impl MlDsa65Keypair {
    /// Generates a fresh FIPS 204 `ML-DSA-65` keypair via `aws-lc-rs`.
    pub fn generate() -> Result<Self, MlDsaError> {
        let inner =
            PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).map_err(|_| MlDsaError::KeyGeneration)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Deterministically derives a FIPS 204 `ML-DSA-65` keypair from a 32-byte seed.
    pub fn from_seed(seed: &[u8; 32]) -> Result<Self, MlDsaError> {
        let inner = PqdsaKeyPair::from_seed(&ML_DSA_65_SIGNING, seed)
            .map_err(|_| MlDsaError::InvalidPrivateKey)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Loads a FIPS 204 `ML-DSA-65` keypair from PKCS#8 v1 DER (seed or expanded encoding).
    pub fn from_pkcs8(der: &[u8]) -> Result<Self, MlDsaError> {
        let inner = PqdsaKeyPair::from_pkcs8(&ML_DSA_65_SIGNING, der)
            .map_err(|_| MlDsaError::InvalidPrivateKey)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Loads a FIPS 204 `ML-DSA-65` keypair from standard PKCS#8 PEM (`-----BEGIN PRIVATE KEY-----`).
    pub fn from_pkcs8_pem(pem: &str) -> Result<Self, MlDsaError> {
        let der = PrivatePkcs8KeyDer::from_pem_slice(pem.as_bytes())
            .map_err(|_| MlDsaError::InvalidPrivateKey)?;
        Self::from_pkcs8(der.secret_pkcs8_der())
    }

    /// Loads a FIPS 204 `ML-DSA-65` keypair from expanded raw private key bytes (4032 bytes).
    pub fn from_raw_private_key(raw: &[u8]) -> Result<Self, MlDsaError> {
        let inner = PqdsaKeyPair::from_raw_private_key(&ML_DSA_65_SIGNING, raw)
            .map_err(|_| MlDsaError::InvalidPrivateKey)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Serializes the private key to PKCS#8 v1 DER (seed form when available).
    pub fn to_pkcs8(&self) -> Result<Zeroizing<Vec<u8>>, MlDsaError> {
        let doc = self
            .inner
            .to_pkcs8v1()
            .map_err(|_| MlDsaError::SerializationFailed)?;
        Ok(Zeroizing::new(doc.as_ref().to_vec()))
    }

    /// Serializes the private key to standard PKCS#8 PEM (`-----BEGIN PRIVATE KEY-----`).
    pub fn to_pkcs8_pem(&self) -> Result<Zeroizing<String>, MlDsaError> {
        let der = self.to_pkcs8()?;
        let mut b64 = STANDARD.encode(der.as_slice());
        let mut pem = String::with_capacity(b64.len() + 64);
        pem.push_str("-----BEGIN PRIVATE KEY-----\n");
        for chunk in b64.as_bytes().chunks(64) {
            pem.push_str(std::str::from_utf8(chunk).expect("base64 is ASCII"));
            pem.push('\n');
        }
        pem.push_str("-----END PRIVATE KEY-----\n");
        b64.zeroize();
        Ok(Zeroizing::new(pem))
    }

    /// Serializes the expanded raw private key bytes (4032 bytes) into a zeroizing buffer.
    pub fn to_raw_private_key(&self) -> Result<Zeroizing<Vec<u8>>, MlDsaError> {
        let raw = self
            .inner
            .private_key()
            .as_raw_bytes()
            .map_err(|_| MlDsaError::SerializationFailed)?;
        Ok(Zeroizing::new(raw.as_ref().to_vec()))
    }

    /// Raw 1952-byte FIPS 204 `ML-DSA-65` public key bytes.
    pub fn public_key(&self) -> &[u8] {
        self.inner.public_key().as_ref()
    }

    /// Validated public verifying key corresponding to this keypair.
    pub fn verifying_key(&self) -> MlDsa65VerifyingKey {
        MlDsa65VerifyingKey::from_bytes(self.public_key())
            .expect("aws-lc-rs ML-DSA-65 public key is 1952 bytes")
    }

    /// Deterministic compact key identifier: `"mldsa65:" + hex(sha256(pk))[..16]`.
    pub fn key_id(&self) -> String {
        mldsa65_key_id(self.public_key())
    }

    /// Produces a 3309-byte FIPS 204 `ML-DSA-65` signature over `msg`.
    pub fn sign(&self, msg: &[u8]) -> Result<Vec<u8>, MlDsaError> {
        let mut sig = vec![0u8; ML_DSA_65_SIGNATURE_BYTES];
        let len = self
            .inner
            .sign(msg, &mut sig)
            .map_err(|_| MlDsaError::SigningFailed)?;
        sig.truncate(len);
        Ok(sig)
    }

    /// Atomically persists this keypair to `path` with mode `0o600` (PKCS#8 seed form when
    /// available, falling back to expanded raw private key bytes otherwise).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            platform::durable::private_dir(parent).map_err(io::Error::other)?;
        }
        let mut stored = match self.to_pkcs8() {
            Ok(pkcs8) => StoredMlDsa65Keypair {
                version: ML_DSA_65_KEYPAIR_FILE_VERSION,
                algorithm: ML_DSA_65_ALG.to_owned(),
                pkcs8_b64: Some(STANDARD.encode(pkcs8.as_slice())),
                raw_private_key_b64: None,
            },
            Err(_) => {
                let raw = self.to_raw_private_key().map_err(io::Error::other)?;
                StoredMlDsa65Keypair {
                    version: ML_DSA_65_KEYPAIR_FILE_VERSION,
                    algorithm: ML_DSA_65_ALG.to_owned(),
                    pkcs8_b64: None,
                    raw_private_key_b64: Some(STANDARD.encode(raw.as_slice())),
                }
            }
        };
        let bytes = Zeroizing::new(serde_json::to_vec_pretty(&stored).map_err(io::Error::other)?);
        if let Some(s) = &mut stored.pkcs8_b64 {
            s.zeroize();
        }
        if let Some(s) = &mut stored.raw_private_key_b64 {
            s.zeroize();
        }
        platform::durable::replace(path, &bytes, 0o600).map_err(io::Error::other)
    }

    /// Loads a persisted `ML-DSA-65` keypair from `path`, zeroizing intermediate secret buffers.
    pub fn load(path: &Path) -> io::Result<Self> {
        let raw_file = Zeroizing::new(fs::read(path)?);
        let mut stored: StoredMlDsa65Keypair = serde_json::from_slice(&raw_file).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid ML-DSA-65 keypair JSON: {e}"),
            )
        })?;
        if stored.version != ML_DSA_65_KEYPAIR_FILE_VERSION || stored.algorithm != ML_DSA_65_ALG {
            if let Some(s) = &mut stored.pkcs8_b64 {
                s.zeroize();
            }
            if let Some(s) = &mut stored.raw_private_key_b64 {
                s.zeroize();
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported ML-DSA-65 keypair version or algorithm",
            ));
        }
        let result = if let Some(b64) = stored.pkcs8_b64.as_mut() {
            let der = Zeroizing::new(STANDARD.decode(b64.trim()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid ML-DSA-65 PKCS#8 base64")
            })?);
            b64.zeroize();
            Self::from_pkcs8(&der)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
        } else if let Some(b64) = stored.raw_private_key_b64.as_mut() {
            let raw = Zeroizing::new(STANDARD.decode(b64.trim()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid ML-DSA-65 raw key base64",
                )
            })?);
            b64.zeroize();
            Self::from_raw_private_key(&raw)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ML-DSA-65 keypair file contains no private key material",
            ))
        };
        if let Some(s) = &mut stored.pkcs8_b64 {
            s.zeroize();
        }
        if let Some(s) = &mut stored.raw_private_key_b64 {
            s.zeroize();
        }
        result
    }

    /// Loads an existing `ML-DSA-65` keypair from `path`, or generates and atomically saves one
    /// with mode `0o600` if `path` does not exist.
    pub fn load_or_create(path: &Path) -> io::Result<Self> {
        match Self::load(path) {
            Ok(kp) => Ok(kp),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let kp = Self::generate().map_err(io::Error::other)?;
                kp.save(path)?;
                Ok(kp)
            }
            Err(err) => Err(err),
        }
    }
}

/// A FIPS 204 `ML-DSA-65` public key's compact name: `"mldsa65:" + hex(sha256(pk))[..16]`.
pub fn mldsa65_key_id(public_key: &[u8]) -> String {
    let digest = Sha256::digest(public_key);
    format!("{ML_DSA_65_KEY_ID_PREFIX}{}", hex::encode(&digest[..8]))
}

/// Signs `grant` with a NIST FIPS 204 `ML-DSA-65` keypair (`DOMAIN_MLDSA65`).
pub fn mint(key: &MlDsa65Keypair, mut grant: Grant) -> String {
    grant.key = key.key_id();
    if !grant.digests.is_empty() && grant.grantor.is_empty() {
        grant.grantor = key.verifying_key().actor_id();
    }
    let payload = serde_json::to_vec(&grant).expect("a grant serializes");
    let signed = [DOMAIN_MLDSA65, &payload].concat();
    let signature = key
        .sign(&signed)
        .expect("ML-DSA-65 signing with a valid keypair succeeds");
    format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(&payload),
        URL_SAFE_NO_PAD.encode(signature)
    )
}

/// Admits `token` for `machine` at `now` (unix seconds), signed by one of `keys` (FIPS 204
/// `ML-DSA-65`), and answers the grant with the key that signed it. `binding` is the client's
/// DTLS fingerprint on WebRTC and empty elsewhere: a grant naming a binding holds only there.
pub fn verify(
    token: &str,
    machine: &str,
    keys: &[MlDsa65VerifyingKey],
    now: i64,
    binding: &str,
) -> Result<(Grant, MlDsa65VerifyingKey), Refusal> {
    verify_for(token, &[machine], keys, now, binding)
}

/// Like [`verify`], accepting any audience string in `audiences`.
pub fn verify_for(
    token: &str,
    audiences: &[&str],
    keys: &[MlDsa65VerifyingKey],
    now: i64,
    binding: &str,
) -> Result<(Grant, MlDsa65VerifyingKey), Refusal> {
    let (encoded, signature_b64) = token.split_once('.').ok_or(Refusal::Invalid)?;
    let payload = URL_SAFE_NO_PAD
        .decode(encoded)
        .map_err(|_| Refusal::Invalid)?;
    let sig_bytes = URL_SAFE_NO_PAD
        .decode(signature_b64)
        .map_err(|_| Refusal::Invalid)?;
    if sig_bytes.len() != ML_DSA_65_SIGNATURE_BYTES {
        return Err(Refusal::Invalid);
    }
    let grant: Grant = serde_json::from_slice(&payload).map_err(|_| Refusal::Invalid)?;
    let scope_count = usize::from(!grant.run.is_empty())
        + usize::from(!grant.action.is_empty())
        + usize::from(!grant.digests.is_empty());
    if grant.machine.is_empty()
        || scope_count != 1
        || grant.expires == 0
        || !grant.key.starts_with(ML_DSA_65_KEY_ID_PREFIX)
    {
        return Err(Refusal::Invalid);
    }
    if !grant.digests.is_empty() {
        if !grant.outputs.is_empty()
            || !grant.scope.is_empty()
            || grant.generation != 0
            || !grant.digests.iter().all(|d| is_valid_object_digest(d))
        {
            return Err(Refusal::Invalid);
        }
    } else if !grant.grantor.is_empty() {
        return Err(Refusal::Invalid);
    }

    let signed = [DOMAIN_MLDSA65, &payload].concat();
    let signer = keys
        .iter()
        .find(|vk| vk.key_id() == grant.key && vk.verify_strict(&signed, &sig_bytes).is_ok())
        .cloned()
        .ok_or(Refusal::Invalid)?;

    if !grant.grantor.is_empty() && grant.grantor != signer.actor_id() {
        return Err(Refusal::Invalid);
    }
    if !audiences
        .iter()
        .any(|&aud| !aud.is_empty() && grant.machine == aud)
    {
        if grant.machine == "local" {
            return Err(Refusal::LegacyLocal);
        }
        return Err(Refusal::Invalid);
    }
    if !grant.binding.is_empty() && grant.binding != binding {
        return Err(Refusal::Invalid);
    }
    if now >= grant.expires {
        return Err(Refusal::Expired);
    }
    if grant.action == MACHINE && grant.expires > now.saturating_add(MAX_MACHINE_CAP_AHEAD_SECONDS)
    {
        return Err(Refusal::Expired);
    }
    Ok((grant, signer))
}

/// Formats `unix_secs` as an RFC 7231 IMF-fixdate (`Sun, 06 Nov 1994 08:49:37 GMT`).
pub fn format_http_date(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400) as u32;
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;
    // 1970-01-01 was a Thursday (index 4 where Sun=0).
    let dow = (days + 4).rem_euclid(7) as usize;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    format!(
        "{}, {:02} {} {:04} {:02}:{:02}:{:02} GMT",
        DAYS[dow],
        day,
        MONTHS[(month - 1) as usize],
        year,
        hour,
        minute,
        second
    )
}

/// Parses an RFC 7231 IMF-fixdate (`Sun, 06 Nov 1994 08:49:37 GMT`) into Unix seconds.
pub fn parse_http_date(raw: &str) -> Option<i64> {
    let s = raw.trim();
    let (_, rest) = s.split_once(',')?;
    let mut parts = rest.split_whitespace();
    let day: i64 = parts.next()?.parse().ok()?;
    let mon = match parts.next()? {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = parts.next()?.parse().ok()?;
    let time = parts.next()?;
    let tz = parts.next()?;
    if tz != "GMT" || parts.next().is_some() {
        return None;
    }
    let mut hms = time.split(':');
    let hour: i64 = hms.next()?.parse().ok()?;
    let minute: i64 = hms.next()?.parse().ok()?;
    let second: i64 = hms.next()?.parse().ok()?;
    if hms.next().is_some()
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }
    // Howard Hinnant's days-from-civil inverse.
    let y = year - i64::from(mon <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let mp = if mon > 2 { mon - 3 } else { mon + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe as i64 - 719_468;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second.min(59))
}

impl Grant {
    /// Constructs an object-scoped selective read grant for `digests` (`sha256:<64 lowercase hex>`).
    pub fn for_objects(
        machine: impl Into<String>,
        digests: Vec<String>,
        expires: i64,
    ) -> Self {
        Self {
            machine: machine.into(),
            digests,
            expires,
            ..Self::default()
        }
    }

    /// Whether this grant is an object-scoped selective read capability.
    pub fn is_object_scope(&self) -> bool {
        !self.digests.is_empty() && self.run.is_empty() && self.action.is_empty()
    }

    /// Whether this object-scoped grant authorizes reading `digest` (`sha256:<64 lowercase hex>`).
    pub fn allows_object(&self, digest: &str) -> bool {
        self.is_object_scope() && self.digests.iter().any(|allowed| allowed == digest)
    }

    /// Whether the grant covers one output of a run; `index` is a list item's 1-based index.
    pub fn allows(&self, run: &str, output: &str, index: Option<u32>) -> bool {
        run == self.run
            && (self.outputs.is_empty()
                || self.outputs.iter().any(|granted| {
                    granted == output || index.is_some_and(|i| *granted == format!("{output}/{i}"))
                }))
    }
}

fn is_valid_object_digest(digest: &str) -> bool {
    digest
        .strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_key(seed: u8) -> MlDsa65Keypair {
        MlDsa65Keypair::from_seed(&[seed; 32]).expect("ml-dsa-65 test key")
    }

    #[test]
    fn object_scoped_grant_roundtrip_expiry_and_spoof_rejection() {
        let key_a = test_key(0x11);
        let key_b = test_key(0x22);
        let vk_a = key_a.verifying_key();
        let vk_b = key_b.verifying_key();
        let digest_ok = format!("sha256:{}", "a".repeat(64));
        let digest_other = format!("sha256:{}", "b".repeat(64));

        let token = mint(
            &key_a,
            Grant::for_objects("worker-1", vec![digest_ok.clone()], 2000),
        );
        let (grant, signer) =
            verify(&token, "worker-1", &[vk_a.clone(), vk_b.clone()], 1000, "").expect("verify");
        assert_eq!(signer, vk_a);
        assert!(grant.is_object_scope());
        assert_eq!(grant.grantor, vk_a.actor_id());
        assert!(grant.allows_object(&digest_ok));
        assert!(!grant.allows_object(&digest_other));

        // Exact expiry enforced.
        assert_eq!(
            verify(&token, "worker-1", std::slice::from_ref(&vk_a), 2000, ""),
            Err(Refusal::Expired)
        );

        // Spoofing another actor's grantor is rejected.
        let mut spoof = Grant::for_objects("worker-1", vec![digest_ok.clone()], 2000);
        spoof.grantor = vk_a.actor_id();
        let spoof_token = mint(&key_b, spoof);
        assert_eq!(
            verify(&spoof_token, "worker-1", &[vk_a.clone(), vk_b], 1000, ""),
            Err(Refusal::Invalid)
        );

        // Combining machine action and object digests is rejected.
        let mut mixed = Grant::for_objects("worker-1", vec![digest_ok], 2000);
        mixed.action = MACHINE.into();
        let mixed_token = mint(&key_a, mixed);
        assert_eq!(
            verify(&mixed_token, "worker-1", std::slice::from_ref(&vk_a), 1000, ""),
            Err(Refusal::Invalid)
        );

        // Malformed digest in object grant is rejected.
        let bad = Grant::for_objects("worker-1", vec!["sha256:nothex".into()], 2000);
        let bad_token = mint(&key_a, bad);
        assert_eq!(
            verify(&bad_token, "worker-1", std::slice::from_ref(&vk_a), 1000, ""),
            Err(Refusal::Invalid)
        );
    }

    #[test]
    fn http_date_formats_and_parses_rfc7231() {
        assert_eq!(format_http_date(0), "Thu, 01 Jan 1970 00:00:00 GMT");
        assert_eq!(parse_http_date("Thu, 01 Jan 1970 00:00:00 GMT"), Some(0));
        assert_eq!(
            format_http_date(784_111_777),
            "Sun, 06 Nov 1994 08:49:37 GMT"
        );
        assert_eq!(
            parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT"),
            Some(784_111_777)
        );
        let ts = 1_797_465_600;
        assert_eq!(parse_http_date(&format_http_date(ts)), Some(ts));
        assert_eq!(parse_http_date("not a date"), None);
    }

    #[test]
    fn machine_cap_enforces_exact_expiry_600s_ahead_bound_and_tamper_rejection() {
        let key = test_key(7);
        let other = test_key(8);
        let vk = key.verifying_key();
        let other_vk = other.verifying_key();
        let fp = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let now = 1_797_465_600;

        let valid = mint(
            &key,
            Grant {
                machine: fp.into(),
                action: MACHINE.into(),
                expires: now + 300,
                ..Default::default()
            },
        );
        assert!(verify(&valid, fp, std::slice::from_ref(&vk), now, "").is_ok());
        assert_eq!(
            verify(&valid, fp, std::slice::from_ref(&vk), now + 300, ""),
            Err(Refusal::Expired)
        );
        assert_eq!(
            verify(&valid, fp, std::slice::from_ref(&other_vk), now, ""),
            Err(Refusal::Invalid)
        );

        // Tampered payload and tampered signature are rejected.
        let (p_b64, s_b64) = valid.split_once('.').unwrap();
        let mut p = URL_SAFE_NO_PAD.decode(p_b64).unwrap();
        p[0] ^= 0x01;
        assert_eq!(
            verify(
                &format!("{}.{}", URL_SAFE_NO_PAD.encode(&p), s_b64),
                fp,
                std::slice::from_ref(&vk),
                now,
                ""
            ),
            Err(Refusal::Invalid)
        );
        let mut s = URL_SAFE_NO_PAD.decode(s_b64).unwrap();
        assert_eq!(s.len(), ML_DSA_65_SIGNATURE_BYTES);
        s[17] ^= 0x80;
        assert_eq!(
            verify(
                &format!("{}.{}", p_b64, URL_SAFE_NO_PAD.encode(&s)),
                fp,
                std::slice::from_ref(&vk),
                now,
                ""
            ),
            Err(Refusal::Invalid)
        );

        // Legacy 64-byte signature is rejected.
        assert_eq!(
            verify(
                &format!("{}.{}", p_b64, URL_SAFE_NO_PAD.encode([0u8; 64])),
                fp,
                std::slice::from_ref(&vk),
                now,
                ""
            ),
            Err(Refusal::Invalid)
        );

        // More than 600 s ahead -> Expired.
        let too_far = mint(
            &key,
            Grant {
                machine: fp.into(),
                action: MACHINE.into(),
                expires: now + 601,
                ..Default::default()
            },
        );
        assert_eq!(
            verify(&too_far, fp, std::slice::from_ref(&vk), now, ""),
            Err(Refusal::Expired)
        );

        // Exactly 600 s ahead -> OK.
        let at_limit = mint(
            &key,
            Grant {
                machine: fp.into(),
                action: MACHINE.into(),
                expires: now + 600,
                ..Default::default()
            },
        );
        assert!(verify(&at_limit, fp, std::slice::from_ref(&vk), now, "").is_ok());

        // Wrong audience -> Invalid.
        let other_fp = "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        assert_eq!(
            verify(&valid, other_fp, std::slice::from_ref(&vk), now, ""),
            Err(Refusal::Invalid)
        );

        // Legacy literal "local" audience -> LegacyLocal.
        let legacy = mint(
            &key,
            Grant {
                machine: "local".into(),
                action: MACHINE.into(),
                expires: now + 300,
                ..Default::default()
            },
        );
        assert_eq!(
            verify(&legacy, fp, std::slice::from_ref(&vk), now, ""),
            Err(Refusal::LegacyLocal)
        );

        // Run-scope play link may exceed 600 s ahead (e.g. 24 h).
        let play = mint(
            &key,
            Grant {
                machine: fp.into(),
                run: "run-123".into(),
                expires: now + 86_400,
                ..Default::default()
            },
        );
        assert!(verify(&play, fp, std::slice::from_ref(&vk), now, "").is_ok());
    }

    #[test]
    fn mldsa65_keypair_pkcs8_pem_and_file_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keys").join("mldsa65.json");

        let created = MlDsa65Keypair::load_or_create(&path).expect("load_or_create");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let reloaded = MlDsa65Keypair::load_or_create(&path).expect("reload");
        assert_eq!(created.public_key(), reloaded.public_key());
        assert_eq!(created.key_id(), reloaded.key_id());

        // PKCS#8 PEM round-trip.
        let pem = created.to_pkcs8_pem().expect("to_pkcs8_pem");
        assert!(pem.starts_with("-----BEGIN PRIVATE KEY-----\n"));
        let from_pem = MlDsa65Keypair::from_pkcs8_pem(&pem).expect("from_pkcs8_pem");
        assert_eq!(from_pem.public_key(), created.public_key());
        let sig = from_pem.sign(b"pem-check").expect("sign");
        created
            .verifying_key()
            .verify_strict(b"pem-check", &sig)
            .expect("verify");

        // Expanded raw private key fallback save/load round-trip.
        let raw = created.to_raw_private_key().expect("raw private key");
        let expanded = MlDsa65Keypair::from_raw_private_key(&raw).expect("from_raw_private_key");
        let expanded_path = dir.path().join("keys").join("mldsa65-expanded.json");
        expanded.save(&expanded_path).expect("save expanded");
        let loaded_expanded = MlDsa65Keypair::load(&expanded_path).expect("load expanded");
        assert_eq!(loaded_expanded.public_key(), created.public_key());

        assert_eq!(
            MlDsa65VerifyingKey::from_bytes(&[0u8; 32]),
            Err(MlDsaError::InvalidPublicKey)
        );
    }
}
