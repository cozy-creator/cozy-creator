//! Local, project-scoped key custody for an optional encrypted project.
//!
//! The data filesystem belongs to the mount provider. This crate stores only a random
//! printable filesystem secret, independently wrapped by a human passphrase (Argon2id, every
//! lane the machine has) and by a high-entropy recovery secret (HKDF-SHA256), each with
//! AES-256-GCM. Copying the encrypted project and its keybag is enough for offline recovery;
//! no account service is involved.
//!
//! Keybags deliberately have no plaintext secret fields. Unlocked values redact Debug,
//! cannot be serialized, and zeroize on drop. Callers must pass filesystem secrets through
//! an anonymous pipe, never process arguments, environment variables or logs.
#![forbid(unsafe_code)]
#![deny(unreachable_pub)]

pub mod blob;
pub mod sealed_store;
#[cfg(feature = "keybag")]
pub mod sync;
#[cfg(feature = "wrap")]
pub mod wrap;

use std::io;

const BLOB_NAME_DOMAIN: &[u8] = b"cozy-blob-name/1\0";

/// Computes a deterministic, keyed HMAC-SHA256 hex filename using the canonical
/// `cozy-blob-name/1\0` domain separator shared by [`wrap::hmac_blob_name`] and [`sealed_store`].
pub(crate) fn hmac_blob_name_impl(key: &[u8; 32], logical_name: &str) -> String {
    let hmac_key = aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, key);
    let mut ctx = aws_lc_rs::hmac::Context::with_key(&hmac_key);
    ctx.update(BLOB_NAME_DOMAIN);
    ctx.update(logical_name.as_bytes());
    hex::encode(ctx.sign().as_ref())
}

#[cfg(feature = "keybag")]
use std::{
    fmt,
    fs::{self, File},
    io::{Read, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant, SystemTime},
};

#[cfg(feature = "keybag")]
use argon2::{Algorithm, Argon2, Params, Version};
#[cfg(feature = "keybag")]
use aws_lc_rs::{
    aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey},
    hkdf,
};
#[cfg(feature = "keybag")]
use base64::{Engine as _, engine::general_purpose::STANDARD};
#[cfg(feature = "keybag")]
use serde::{Deserialize, Serialize};
#[cfg(feature = "keybag")]
use sha2::{Digest, Sha256};
#[cfg(feature = "keybag")]
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// Errors intentionally never contain credentials, decrypted payloads or secret bytes.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("project vault I/O: {0}")]
    Io(#[from] io::Error),
    #[error("invalid project keybag: {0}")]
    Format(&'static str),
    #[error("the project keybag uses an unsupported format or cipher suite")]
    Unsupported,
    #[error("passphrase must not be empty")]
    EmptyPassphrase,
    #[error("That passphrase or recovery secret doesn't open this project.")]
    Unlock,
    #[error("recovery secret has an invalid format or checksum")]
    Recovery,
    #[error("project secret does not belong to this project key generation")]
    WrongProject,
    #[error("could not encrypt the project key envelope")]
    Encrypt,
    #[error("could not obtain operating-system randomness")]
    Random,
    #[error("project key generation is exhausted")]
    GenerationExhausted,
}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg(feature = "keybag")]
mod keybag_impl {
    use super::*;

/// Explicitly owned, redacted and zeroizing credential material.
#[derive(Clone)]
pub struct SecretString(Zeroizing<String>);
impl From<String> for SecretString {
    fn from(value: String) -> Self {
        Self(Zeroizing::new(value))
    }
}
impl SecretString {
    fn expose_secret(&self) -> &str {
        self.0.as_str()
    }
}
impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretString([REDACTED])")
    }
}

/// Filename kept beside an encrypted project's backing directory, not inside its mount.
pub const KEYBAG_FILE: &str = "project.vault.keys.json";
/// Portable keybag format version: writes the passphrase slot with Argon2id (using the
/// machine's lanes) and the recovery slot with HKDF-SHA256.
pub const FORMAT_VERSION: u32 = 1;
/// The secret payload version inside each envelope.
const PAYLOAD_VERSION: u32 = 1;
/// The named cipher/encoding suite for the small key envelopes, not the filesystem data.
pub const ENVELOPE_SUITE: &str = "argon2id-v19-aes256gcm-v1";
/// Maximum size of a portable keybag accepted from disk.
pub const MAX_KEYBAG_BYTES: u64 = 64 * 1024;
// Fixed, validated before KDF work. A received keybag cannot request arbitrary resources.
const KDF_MEMORY_KIB: u32 = 256 * 1024;
const KDF_ITERATIONS: u32 = 3;
const KDF_MAX_LANES: u32 = 8;
const KDF_ARGON2: &str = "argon2id";
const KDF_HKDF: &str = "hkdf-sha256";
const RECOVERY_INFO: &[u8] = b"cozy-project-vault-recovery-v1";
const MAX_SECRET_PAYLOAD: usize = 2048;
const RECOVERY_PREFIX: &str = "cozy1";

/// Public keybag information suitable for a local status response.
#[derive(Clone, Debug, Serialize)]
pub struct KeybagInfo {
    pub format_version: u32,
    pub project_id: String,
    pub generation: u64,
    pub key_id: String,
    pub code: String,
}

/// A portable encrypted keybag. Only authenticated ciphertext contains the filesystem secret.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keybag {
    format_version: u32,
    envelope_suite: String,
    project_id: String,
    generation: u64,
    key_id: String,
    /// The project's public route code, kept beside its id: a locked project's compact link resolves from its own folder.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    code: String,
    passphrase_envelope: Envelope,
    recovery_envelope: Envelope,
}

impl fmt::Debug for Keybag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Keybag")
            .field("info", &self.info())
            .finish_non_exhaustive()
    }
}

/// A passphrase or the independent saved recovery secret.
pub enum Credential {
    Passphrase(SecretString),
    Recovery(SecretString),
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Passphrase(_) => "Credential::Passphrase([REDACTED])",
            Self::Recovery(_) => "Credential::Recovery([REDACTED])",
        })
    }
}

/// An unlocked secret. The 43 ASCII bytes are suitable for the mount provider's stdin.
pub struct ProjectSecret {
    project_id: String,
    generation: u64,
    key_id: String,
    value: SecretString,
}

impl fmt::Debug for ProjectSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProjectSecret")
            .field("project_id", &self.project_id)
            .field("generation", &self.generation)
            .field("key_id", &self.key_id)
            .field("value", &"[REDACTED]")
            .finish()
    }
}

impl ProjectSecret {
    /// Deliberately copy an already authorized in-memory secret for one scoped operation
    /// such as rekeying. The independent copy remains redacted, non-serializable and
    /// zeroizing; callers drop it after the operation and never persist it.
    pub fn duplicate(&self) -> Self {
        Self {
            project_id: self.project_id.clone(),
            generation: self.generation,
            key_id: self.key_id.clone(),
            value: self.value.clone(),
        }
    }

    pub fn project_id(&self) -> &str {
        &self.project_id
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Expose bytes only within an explicit operation such as writing the helper's pipe.
    /// No newline is included; the mount provider owns its password-input framing.
    pub fn with_bytes<T>(&self, operation: impl FnOnce(&[u8]) -> T) -> T {
        operation(self.value.expose_secret().as_bytes())
    }

    /// Write one newline-terminated copy through the helper's stdin, never a command line.
    pub fn write_stdin(&self, output: &mut impl Write) -> io::Result<()> {
        self.with_bytes(|value| output.write_all(value))?;
        output.write_all(b"\n")
    }
}

/// A 256-bit recovery secret with a transcription checksum. Never serialized implicitly.
pub struct RecoverySecret(SecretString);

impl fmt::Debug for RecoverySecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RecoverySecret([REDACTED])")
    }
}

impl RecoverySecret {
    /// Explicit disclosure for the one-time local copy/download/print/QR flow.
    pub fn expose(&self) -> &str {
        self.0.expose_secret()
    }

    /// Parse a saved secret, accepting case differences and presentation whitespace.
    pub fn parse(value: SecretString) -> Result<Self> {
        let mut compact = Zeroizing::new(String::new());
        for ch in value.expose_secret().chars() {
            if !ch.is_ascii() {
                return Err(Error::Recovery);
            }
            if !ch.is_ascii_whitespace() && ch != '-' {
                compact.push(ch.to_ascii_lowercase());
            }
        }
        let Some(body) = compact.strip_prefix(RECOVERY_PREFIX) else {
            return Err(Error::Recovery);
        };
        if body.len() != 72 {
            return Err(Error::Recovery);
        }
        let bytes = Zeroizing::new(hex::decode(&body[..64]).map_err(|_| Error::Recovery)?);
        if bytes.len() != 32 || body[64..] != recovery_checksum(&bytes) {
            return Err(Error::Recovery);
        }
        Ok(Self(SecretString::from(format_recovery(&bytes))))
    }

    fn generate() -> Result<Self> {
        let mut bytes = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut *bytes).map_err(|_| Error::Random)?;
        Ok(Self(SecretString::from(format_recovery(&bytes[..]))))
    }
}

/// A digest of each slot of a [`Keybag`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeybagSlots {
    pub passphrase: String,
    pub recovery: String,
}

/// Initialization returns the recovery secret exactly once; callers decide its local UI.
pub struct CreatedKeybag {
    pub keybag: Keybag,
    pub secret: ProjectSecret,
    pub recovery_secret: RecoverySecret,
}

impl fmt::Debug for CreatedKeybag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CreatedKeybag")
            .field("keybag", &self.keybag)
            .finish_non_exhaustive()
    }
}

#[derive(Serialize, Deserialize, Zeroize, ZeroizeOnDrop)]
#[serde(deny_unknown_fields)]
struct SecretPayload {
    #[zeroize(skip)]
    format_version: u32,
    #[zeroize(skip)]
    project_id: String,
    #[zeroize(skip)]
    generation: u64,
    secret: String,
}

impl Keybag {
    pub fn create(project_id: &str, passphrase: SecretString) -> Result<CreatedKeybag> {
        Self::create_generation(project_id, 1, passphrase)
    }

    /// Create fresh material after a plaintext interval while preserving the monotonically
    /// increasing generation used by retained project-local execution records.
    pub fn create_generation(
        project_id: &str,
        generation: u64,
        passphrase: SecretString,
    ) -> Result<CreatedKeybag> {
        validate_project_id(project_id)?;
        if generation == 0 {
            return Err(Error::Format("generation must be positive"));
        }
        check_passphrase(&passphrase)?;
        let mut bytes = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut *bytes).map_err(|_| Error::Random)?;
        let value = SecretString::from(
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes.as_slice()),
        );
        let key_id = key_fingerprint(value.expose_secret().as_bytes());
        let secret = ProjectSecret {
            project_id: project_id.to_owned(),
            generation,
            key_id: key_id.clone(),
            value,
        };
        let recovery_secret = RecoverySecret::generate()?;
        let payload = encode_secret(&secret)?;
        let mut keybag = Self {
            format_version: FORMAT_VERSION,
            envelope_suite: ENVELOPE_SUITE.to_owned(),
            project_id: project_id.to_owned(),
            generation,
            key_id,
            code: String::new(),
            passphrase_envelope: Envelope::empty(),
            recovery_envelope: Envelope::empty(),
        };
        keybag.passphrase_envelope = keybag.wrap("passphrase", &payload, passphrase)?;
        keybag.recovery_envelope = keybag.wrap(
            "recovery",
            &payload,
            SecretString::from(recovery_secret.expose().to_owned()),
        )?;
        Ok(CreatedKeybag {
            keybag,
            secret,
            recovery_secret,
        })
    }

    pub fn project_id(&self) -> &str {
        &self.project_id
    }

    pub fn info(&self) -> KeybagInfo {
        KeybagInfo {
            format_version: self.format_version,
            project_id: self.project_id.clone(),
            generation: self.generation,
            key_id: self.key_id.clone(),
            code: self.code.clone(),
        }
    }

    /// Names each of its two wrapped copies of the project's key: a new passphrase changes one, a new recovery secret the other.
    pub fn slots(&self) -> Result<KeybagSlots> {
        let digest = |slot: &str, envelope: &Envelope| {
            serde_json::to_vec(&(&self.project_id, self.generation, &self.key_id, slot, envelope))
                .map(|bytes| hex::encode(Sha256::digest(bytes)))
                .map_err(|_| Error::Format("cannot serialize keybag"))
        };
        Ok(KeybagSlots {
            passphrase: digest("passphrase", &self.passphrase_envelope)?,
            recovery: digest("recovery", &self.recovery_envelope)?,
        })
    }

    /// This keybag with the slots asked for as `other`, a keybag of the same project key, has them. Neither slot is sealed to
    /// the other (`aad`), so any two for one key make a keybag.
    pub fn with_slots_of(mut self, other: &Self, passphrase: bool, recovery: bool) -> Result<Self> {
        if (&self.project_id, self.generation, &self.key_id) != (&other.project_id, other.generation, &other.key_id) {
            return Err(Error::WrongProject);
        }
        if passphrase {
            self.passphrase_envelope = other.passphrase_envelope.clone();
        }
        if recovery {
            self.recovery_envelope = other.recovery_envelope.clone();
        }
        self.validate()?;
        Ok(self)
    }

    /// Keep `code` as the project's public route code.
    pub fn set_code(&mut self, code: &str) -> Result<()> {
        if code.len() > 64 || !code.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return Err(Error::Format("invalid project code"));
        }
        self.code = code.to_owned();
        Ok(())
    }

    /// Parse and validate a bounded, ciphertext-only keybag from JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() as u64 > MAX_KEYBAG_BYTES {
            return Err(Error::Format("keybag is too large"));
        }
        let document: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|_| Error::Format("invalid keybag JSON"))?;
        let version = document.get("format_version").and_then(serde_json::Value::as_u64);
        if version != Some(u64::from(FORMAT_VERSION)) {
            return Err(Error::Unsupported);
        }
        // Reject abandoned pre-v0.1 format_version: 1 keybags that omitted per-envelope `kdf`.
        for slot in ["passphrase_envelope", "recovery_envelope"] {
            if document.get(slot).is_some_and(|env| {
                env.is_object()
                    && env
                        .get("kdf")
                        .and_then(serde_json::Value::as_str)
                        .is_none_or(str::is_empty)
            }) {
                return Err(Error::Unsupported);
            }
        }
        let keybag: Self =
            serde_json::from_value(document).map_err(|_| Error::Format("invalid keybag JSON"))?;
        keybag.validate()?;
        Ok(keybag)
    }

    /// Serialize this validated, ciphertext-only keybag to pretty JSON bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|_| Error::Format("cannot serialize keybag"))?;
        if bytes.len() as u64 > MAX_KEYBAG_BYTES {
            return Err(Error::Format("keybag is too large"));
        }
        Ok(bytes)
    }

    /// Load a bounded, fully validated ciphertext-only keybag.
    pub fn load(path: &Path) -> Result<Self> {
        let input = File::open(path)?;
        if input.metadata()?.len() > MAX_KEYBAG_BYTES {
            return Err(Error::Format("keybag is too large"));
        }
        let mut bytes = Vec::new();
        input.take(MAX_KEYBAG_BYTES + 1).read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    /// Atomically replace this keybag after syncing its ciphertext bytes.
    /// The caller must serialize project mutation and retain the prior generation until
    /// the matching replacement filesystem has been verified.
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = self.to_bytes()?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        platform::durable::replace(path, &bytes, 0o600).map_err(io::Error::from)?;
        Ok(())
    }

    /// Open one of the two independent wrapping slots. Credential contents never appear
    /// in the returned error. Caller can separately compare the public project ID with its
    /// registered project identity before accepting a copied/moved keybag.
    pub fn unlock(&self, credential: Credential) -> Result<ProjectSecret> {
        self.validate()?;
        let payload = match credential {
            Credential::Passphrase(passphrase) => {
                check_passphrase(&passphrase)?;
                self.unwrap("passphrase", &self.passphrase_envelope, passphrase)?
            }
            Credential::Recovery(recovery) => {
                let recovery = RecoverySecret::parse(recovery)?;
                self.unwrap(
                    "recovery",
                    &self.recovery_envelope,
                    SecretString::from(recovery.expose().to_owned()),
                )?
            }
        };
        let mut decoded: SecretPayload =
            serde_json::from_slice(&payload).map_err(|_| Error::Unlock)?;
        if decoded.format_version != PAYLOAD_VERSION
            || decoded.project_id != self.project_id
            || decoded.generation != self.generation
            || decoded.secret.len() != 43
            || key_fingerprint(decoded.secret.as_bytes()) != self.key_id
        {
            return Err(Error::Unlock);
        }
        // Also require canonical, full-entropy URL-safe encoding, rather than allowing
        // arbitrary decrypted strings to reach a line-oriented helper input.
        let raw = Zeroizing::new(
            base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(decoded.secret.as_bytes())
                .map_err(|_| Error::Unlock)?,
        );
        if raw.len() != 32 {
            return Err(Error::Unlock);
        }
        Ok(ProjectSecret {
            project_id: self.project_id.clone(),
            generation: self.generation,
            key_id: self.key_id.clone(),
            value: SecretString::from(std::mem::take(&mut decoded.secret)),
        })
    }

    /// Replace only the passphrase slot. This does not re-encrypt files or revoke copied
    /// older keybags/credentials; actual key compromise requires a fresh generation. A synced
    /// copy takes the replacement at its next sync.
    pub fn change_passphrase(
        &mut self,
        secret: &ProjectSecret,
        new_passphrase: SecretString,
    ) -> Result<()> {
        self.verify_secret(secret)?;
        check_passphrase(&new_passphrase)?;
        let payload = encode_secret(secret)?;
        let replacement = self.wrap("passphrase", &payload, new_passphrase)?;
        self.passphrase_envelope = replacement;
        self.format_version = FORMAT_VERSION;
        Ok(())
    }

    /// Replace the saved recovery credential while preserving the project secret.
    /// An older copied keybag and its older code remain usable for that old generation.
    pub fn replace_recovery(&mut self, secret: &ProjectSecret) -> Result<RecoverySecret> {
        self.verify_secret(secret)?;
        let recovery = RecoverySecret::generate()?;
        let payload = encode_secret(secret)?;
        let replacement = self.wrap(
            "recovery",
            &payload,
            SecretString::from(recovery.expose().to_owned()),
        )?;
        self.recovery_envelope = replacement;
        self.format_version = FORMAT_VERSION;
        Ok(recovery)
    }

    /// Create fresh key material for a complete filesystem rewrite. This method never
    /// activates it: the caller stages/copies/verifies and atomically switches the vault.
    pub fn new_generation(&self, passphrase: SecretString) -> Result<CreatedKeybag> {
        self.validate()?;
        let generation = self
            .generation
            .checked_add(1)
            .ok_or(Error::GenerationExhausted)?;
        let mut created = Self::create_generation(&self.project_id, generation, passphrase)?;
        created.keybag.code = self.code.clone();
        Ok(created)
    }

    fn validate(&self) -> Result<()> {
        if self.format_version != FORMAT_VERSION || self.envelope_suite != ENVELOPE_SUITE {
            return Err(Error::Unsupported);
        }
        validate_project_id(&self.project_id)?;
        if self.generation == 0
            || self.key_id.len() != 64
            || !self.key_id.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(Error::Format("invalid key identity"));
        }
        self.passphrase_envelope.validate(KDF_ARGON2)?;
        self.recovery_envelope.validate(KDF_HKDF)?;
        Ok(())
    }

    fn verify_secret(&self, secret: &ProjectSecret) -> Result<()> {
        if secret.project_id != self.project_id
            || secret.generation != self.generation
            || secret.key_id != self.key_id
        {
            return Err(Error::WrongProject);
        }
        Ok(())
    }
}

    pub(crate) fn validate_project_id(project_id: &str) -> Result<()> {
    if project_id.is_empty() || project_id.len() > 256 || project_id.chars().any(char::is_control) {
        return Err(Error::Format("invalid project identity"));
    }
    Ok(())
}

fn check_passphrase(value: &SecretString) -> Result<()> {
    if value.expose_secret().len() > 4096 {
        return Err(Error::Format("credential is too long"));
    }
    if value.expose_secret().is_empty() {
        Err(Error::EmptyPassphrase)
    } else {
        Ok(())
    }
}

fn key_fingerprint(secret: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"cozy-project-vault-key-v1\0");
    hash.update(secret);
    hex::encode(hash.finalize())
}

fn encode_secret(secret: &ProjectSecret) -> Result<Zeroizing<Vec<u8>>> {
    let payload = SecretPayload {
        format_version: PAYLOAD_VERSION,
        project_id: secret.project_id.clone(),
        generation: secret.generation,
        secret: secret.value.expose_secret().to_owned(),
    };
    serde_json::to_vec(&payload)
        .map(Zeroizing::new)
        .map_err(|_| Error::Format("cannot serialize secret payload"))
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    /// How its key is derived: `argon2id` (passphrase) or `hkdf-sha256` (recovery).
    kdf: String,
    memory_kib: u32,
    iterations: u32,
    lanes: u32,
    salt: String,
    nonce: String,
    ciphertext: String,
}

impl Envelope {
    fn empty() -> Self {
        Self {
            kdf: String::new(),
            memory_kib: KDF_MEMORY_KIB,
            iterations: KDF_ITERATIONS,
            lanes: 1,
            salt: String::new(),
            nonce: String::new(),
            ciphertext: String::new(),
        }
    }
    /// A new envelope's parameters for `slot`: the passphrase's Argon2id on this machine's lanes,
    /// the recovery secret's HKDF (it is 256 random bits: nothing to stretch).
    fn fresh(slot: &str) -> Self {
        match slot {
            "recovery" => Self { kdf: KDF_HKDF.to_owned(), memory_kib: 0, iterations: 0, lanes: 0, ..Self::empty() },
            _ => Self { kdf: KDF_ARGON2.to_owned(), lanes: machine_lanes(), ..Self::empty() },
        }
    }
    /// Fixed before any KDF work: a received keybag cannot request arbitrary resources.
    fn validate(&self, kind: &str) -> Result<()> {
        let argon2 = self.memory_kib == KDF_MEMORY_KIB && self.iterations == KDF_ITERATIONS;
        let known = match self.kdf.as_str() {
            KDF_ARGON2 => kind == KDF_ARGON2 && argon2 && (1..=KDF_MAX_LANES).contains(&self.lanes),
            KDF_HKDF => kind == KDF_HKDF && self.memory_kib == 0 && self.iterations == 0 && self.lanes == 0,
            _ => false,
        };
        if !known {
            return Err(Error::Format("unsupported password derivation parameters"));
        }
        if self.salt.len() != 64
            || self.nonce.len() != 24
            || !self
                .salt
                .bytes()
                .chain(self.nonce.bytes())
                .all(|byte| byte.is_ascii_hexdigit())
            || self.ciphertext.len() > 4096
        {
            return Err(Error::Format("invalid key envelope"));
        }
        let cipher = STANDARD
            .decode(&self.ciphertext)
            .map_err(|_| Error::Format("invalid envelope encoding"))?;
        if cipher.len() < 16 || cipher.len() > MAX_SECRET_PAYLOAD + 16 {
            return Err(Error::Format("invalid envelope length"));
        }
        Ok(())
    }
}

impl Keybag {
    /// What each envelope's ciphertext is bound to: its keybag's identity, its slot and how its
    /// key is derived.
    fn aad(&self, slot: &str, envelope: &Envelope) -> Result<Vec<u8>> {
        let (project, generation, key_id) = (&self.project_id, self.generation, &self.key_id);
        let (memory, iterations, lanes) = (envelope.memory_kib, envelope.iterations, envelope.lanes);
        serde_json::to_vec(&(
            FORMAT_VERSION,
            ENVELOPE_SUITE,
            project,
            generation,
            key_id,
            slot,
            envelope.kdf.as_str(),
            memory,
            iterations,
            lanes,
        ))
        .map_err(|_| Error::Encrypt)
    }
    fn wrap(&self, slot: &str, payload: &[u8], passphrase: SecretString) -> Result<Envelope> {
        check_passphrase(&passphrase)?;
        if payload.len() > MAX_SECRET_PAYLOAD {
            return Err(Error::Encrypt);
        }
        let mut salt = [0u8; 32];
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut salt).map_err(|_| Error::Random)?;
        getrandom::fill(&mut nonce).map_err(|_| Error::Random)?;
        let fresh = Envelope::fresh(slot);
        let key = derive_key(&fresh, &passphrase, &salt)?;
        let cipher =
            LessSafeKey::new(UnboundKey::new(&AES_256_GCM, &*key).map_err(|_| Error::Encrypt)?);
        let mut body = Zeroizing::new(payload.to_vec());
        cipher
            .seal_in_place_append_tag(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(self.aad(slot, &fresh)?),
                &mut *body,
            )
            .map_err(|_| Error::Encrypt)?;
        Ok(Envelope {
            salt: hex::encode(salt),
            nonce: hex::encode(nonce),
            ciphertext: STANDARD.encode(&*body),
            ..fresh
        })
    }
    fn unwrap(
        &self,
        slot: &str,
        envelope: &Envelope,
        passphrase: SecretString,
    ) -> Result<Zeroizing<Vec<u8>>> {
        envelope.validate(if slot == "recovery" { KDF_HKDF } else { KDF_ARGON2 })?;
        check_passphrase(&passphrase)?;
        let salt = hex::decode(&envelope.salt).map_err(|_| Error::Unlock)?;
        let nonce: [u8; 12] = hex::decode(&envelope.nonce)
            .map_err(|_| Error::Unlock)?
            .try_into()
            .map_err(|_| Error::Unlock)?;
        let key = derive_key(envelope, &passphrase, &salt)?;
        let cipher =
            LessSafeKey::new(UnboundKey::new(&AES_256_GCM, &*key).map_err(|_| Error::Unlock)?);
        let mut body = Zeroizing::new(
            STANDARD
                .decode(&envelope.ciphertext)
                .map_err(|_| Error::Unlock)?,
        );
        let opened = cipher
            .open_in_place(
                Nonce::assume_unique_for_key(nonce),
                Aad::from(self.aad(slot, envelope)?),
                &mut body,
            )
            .map_err(|_| Error::Unlock)?;
        Ok(Zeroizing::new(opened.to_vec()))
    }
}

/// A passphrase slot's lanes: the machine's, at most `KDF_MAX_LANES`, stored with the slot so any
/// machine opens it.
fn machine_lanes() -> u32 {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    u32::try_from(cores).unwrap_or(KDF_MAX_LANES).clamp(1, KDF_MAX_LANES)
}

/// `envelope`'s key: one Argon2id, or HKDF for a recovery secret.
fn derive_key(envelope: &Envelope, credential: &SecretString, salt: &[u8]) -> Result<Zeroizing<[u8; 32]>> {
    if envelope.kdf == KDF_HKDF {
        let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, salt).extract(credential.expose_secret().as_bytes());
        let okm = prk.expand(&[RECOVERY_INFO], hkdf::HKDF_SHA256).map_err(|_| Error::Encrypt)?;
        let mut key = Zeroizing::new([0u8; 32]);
        okm.fill(&mut *key).map_err(|_| Error::Encrypt)?;
        return Ok(key);
    }
    let params = Params::new(envelope.memory_kib, envelope.iterations, envelope.lanes, Some(32))
        .map_err(|_| Error::Encrypt)?;
    // Argon2's allocating convenience API does not wipe its arena. Own every block so
    // intermediate password-derived material is cleared on success and every error path.
    let mut memory = Zeroizing::new(Vec::<argon2::Block>::new());
    memory
        .try_reserve_exact(params.block_count())
        .map_err(|_| Error::Encrypt)?;
    memory.resize(params.block_count(), argon2::Block::new());
    let mut key = Zeroizing::new([0u8; 32]);
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
        .hash_password_into_with_memory(
            credential.expose_secret().as_bytes(),
            salt,
            &mut *key,
            &mut memory[..],
        )
        .map_err(|_| Error::Encrypt)?;
    Ok(key)
}

fn recovery_checksum(bytes: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"cozy-project-recovery-v1\0");
    hash.update(bytes);
    hex::encode(&hash.finalize()[..4])
}

fn format_recovery(bytes: &[u8]) -> String {
    let encoded = Zeroizing::new(hex::encode(bytes));
    let mut text = String::with_capacity(87);
    text.push_str(RECOVERY_PREFIX);
    for group in encoded.as_bytes().chunks(8) {
        text.push('-');
        // hex::encode always contains ASCII.
        for byte in group {
            text.push(char::from(*byte));
        }
    }
    text.push('-');
    text.push_str(&recovery_checksum(bytes));
    text
}

/// Viewing timeout configuration; it does not authorize a separate serving session.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionPolicy {
    pub idle_seconds: Option<u64>,
    pub maximum_seconds: Option<u64>,
}

impl Default for SessionPolicy {
    fn default() -> Self {
        Self {
            idle_seconds: Some(15 * 60),
            maximum_seconds: None,
        }
    }
}

/// What holds a session open ([`SessionTimer::hold`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hold {
    /// Nothing: both clocks run.
    #[default]
    Nothing,
    /// Work that hasn't begun (a run its machine hasn't started): the idle clock waits, the maximum doesn't (cl-1082).
    Waiting,
    /// Work going: neither clock ends the session.
    Working,
}

/// When a limit of `seconds` from `since` ends: the earlier of its wall and monotonic ends.
pub fn limit_end(since: Instant, since_wall: SystemTime, seconds: u64) -> Option<SystemTime> {
    let (wall, now, limit) = (SystemTime::now(), Instant::now(), Duration::from_secs(seconds));
    let monotonic = wall.checked_add((since + limit).saturating_duration_since(now));
    since_wall.checked_add(limit).into_iter().chain(monotonic).min()
}

/// Explicit viewing activity and expiration. Reading status never extends a session.
/// This holds no key and does not claim to lock/unmount a provider; Calcifer owns that.
pub struct SessionTimer {
    policy: SessionPolicy,
    opened: Instant,
    opened_wall: SystemTime,
    activity: Instant,
    activity_wall: SystemTime,
    expired: AtomicBool,
    /// What holds the session open ([`SessionTimer::hold`]).
    held: Hold,
}

impl SessionTimer {
    pub fn new(policy: SessionPolicy) -> Self {
        let now = Instant::now();
        let wall = SystemTime::now();
        Self {
            policy,
            opened: now,
            opened_wall: wall,
            activity: now,
            activity_wall: wall,
            expired: AtomicBool::new(false),
            held: Hold::Nothing,
        }
    }

    /// Restores a viewing timer from persisted wall-clock timestamps after adoption of a detached
    /// mount supervisor. Marks `expired` if the wall clock moved backwards before `opened_wall` or
    /// `activity_wall`, or if either configured limit has already elapsed.
    pub fn restore(policy: SessionPolicy, opened_wall: SystemTime, activity_wall: SystemTime) -> Self {
        let now = Instant::now();
        let wall = SystemTime::now();
        let (opened_elapsed, activity_elapsed, backwards) = match (
            wall.duration_since(opened_wall),
            wall.duration_since(activity_wall),
        ) {
            (Ok(opened), Ok(activity)) => (opened, activity, false),
            _ => (Duration::ZERO, Duration::ZERO, true),
        };
        let opened = now.checked_sub(opened_elapsed).unwrap_or(now);
        let activity = now.checked_sub(activity_elapsed).unwrap_or(now);
        let already_expired = backwards
            || policy
                .idle_seconds
                .is_some_and(|seconds| activity_elapsed >= Duration::from_secs(seconds))
            || policy
                .maximum_seconds
                .is_some_and(|seconds| opened_elapsed >= Duration::from_secs(seconds));
        Self {
            policy,
            opened,
            opened_wall,
            activity,
            activity_wall,
            expired: AtomicBool::new(already_expired),
            held: Hold::Nothing,
        }
    }

    /// Work going (`working`: a run its machine began, a render) holds the session open: neither its idle limit nor its
    /// maximum ends it meanwhile, a suspend included. Work that hasn't begun holds only the idle limit. The idle clock starts
    /// again when the last of it ends, and a maximum reached meanwhile ends it then. A backwards clock jump still ends it.
    pub fn hold(&mut self, held: Hold) {
        if self.held != Hold::Nothing && held == Hold::Nothing {
            self.activity = Instant::now();
            self.activity_wall = SystemTime::now();
        }
        self.held = held;
    }

    /// Whether work alone holds the session past a limit it holds (cl-1064): work going, its idle limit or its maximum; work not
    /// begun, its idle limit (its maximum ends the session anyway). A lock then waits on that work's machine.
    pub fn held_past_limit(&self) -> bool {
        self.held_until().is_some_and(|until| until <= SystemTime::now())
    }

    /// An expired timer cannot be revived by delayed interaction or a heartbeat.
    /// Reauthorization creates a new timer instead.
    pub fn activity(&mut self) -> bool {
        if self.expired() {
            return false;
        }
        self.activity = Instant::now();
        self.activity_wall = SystemTime::now();
        true
    }

    /// Wall time also catches suspend on platforms whose monotonic clock pauses.
    /// A backwards wall-clock jump is treated as expiration, not extra unlocked time.
    pub fn expired(&self) -> bool {
        if self.expired.load(Ordering::Relaxed) {
            return true;
        }
        let wall = SystemTime::now();
        let clocks = wall
            .duration_since(self.opened_wall)
            .ok()
            .zip(wall.duration_since(self.activity_wall).ok());
        let Some((open_wall, activity_wall)) = clocks else {
            self.expired.store(true, Ordering::Relaxed);
            return true;
        };
        let expired = self.held == Hold::Nothing && self.policy.idle_seconds.is_some_and(|seconds| {
            let limit = Duration::from_secs(seconds);
            self.activity.elapsed() >= limit || activity_wall >= limit
        }) || self.held != Hold::Working && self.policy.maximum_seconds.is_some_and(|seconds| {
            let limit = Duration::from_secs(seconds);
            self.opened.elapsed() >= limit || open_wall >= limit
        });
        if expired {
            self.expired.store(true, Ordering::Relaxed);
        }
        expired
    }

    /// When [`SessionTimer::expired`] turns true if nothing moves it: the earlier of each limit's
    /// wall and monotonic ends. None while work goes, or with no limit; only the maximum's while work waits.
    pub fn deadline(&self) -> Option<SystemTime> {
        if self.held == Hold::Working {
            return None;
        }
        let maximum = self.maximum_end();
        let idle = self.idle_end().filter(|_| self.held == Hold::Nothing);
        idle.into_iter().chain(maximum).min()
    }

    /// When work holding the session passes a limit it holds, and [`SessionTimer::held_past_limit`] turns true (cl-1064): a clock
    /// asks then whether that work's machine answers. None while nothing holds it, or with no such limit.
    pub fn held_until(&self) -> Option<SystemTime> {
        match self.held {
            Hold::Nothing => None,
            Hold::Waiting => self.idle_end(),
            Hold::Working => self.idle_end().into_iter().chain(self.maximum_end()).min(),
        }
    }

    fn idle_end(&self) -> Option<SystemTime> {
        self.policy.idle_seconds.and_then(|seconds| limit_end(self.activity, self.activity_wall, seconds))
    }

    fn maximum_end(&self) -> Option<SystemTime> {
        self.policy.maximum_seconds.and_then(|seconds| limit_end(self.opened, self.opened_wall, seconds))
    }

    pub fn policy(&self) -> SessionPolicy {
        self.policy
    }

    /// What holds the session open.
    pub fn held(&self) -> Hold {
        self.held
    }
}
}

#[cfg(feature = "keybag")]
pub use keybag_impl::{
    CreatedKeybag, Credential, ENVELOPE_SUITE, FORMAT_VERSION, Hold, KEYBAG_FILE, Keybag,
    KeybagInfo, KeybagSlots, MAX_KEYBAG_BYTES, ProjectSecret, RecoverySecret, SecretString, SessionPolicy,
    SessionTimer, limit_end,
};
#[cfg(feature = "keybag")]
pub(crate) use keybag_impl::validate_project_id;

#[cfg(all(test, feature = "keybag"))]
mod restore_tests {
    use super::*;

    #[test]
    fn restore_preserves_unexpired_session_and_marks_elapsed_or_backwards_clock_expired() {
        let now = SystemTime::now();
        let active = SessionTimer::restore(
            SessionPolicy {
                idle_seconds: Some(600),
                maximum_seconds: Some(1200),
            },
            now - Duration::from_secs(10),
            now - Duration::from_secs(5),
        );
        assert!(!active.expired());
        assert!(active.deadline().is_some());

        let idle_elapsed = SessionTimer::restore(
            SessionPolicy {
                idle_seconds: Some(10),
                maximum_seconds: None,
            },
            now - Duration::from_secs(60),
            now - Duration::from_secs(20),
        );
        assert!(idle_elapsed.expired());

        let hard_elapsed = SessionTimer::restore(
            SessionPolicy {
                idle_seconds: Some(600),
                maximum_seconds: Some(30),
            },
            now - Duration::from_secs(45),
            now - Duration::from_secs(1),
        );
        assert!(hard_elapsed.expired());

        let future = now + Duration::from_secs(60);
        let backwards = SessionTimer::restore(
            SessionPolicy {
                idle_seconds: Some(600),
                maximum_seconds: None,
            },
            future,
            future,
        );
        assert!(backwards.expired(), "backwards wall-clock jump must expire immediately");
    }

    #[test]
    fn v1_keybag_roundtrip_and_rejects_legacy_formats() {
        let created = Keybag::create("proj-v1", SecretString::from("test-passphrase".to_owned())).unwrap();
        assert_eq!(created.keybag.info().format_version, 1);
        let bytes = created.keybag.to_bytes().unwrap();
        let reloaded = Keybag::from_bytes(&bytes).unwrap();
        let by_pass = reloaded
            .unlock(Credential::Passphrase(SecretString::from("test-passphrase".to_owned())))
            .unwrap();
        let by_rec = reloaded
            .unlock(Credential::Recovery(SecretString::from(created.recovery_secret.expose().to_owned())))
            .unwrap();
        assert_eq!(by_pass.project_id(), "proj-v1");
        assert_eq!(by_rec.project_id(), "proj-v1");

        // Legacy format_version 2 and 3 fail cleanly as Unsupported.
        for legacy_ver in [2u64, 3u64] {
            let mut doc: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            doc["format_version"] = serde_json::json!(legacy_ver);
            assert!(matches!(
                Keybag::from_bytes(&serde_json::to_vec(&doc).unwrap()),
                Err(Error::Unsupported)
            ));
        }

        // Abandoned pre-v0.1 format_version: 1 keybag lacking `kdf` fails cleanly as Unsupported.
        let mut legacy_v1: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        legacy_v1["passphrase_envelope"].as_object_mut().unwrap().remove("kdf");
        assert!(matches!(
            Keybag::from_bytes(&serde_json::to_vec(&legacy_v1).unwrap()),
            Err(Error::Unsupported)
        ));
    }

    #[test]
    fn a_keybag_with_another_s_slot_opens_with_both() {
        let pass = |text: &str| Credential::Passphrase(SecretString::from(text.to_owned()));
        let recover = |secret: &RecoverySecret| Credential::Recovery(SecretString::from(secret.expose().to_owned()));
        let created = Keybag::create("proj", SecretString::from("one".to_owned())).unwrap();
        let (mut here, mut there) = (created.keybag.clone(), created.keybag.clone());
        here.change_passphrase(&created.secret, SecretString::from("two".to_owned())).unwrap();
        let second = there.replace_recovery(&created.secret).unwrap();
        let (was, passphrase, recovery) = (created.keybag.slots().unwrap(), here.slots().unwrap(), there.slots().unwrap());
        assert!(passphrase.passphrase != was.passphrase && passphrase.recovery == was.recovery);
        assert!(recovery.passphrase == was.passphrase && recovery.recovery != was.recovery);

        let both = Keybag::from_bytes(&here.with_slots_of(&there, false, true).unwrap().to_bytes().unwrap()).unwrap();
        assert_eq!(both.slots().unwrap(), KeybagSlots { passphrase: passphrase.passphrase, recovery: recovery.recovery });
        for opens in [pass("two"), recover(&second)] {
            assert_eq!(both.unlock(opens).unwrap().project_id(), "proj");
        }
        for refused in [pass("one"), recover(&created.recovery_secret)] {
            assert!(both.unlock(refused).is_err());
        }
        let other = Keybag::create("proj", SecretString::from("one".to_owned())).unwrap().keybag;
        assert!(matches!(other.with_slots_of(&both, true, false), Err(Error::WrongProject)));
    }
}
