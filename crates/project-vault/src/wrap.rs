//! Uniform client-key-only worker vault keybags, X.509 SPKI identity extraction, HMAC blob naming,
//! and deterministic SPKI-bound worker scope/key derivation.
//!
//! Zero key material ever touches worker disk: [`WorkerKeybag`] (version 2) stores only the scope
//! identifier and a keyed `HMAC-SHA256` check tag (`key_check_mac`) used to verify client-supplied
//! scope keys in constant time.
//!
//! All cryptographic primitives come directly from `aws-lc-rs`:
//! - `aws_lc_rs::hkdf::HKDF_SHA256`
//! - `aws_lc_rs::hmac::HMAC_SHA256`
//! - `aws_lc_rs::constant_time::verify_slices_are_equal`
//! - `aws_lc_rs::rand::SystemRandom`
use std::{
    fmt,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::Path,
};

use aws_lc_rs::{
    constant_time::verify_slices_are_equal,
    hkdf, hmac,
    rand::{SecureRandom, SystemRandom},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::{Error, Result, blob::BlobKey};

/// Current `WorkerKeybag` format version (uniform client-key-only, zero wrapped key slots).
pub const WORKER_KEYBAG_VERSION: u32 = 2;
/// Maximum accepted on-disk `WorkerKeybag` size (64 KiB).
pub const MAX_WORKER_KEYBAG_BYTES: u64 = 64 * 1024;

const KEYCHECK_DOMAIN: &[u8] = b"cozy-worker-keycheck/1\0";
const BLOB_NAME_DOMAIN: &[u8] = b"cozy-blob-name/1\0";
const WORKER_ROOT_INFO: &[u8] = b"cozy-worker-root/2";
const WORKER_SCOPE_ID_INFO: &[u8] = b"cozy-worker-scope-id/2";
const WORKER_VAULT_KEY_INFO: &[u8] = b"cozy-worker-vault-key/2";
const SCRATCH_LABEL: &[u8] = b"scratch";

/// Computes a deterministic, scope-keyed HMAC-SHA256 filename for an on-disk encrypted blob:
/// `hex(HMAC-SHA256(key, "cozy-blob-name/1\0" || logical_name))`.
///
/// Prevents raw SHA-256 digests, run IDs, or output names from appearing in directory listings.
pub fn hmac_blob_name(key: &[u8; 32], logical_name: &str) -> String {
    let hmac_key = hmac::Key::new(hmac::HMAC_SHA256, key);
    let mut ctx = hmac::Context::with_key(&hmac_key);
    ctx.update(BLOB_NAME_DOMAIN);
    ctx.update(logical_name.as_bytes());
    hex::encode(ctx.sign().as_ref())
}

/// Parses one strict ASN.1 DER TLV element from `input`.
/// Returns `(tag, full_tlv, value, remainder)`.
fn read_der_tlv(input: &[u8]) -> Result<(u8, &[u8], &[u8], &[u8])> {
    if input.len() < 2 {
        return Err(Error::Format("truncated DER TLV"));
    }
    let tag = input[0];
    if (tag & 0x1F) == 0x1F {
        return Err(Error::Format("unsupported DER high-tag-number form"));
    }
    let len_byte = input[1];
    let (header_len, value_len) = if (len_byte & 0x80) == 0 {
        (2usize, usize::from(len_byte))
    } else {
        let count = usize::from(len_byte & 0x7F);
        if count == 0 || count > 4 {
            return Err(Error::Format("invalid DER length encoding"));
        }
        if input.len() < 2 + count {
            return Err(Error::Format("truncated DER length bytes"));
        }
        if input[2] == 0 {
            return Err(Error::Format("non-canonical DER length leading zero"));
        }
        let mut len = 0usize;
        for &b in &input[2..2 + count] {
            len = (len << 8) | usize::from(b);
        }
        if len < 128 {
            return Err(Error::Format("non-canonical DER short length in long form"));
        }
        (2 + count, len)
    };
    let total = header_len
        .checked_add(value_len)
        .ok_or(Error::Format("DER length overflow"))?;
    if total > input.len() {
        return Err(Error::Format("DER value exceeds input buffer"));
    }
    Ok((tag, &input[..total], &input[header_len..total], &input[total..]))
}

/// Extracts the exact DER-encoded `SubjectPublicKeyInfo` TLV bytes from an X.509 certificate.
///
/// Algorithm-agnostic: navigates RFC 5280 `Certificate -> TBSCertificate -> SubjectPublicKeyInfo`
/// without inspecting or restricting signature/key OIDs, so it works identically for ECDSA P-256,
/// RSA, Ed25519, ML-DSA-65, and any future X.509v3 key algorithm.
pub fn x509_spki_der(cert_der: &[u8]) -> Result<&[u8]> {
    // Certificate ::= SEQUENCE { tbsCertificate, signatureAlgorithm, signatureValue }
    let (cert_tag, _, cert_body, cert_rest) = read_der_tlv(cert_der)?;
    if cert_tag != 0x30 || !cert_rest.is_empty() {
        return Err(Error::Format("X.509 certificate must be a single DER SEQUENCE"));
    }
    // TBSCertificate ::= SEQUENCE { ... }
    let (tbs_tag, _, mut cursor, _) = read_der_tlv(cert_body)?;
    if tbs_tag != 0x30 {
        return Err(Error::Format("X.509 TBSCertificate must be a DER SEQUENCE"));
    }
    // Optional version: [0] EXPLICIT Version DEFAULT v1 (tag 0xA0)
    if cursor.first() == Some(&0xA0) {
        let (_, _, _, rest) = read_der_tlv(cursor)?;
        cursor = rest;
    }
    // serialNumber: INTEGER (0x02)
    let (serial_tag, _, _, rest) = read_der_tlv(cursor)?;
    if serial_tag != 0x02 {
        return Err(Error::Format("X.509 serialNumber must be a DER INTEGER"));
    }
    cursor = rest;
    // signature (AlgorithmIdentifier), issuer (Name), validity (Validity), subject (Name):
    // all four are DER SEQUENCEs (0x30).
    for _ in 0..4 {
        let (tag, _, _, rest) = read_der_tlv(cursor)?;
        if tag != 0x30 {
            return Err(Error::Format("X.509 TBSCertificate field must be a DER SEQUENCE"));
        }
        cursor = rest;
    }
    // subjectPublicKeyInfo: SEQUENCE { algorithm AlgorithmIdentifier (0x30), subjectPublicKey BIT STRING (0x03) }
    let (spki_tag, spki_tlv, spki_body, _) = read_der_tlv(cursor)?;
    if spki_tag != 0x30 || spki_body.is_empty() {
        return Err(Error::Format(
            "X.509 SubjectPublicKeyInfo must be a non-empty DER SEQUENCE",
        ));
    }
    let (alg_tag, _, alg_body, after_alg) = read_der_tlv(spki_body)?;
    if alg_tag != 0x30 || alg_body.is_empty() {
        return Err(Error::Format(
            "X.509 SubjectPublicKeyInfo algorithm must be a DER SEQUENCE",
        ));
    }
    let (pk_tag, _, pk_body, after_pk) = read_der_tlv(after_alg)?;
    if pk_tag != 0x03 || pk_body.is_empty() || !after_pk.is_empty() {
        return Err(Error::Format(
            "X.509 SubjectPublicKeyInfo must end with a BIT STRING",
        ));
    }
    Ok(spki_tlv)
}

/// Computes `worker_spki_id = SHA-256(SubjectPublicKeyInfo DER)` from a DER-encoded X.509 leaf
/// certificate.
///
/// Binding worker vaults to the certificate's `SubjectPublicKeyInfo` rather than the full leaf
/// digest allows certificate metadata (validity window, serial, SANs) to be renewed around the
/// same public key without invalidating the encrypted cache.
pub fn x509_spki_sha256(cert_der: &[u8]) -> Result<[u8; 32]> {
    let spki_der = x509_spki_der(cert_der)?;
    Ok(Sha256::digest(spki_der).into())
}

/// On-disk key-check metadata for one encrypted worker vault scope (`project:<opaque_id>` or
/// `scratch:<opaque_id>`).
///
/// Stores ZERO key material and ZERO wrapped key slots: every worker vault scope is strictly
/// client-key-only in RAM. On restart or explicit lock, only an authorized client able to
/// re-derive `K_scope_worker` from its own secret and the worker's verified TLS SPKI can unlock
/// the scope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerKeybag {
    pub version: u32,
    pub scope_id: String,
    /// Hex-encoded `HMAC-SHA256(K_scope, "cozy-worker-keycheck/1\0" || scope_id)`.
    pub key_check_mac: String,
}

impl WorkerKeybag {
    /// Creates a new version-2 `WorkerKeybag` for `scope_id` authenticated by `key`.
    pub fn new(scope_id: &str, key: &[u8; 32]) -> Self {
        Self {
            version: WORKER_KEYBAG_VERSION,
            scope_id: scope_id.to_owned(),
            key_check_mac: Self::compute_key_check_mac(scope_id, key),
        }
    }

    /// Computes `hex(HMAC-SHA256(key, "cozy-worker-keycheck/1\0" || scope_id))`.
    pub fn compute_key_check_mac(scope_id: &str, key: &[u8; 32]) -> String {
        let hmac_key = hmac::Key::new(hmac::HMAC_SHA256, key);
        let mut ctx = hmac::Context::with_key(&hmac_key);
        ctx.update(KEYCHECK_DOMAIN);
        ctx.update(scope_id.as_bytes());
        hex::encode(ctx.sign().as_ref())
    }

    /// Constant-time check that `candidate` matches `self.key_check_mac`.
    pub fn verify_key(&self, candidate: &[u8; 32]) -> bool {
        let Ok(expected) = hex::decode(&self.key_check_mac) else {
            return false;
        };
        if expected.len() != 32 {
            return false;
        }
        let hmac_key = hmac::Key::new(hmac::HMAC_SHA256, candidate);
        let mut ctx = hmac::Context::with_key(&hmac_key);
        ctx.update(KEYCHECK_DOMAIN);
        ctx.update(self.scope_id.as_bytes());
        let actual = ctx.sign();
        verify_slices_are_equal(actual.as_ref(), &expected).is_ok()
    }

    /// Validates structural invariants of this keybag.
    pub fn validate(&self) -> Result<()> {
        if self.version != WORKER_KEYBAG_VERSION {
            return Err(Error::Unsupported);
        }
        if self.scope_id.is_empty() || self.scope_id.len() > 128 {
            return Err(Error::Format("invalid worker keybag scope_id"));
        }
        if self.key_check_mac.len() != 64
            || !self.key_check_mac.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(Error::Format("invalid worker keybag key_check_mac"));
        }
        Ok(())
    }

    /// Loads and validates a `WorkerKeybag` from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let meta = fs::metadata(path)?;
        if meta.len() > MAX_WORKER_KEYBAG_BYTES {
            return Err(Error::Format("worker keybag is too large"));
        }
        let bytes = fs::read(path)?;
        let bag: Self = serde_json::from_slice(&bytes)
            .map_err(|_| Error::Format("invalid worker keybag JSON"))?;
        bag.validate()?;
        Ok(bag)
    }

    /// Atomically saves this `WorkerKeybag` with mode `0o600`.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|_| Error::Format("cannot serialize worker keybag"))?;
        atomic_write_private(path, &bytes)
    }
}

/// One-way RAM-only intermediate root derived from `(ProjectSecret, project_id, generation)` via
/// `HKDF-SHA256(ProjectSecret, salt = project_id || generation.to_be_bytes(), info = "cozy-worker-root/2")`.
///
/// Allows callers (e.g. `Machine`) to lazily derive per-worker SPKI-bound `(scope_id_W, K_proj_worker_W)`
/// without ever exposing or copying `ProjectSecret` outside vault management.
#[derive(Clone)]
pub struct WorkerProjectRoot(Zeroizing<[u8; 32]>);

impl fmt::Debug for WorkerProjectRoot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("WorkerProjectRoot([REDACTED])")
    }
}

impl WorkerProjectRoot {
    /// Wraps previously HKDF-derived 32-byte one-way intermediate root key material.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(Zeroizing::new(bytes))
    }

    /// Exposes the raw 32-byte one-way intermediate root slice.
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Derives `scope_id_W = "project:" + hex(HKDF(root, salt = worker_spki_id, info = "cozy-worker-scope-id/2")[..16])`.
    pub fn scope_id(&self, worker_spki_id: &[u8; 32]) -> Result<String> {
        derive_prefixed_scope_id("project", self.0.as_slice(), worker_spki_id)
    }

    /// Derives `K_proj_worker_W = HKDF(root, salt = scope_id_W || worker_spki_id, info = "cozy-worker-vault-key/2")`.
    pub fn vault_key(&self, scope_id: &str, worker_spki_id: &[u8; 32]) -> Result<BlobKey> {
        derive_spki_vault_key(self.0.as_slice(), scope_id, worker_spki_id)
    }

    /// Derives both `(scope_id_W, K_proj_worker_W)` for `worker_spki_id`.
    pub fn derive_scope(&self, worker_spki_id: &[u8; 32]) -> Result<(String, BlobKey)> {
        let scope_id = self.scope_id(worker_spki_id)?;
        let key = self.vault_key(&scope_id, worker_spki_id)?;
        Ok((scope_id, key))
    }
}

/// Derives the one-way intermediate [`WorkerProjectRoot`] from raw project secret bytes,
/// `project_id`, and `generation`.
pub fn worker_project_root_from_raw(
    secret_bytes: &[u8],
    project_id: &str,
    generation: u64,
) -> Result<WorkerProjectRoot> {
    if secret_bytes.is_empty() || project_id.is_empty() || generation == 0 {
        return Err(Error::Format("invalid worker project scope parameters"));
    }
    let mut salt = Vec::with_capacity(project_id.len() + 8);
    salt.extend_from_slice(project_id.as_bytes());
    salt.extend_from_slice(&generation.to_be_bytes());
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &salt).extract(secret_bytes);
    let okm = prk
        .expand(&[WORKER_ROOT_INFO], hkdf::HKDF_SHA256)
        .map_err(|_| Error::Encrypt)?;
    let mut raw = Zeroizing::new([0u8; 32]);
    okm.fill(&mut *raw).map_err(|_| Error::Encrypt)?;
    Ok(WorkerProjectRoot(raw))
}

/// Derives the one-way intermediate [`WorkerProjectRoot`] from an unlocked [`crate::ProjectSecret`].
#[cfg(feature = "keybag")]
pub fn worker_project_root(secret: &crate::ProjectSecret) -> Result<WorkerProjectRoot> {
    secret.with_bytes(|ikm| {
        worker_project_root_from_raw(ikm, secret.project_id(), secret.generation())
    })
}

fn derive_prefixed_scope_id(prefix: &str, ikm: &[u8], salt: &[u8]) -> Result<String> {
    if ikm.is_empty() || salt.is_empty() {
        return Err(Error::Format("invalid worker scope parameters"));
    }
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, salt).extract(ikm);
    let okm = prk
        .expand(&[WORKER_SCOPE_ID_INFO], hkdf::HKDF_SHA256)
        .map_err(|_| Error::Encrypt)?;
    let mut raw = [0u8; 32];
    okm.fill(&mut raw).map_err(|_| Error::Encrypt)?;
    Ok(format!("{prefix}:{}", hex::encode(&raw[..16])))
}

fn derive_spki_vault_key(
    ikm: &[u8],
    scope_id: &str,
    worker_spki_id: &[u8; 32],
) -> Result<BlobKey> {
    if ikm.is_empty() || scope_id.is_empty() {
        return Err(Error::Format("invalid worker vault key parameters"));
    }
    let mut salt = Vec::with_capacity(scope_id.len() + 32);
    salt.extend_from_slice(scope_id.as_bytes());
    salt.extend_from_slice(worker_spki_id);
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &salt).extract(ikm);
    let okm = prk
        .expand(&[WORKER_VAULT_KEY_INFO], hkdf::HKDF_SHA256)
        .map_err(|_| Error::Encrypt)?;
    let mut raw = Zeroizing::new([0u8; 32]);
    okm.fill(&mut *raw).map_err(|_| Error::Encrypt)?;
    Ok(BlobKey::from_bytes(*raw))
}

/// Deterministic opaque SPKI-bound remote worker project scope ID derived from raw project secret
/// bytes: `project:<32 lowercase hex chars>`.
///
/// The worker never learns plaintext project IDs or names, and two workers with distinct TLS keys
/// receive cryptographically independent scope IDs.
pub fn worker_scope_id_from_raw(
    secret_bytes: &[u8],
    project_id: &str,
    generation: u64,
    worker_spki_id: &[u8; 32],
) -> Result<String> {
    worker_project_root_from_raw(secret_bytes, project_id, generation)?.scope_id(worker_spki_id)
}

/// Deterministic 32-byte SPKI-bound remote worker vault key (`K_proj_worker_W`) derived via
/// HKDF-SHA256 from raw project secret bytes, `(project_id, generation)`, `scope_id`, and
/// `worker_spki_id`. Never stored on disk on either client or worker.
pub fn worker_vault_key_from_raw(
    secret_bytes: &[u8],
    project_id: &str,
    generation: u64,
    scope_id: &str,
    worker_spki_id: &[u8; 32],
) -> Result<BlobKey> {
    worker_project_root_from_raw(secret_bytes, project_id, generation)?
        .vault_key(scope_id, worker_spki_id)
}

/// Deterministic opaque SPKI-bound remote worker project scope ID derived from an unlocked
/// [`crate::ProjectSecret`].
#[cfg(feature = "keybag")]
pub fn worker_scope_id(
    secret: &crate::ProjectSecret,
    project_id: &str,
    worker_spki_id: &[u8; 32],
) -> Result<String> {
    if secret.project_id() != project_id {
        return Err(Error::WrongProject);
    }
    worker_project_root(secret)?.scope_id(worker_spki_id)
}

/// Deterministic 32-byte SPKI-bound remote worker vault key (`K_proj_worker_W`) derived from an
/// unlocked [`crate::ProjectSecret`], `scope_id`, and `worker_spki_id`.
#[cfg(feature = "keybag")]
pub fn worker_vault_key(
    secret: &crate::ProjectSecret,
    scope_id: &str,
    worker_spki_id: &[u8; 32],
) -> Result<BlobKey> {
    worker_project_root(secret)?.vault_key(scope_id, worker_spki_id)
}

/// Deterministic opaque SPKI-bound non-project scratch scope ID:
/// `scratch:<32 lowercase hex chars>`, bound to `(scratch_secret, worker_spki_id)`.
pub fn scratch_scope_id(
    scratch_secret: &[u8; 32],
    worker_spki_id: &[u8; 32],
) -> Result<String> {
    let mut salt = Vec::with_capacity(SCRATCH_LABEL.len() + 32);
    salt.extend_from_slice(SCRATCH_LABEL);
    salt.extend_from_slice(worker_spki_id);
    derive_prefixed_scope_id("scratch", scratch_secret, &salt)
}

/// Deterministic 32-byte SPKI-bound non-project scratch vault key (`K_scratch_worker_W`):
/// `HKDF-SHA256(scratch_secret, salt = scope_id || worker_spki_id, info = "cozy-worker-vault-key/2")`.
pub fn scratch_vault_key(
    scratch_secret: &[u8; 32],
    scope_id: &str,
    worker_spki_id: &[u8; 32],
) -> Result<BlobKey> {
    derive_spki_vault_key(scratch_secret, scope_id, worker_spki_id)
}

/// Local 32-byte device scratch secret stored with mode `0o600` in Calcifer's state directory.
///
/// Used for non-project remote worker runs so they use the exact same uniform SPKI-bound
/// RAM-only client-key unlock flow as encrypted projects (`scratch:<hex>`).
#[derive(Clone)]
pub struct ScratchVaultSecret(Zeroizing<[u8; 32]>);

impl fmt::Debug for ScratchVaultSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ScratchVaultSecret([REDACTED])")
    }
}

impl ScratchVaultSecret {
    /// Generates a fresh random 32-byte scratch secret using `aws-lc-rs`.
    pub fn generate() -> Result<Self> {
        let mut raw = Zeroizing::new([0u8; 32]);
        SystemRandom::new()
            .fill(&mut *raw)
            .map_err(|_| Error::Random)?;
        Ok(Self(raw))
    }

    /// Constructs a `ScratchVaultSecret` from 32 raw secret bytes.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(Zeroizing::new(bytes))
    }

    /// Loads an existing 32-byte scratch secret from `path`, or generates and atomically saves
    /// one with mode `0o600` if `path` does not exist.
    pub fn load_or_create(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(bytes) => {
                let bytes = Zeroizing::new(bytes);
                let raw: [u8; 32] = bytes
                    .as_slice()
                    .try_into()
                    .map_err(|_| Error::Format("invalid scratch vault secret length"))?;
                Ok(Self(Zeroizing::new(raw)))
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let secret = Self::generate()?;
                atomic_write_private(path, &*secret.0)?;
                Ok(secret)
            }
            Err(err) => Err(Error::Io(err)),
        }
    }

    /// Derives `scratch:<32 hex>` bound to `worker_spki_id`.
    pub fn scope_id(&self, worker_spki_id: &[u8; 32]) -> Result<String> {
        scratch_scope_id(&self.0, worker_spki_id)
    }

    /// Derives `K_scratch_worker_W` bound to `(scope_id, worker_spki_id)`.
    pub fn vault_key(&self, scope_id: &str, worker_spki_id: &[u8; 32]) -> Result<BlobKey> {
        scratch_vault_key(&self.0, scope_id, worker_spki_id)
    }

    /// Derives both `(scratch:<hex>, K_scratch_worker_W)` for `worker_spki_id`.
    pub fn derive_scope(&self, worker_spki_id: &[u8; 32]) -> Result<(String, BlobKey)> {
        let scope_id = self.scope_id(worker_spki_id)?;
        let key = self.vault_key(&scope_id, worker_spki_id)?;
        Ok((scope_id, key))
    }
}

fn atomic_write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut rand_bytes = [0u8; 8];
    SystemRandom::new()
        .fill(&mut rand_bytes)
        .map_err(|_| Error::Random)?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("keybag");
    let tmp = parent.join(format!(".{name}.tmp-{}", hex::encode(rand_bytes)));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_res = (|| -> io::Result<()> {
        let mut file = opts.open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(Error::Io(err));
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(Error::Io(err));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn der_encode_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
        let mut out = vec![tag];
        let len = body.len();
        if len < 128 {
            out.push(len as u8);
        } else if len <= 0xFF {
            out.push(0x81);
            out.push(len as u8);
        } else if len <= 0xFFFF {
            out.push(0x82);
            out.push((len >> 8) as u8);
            out.push((len & 0xFF) as u8);
        } else {
            out.push(0x83);
            out.push((len >> 16) as u8);
            out.push(((len >> 8) & 0xFF) as u8);
            out.push((len & 0xFF) as u8);
        }
        out.extend_from_slice(body);
        out
    }

    fn build_synthetic_x509_v3(serial: u8, alg_id_body: &[u8], spki_tlv: &[u8]) -> Vec<u8> {
        let version = der_encode_tlv(0xA0, &der_encode_tlv(0x02, &[0x02])); // v3
        let serial = der_encode_tlv(0x02, &[serial]);
        let sig_alg = der_encode_tlv(0x30, alg_id_body);
        let issuer = der_encode_tlv(0x30, &[]);
        let validity = der_encode_tlv(0x30, &[]);
        let subject = der_encode_tlv(0x30, &[]);

        let mut tbs_body = Vec::new();
        tbs_body.extend_from_slice(&version);
        tbs_body.extend_from_slice(&serial);
        tbs_body.extend_from_slice(&sig_alg);
        tbs_body.extend_from_slice(&issuer);
        tbs_body.extend_from_slice(&validity);
        tbs_body.extend_from_slice(&subject);
        tbs_body.extend_from_slice(spki_tlv);
        let tbs = der_encode_tlv(0x30, &tbs_body);

        let sig_val = der_encode_tlv(0x03, &[0x00, 0xDE, 0xAD, 0xBE, 0xEF]);
        let mut cert_body = Vec::new();
        cert_body.extend_from_slice(&tbs);
        cert_body.extend_from_slice(&sig_alg);
        cert_body.extend_from_slice(&sig_val);
        der_encode_tlv(0x30, &cert_body)
    }

    #[test]
    fn x509_spki_extraction_supports_p256_and_mldsa65_and_survives_cert_renewal() {
        // 1. ECDSA P-256 SPKI: id-ecPublicKey (1.2.840.10045.2.1) + prime256v1 (1.2.840.10045.3.1.7)
        let p256_alg = der_encode_tlv(
            0x30,
            &[
                0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01, // 1.2.840.10045.2.1
                0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, // 1.2.840.10045.3.1.7
            ],
        );
        let mut p256_key_bits = vec![0x00, 0x04]; // unused-bits=0, uncompressed point 0x04
        p256_key_bits.extend_from_slice(&[0x42u8; 64]);
        let mut p256_spki_body = p256_alg.clone();
        p256_spki_body.extend_from_slice(&der_encode_tlv(0x03, &p256_key_bits));
        let p256_spki = der_encode_tlv(0x30, &p256_spki_body);

        let p256_cert_1 = build_synthetic_x509_v3(0x01, &[0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02], &p256_spki);
        let p256_cert_renewed = build_synthetic_x509_v3(0x02, &[0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02], &p256_spki);
        assert_ne!(p256_cert_1, p256_cert_renewed);

        let extracted_p256 = x509_spki_der(&p256_cert_1).unwrap();
        assert_eq!(extracted_p256, p256_spki.as_slice());
        let spki_hash_1 = x509_spki_sha256(&p256_cert_1).unwrap();
        let spki_hash_renewed = x509_spki_sha256(&p256_cert_renewed).unwrap();
        assert_eq!(spki_hash_1, spki_hash_renewed, "cert renewal around same key must preserve SPKI ID");
        assert_eq!(spki_hash_1, <[u8; 32]>::from(Sha256::digest(&p256_spki)));

        // 2. Synthetic NIST FIPS 204 ML-DSA-65 cert: OID 2.16.840.1.101.3.4.3.18 + 1952-byte public key.
        let mldsa65_oid = [0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12];
        let mldsa65_alg = der_encode_tlv(0x30, &mldsa65_oid);
        let mut mldsa65_key_bits = vec![0x00]; // unused-bits=0
        mldsa65_key_bits.extend(std::iter::repeat_n(0xA7u8, 1952));
        let mut mldsa65_spki_body = mldsa65_alg.clone();
        mldsa65_spki_body.extend_from_slice(&der_encode_tlv(0x03, &mldsa65_key_bits));
        let mldsa65_spki = der_encode_tlv(0x30, &mldsa65_spki_body);

        let mldsa65_cert = build_synthetic_x509_v3(0x07, &mldsa65_oid, &mldsa65_spki);
        let extracted_mldsa = x509_spki_der(&mldsa65_cert).unwrap();
        assert_eq!(extracted_mldsa, mldsa65_spki.as_slice());
        let spki_hash_mldsa = x509_spki_sha256(&mldsa65_cert).unwrap();
        assert_eq!(spki_hash_mldsa, <[u8; 32]>::from(Sha256::digest(&mldsa65_spki)));
        assert_ne!(spki_hash_p256_vs_mldsa(spki_hash_1, spki_hash_mldsa), true);

        // 3. Reject malformed / truncated / trailing-garbage DER.
        assert!(x509_spki_sha256(&[]).is_err());
        assert!(x509_spki_sha256(&p256_cert_1[..p256_cert_1.len() - 1]).is_err());
        let mut with_trailing = p256_cert_1.clone();
        with_trailing.push(0x00);
        assert!(x509_spki_sha256(&with_trailing).is_err());
    }

    fn spki_hash_p256_vs_mldsa(a: [u8; 32], b: [u8; 32]) -> bool {
        a == b
    }

    #[test]
    fn worker_keybag_v2_stores_zero_keys_and_verifies_mac_only() {
        let key = [0x5Au8; 32];
        let wrong_key = [0xA5u8; 32];

        let bag = WorkerKeybag::new("project:deadbeef0123456789abcdef01234567", &key);
        assert_eq!(bag.version, WORKER_KEYBAG_VERSION);
        assert_eq!(bag.version, 2);
        assert!(bag.verify_key(&key));
        assert!(!bag.verify_key(&wrong_key));

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keybag.json");
        bag.save(&path).unwrap();

        let raw_json = fs::read_to_string(&path).unwrap();
        assert!(!raw_json.contains("slots"));
        assert!(!raw_json.contains("client_key_only"));
        assert!(!raw_json.contains(&hex::encode(key)));

        let loaded = WorkerKeybag::load(&path).unwrap();
        assert_eq!(loaded, bag);

        // Legacy v1 keybag with wrapped slots is strictly rejected.
        let v1_json = serde_json::json!({
            "version": 1,
            "scope_id": "__rental__",
            "client_key_only": false,
            "key_check_mac": bag.key_check_mac,
            "slots": {}
        });
        let v1_path = dir.path().join("v1.json");
        fs::write(&v1_path, serde_json::to_vec(&v1_json).unwrap()).unwrap();
        assert!(WorkerKeybag::load(&v1_path).is_err());
    }

    #[test]
    fn scratch_secret_load_or_create_and_spki_separation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("scratch-vault.key");
        let first = ScratchVaultSecret::load_or_create(&path).unwrap();
        let second = ScratchVaultSecret::load_or_create(&path).unwrap();

        let spki_w1 = [0x11u8; 32];
        let spki_w2 = [0x22u8; 32];

        let (scope_1a, key_1a) = first.derive_scope(&spki_w1).unwrap();
        let (scope_1b, key_1b) = second.derive_scope(&spki_w1).unwrap();
        let (scope_2, key_2) = first.derive_scope(&spki_w2).unwrap();

        assert!(scope_1a.starts_with("scratch:"));
        assert_eq!(scope_1a, scope_1b);
        assert_eq!(key_1a.as_bytes(), key_1b.as_bytes());
        assert_ne!(scope_1a, scope_2, "different workers must get different scratch scope_ids");
        assert_ne!(key_1a.as_bytes(), key_2.as_bytes(), "different workers must get different scratch keys");
        assert!(format!("{first:?}").contains("[REDACTED]"));
    }

    #[test]
    fn hmac_blob_name_is_deterministic_and_key_separated() {
        let k1 = [0x11u8; 32];
        let k2 = [0x22u8; 32];
        let digest = "a".repeat(64);
        let n1 = hmac_blob_name(&k1, &digest);
        let n1_again = hmac_blob_name(&k1, &digest);
        let n2 = hmac_blob_name(&k2, &digest);
        assert_eq!(n1, n1_again);
        assert_ne!(n1, n2);
        assert_ne!(n1, digest);
        assert_eq!(n1.len(), 64);
    }

    #[cfg(feature = "keybag")]
    #[test]
    fn project_secret_derives_spki_bound_deterministic_worker_scope_and_key() {
        let created_a = crate::Keybag::create(
            "proj-alpha",
            crate::SecretString::from("pass-alpha".to_owned()),
        )
        .unwrap();
        let created_b = crate::Keybag::create(
            "proj-beta",
            crate::SecretString::from("pass-beta".to_owned()),
        )
        .unwrap();

        let spki_w1 = [0xA1u8; 32];
        let spki_w2 = [0xB2u8; 32];

        let scope_a_w1 = worker_scope_id(&created_a.secret, "proj-alpha", &spki_w1).unwrap();
        let scope_a_w1_again = worker_scope_id(&created_a.secret, "proj-alpha", &spki_w1).unwrap();
        let scope_a_w2 = worker_scope_id(&created_a.secret, "proj-alpha", &spki_w2).unwrap();
        let scope_b_w1 = worker_scope_id(&created_b.secret, "proj-beta", &spki_w1).unwrap();

        assert!(scope_a_w1.starts_with("project:"));
        assert!(!scope_a_w1.contains("proj-alpha"));
        assert_eq!(scope_a_w1, scope_a_w1_again);
        assert_ne!(scope_a_w1, scope_a_w2, "same project on different workers must get different scope_id");
        assert_ne!(scope_a_w1, scope_b_w1, "different projects on same worker must get different scope_id");

        let key_a_w1 = worker_vault_key(&created_a.secret, &scope_a_w1, &spki_w1).unwrap();
        let key_a_w1_again = worker_vault_key(&created_a.secret, &scope_a_w1, &spki_w1).unwrap();
        let key_a_w2 = worker_vault_key(&created_a.secret, &scope_a_w2, &spki_w2).unwrap();
        let key_b_w1 = worker_vault_key(&created_b.secret, &scope_b_w1, &spki_w1).unwrap();

        assert_eq!(key_a_w1.as_bytes(), key_a_w1_again.as_bytes());
        assert_ne!(key_a_w1.as_bytes(), key_a_w2.as_bytes(), "same project on different workers must get different K_proj_worker");
        assert_ne!(key_a_w1.as_bytes(), key_b_w1.as_bytes());

        // WorkerProjectRoot produces identical values and redacts Debug.
        let root = worker_project_root(&created_a.secret).unwrap();
        assert!(format!("{root:?}").contains("[REDACTED]"));
        let (root_scope, root_key) = root.derive_scope(&spki_w1).unwrap();
        assert_eq!(root_scope, scope_a_w1);
        assert_eq!(root_key.as_bytes(), key_a_w1.as_bytes());

        // Wrong project_id rejected.
        assert!(worker_scope_id(&created_a.secret, "proj-beta", &spki_w1).is_err());
    }
}
