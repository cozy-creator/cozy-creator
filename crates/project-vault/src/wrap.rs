//! Post-quantum FIPS 203 ML-KEM-1024 key wrapping, worker vault keybags, HMAC blob naming,
//! and deterministic `ProjectSecret` -> remote project scope key derivation.
//!
//! All cryptographic primitives come directly from `aws-lc-rs`:
//! - `aws_lc_rs::kem::ML_KEM_1024` (NIST FIPS 203 post-quantum KEM — zero ECC)
//! - `aws_lc_rs::hkdf::HKDF_SHA256`
//! - `aws_lc_rs::aead::AES_256_GCM`
//! - `aws_lc_rs::hmac::HMAC_SHA256`
//! - `aws_lc_rs::constant_time::verify_slices_are_equal`
//! - `aws_lc_rs::rand::SystemRandom`
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::Path,
};

use aws_lc_rs::{
    aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey},
    constant_time::verify_slices_are_equal,
    hkdf, hmac,
    kem::{Ciphertext, DecapsulationKey, EncapsulationKey, ML_KEM_1024},
    rand::{SecureRandom, SystemRandom},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use crate::{Error, Result, blob::BlobKey};

/// Canonical algorithm identifier for ML-KEM-1024 wrapped key slots.
pub const ML_KEM_1024_ALG: &str = "ml-kem-1024";
/// FIPS 203 ML-KEM-1024 encapsulation (public) key length in bytes.
pub const ML_KEM_1024_PK_BYTES: usize = 1568;
/// FIPS 203 ML-KEM-1024 decapsulation (secret) key length in bytes.
pub const ML_KEM_1024_SK_BYTES: usize = 3168;
/// FIPS 203 ML-KEM-1024 ciphertext length in bytes.
pub const ML_KEM_1024_CT_BYTES: usize = 1568;
/// Current `WorkerKeybag` format version.
pub const WORKER_KEYBAG_VERSION: u32 = 1;
/// Maximum accepted on-disk `WorkerKeybag` size (256 KiB).
pub const MAX_WORKER_KEYBAG_BYTES: u64 = 256 * 1024;

const WRAP_HKDF_INFO: &[u8] = b"cozy-worker-mlkem1024-wrap/1";
const KEYCHECK_DOMAIN: &[u8] = b"cozy-worker-keycheck/1\0";
const SCOPE_WRAP_AAD_DOMAIN: &[u8] = b"cozy-worker-scope/1\0";
const BLOB_NAME_DOMAIN: &[u8] = b"cozy-blob-name/1\0";
const WORKER_SCOPE_ID_INFO: &[u8] = b"cozy-worker-project-scope-id/1";
const WORKER_VAULT_KEY_INFO: &[u8] = b"cozy-worker-project-vault-key/1";
const DEVICE_KEM_FILE_VERSION: u32 = 1;

/// Computes the deterministic 16-hex-char identifier of an ML-KEM-1024 encapsulation public key:
/// `hex(sha256(recipient_pk))[..16]`.
pub fn mlkem1024_key_id(recipient_pk: &[u8]) -> String {
    let digest = Sha256::digest(recipient_pk);
    hex::encode(&digest[..8])
}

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

/// Persistent device ML-KEM-1024 keypair (`public_key` + redacted/zeroizing `secret_key`).
///
/// `aws_lc_rs::kem::DecapsulationKey::new` from raw secret bytes does not reconstruct the public
/// encapsulation key, so both components are stored together.
#[derive(Clone)]
pub struct MlKem1024Keypair {
    public_key: Vec<u8>,
    secret_key: Zeroizing<Vec<u8>>,
}

impl fmt::Debug for MlKem1024Keypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlKem1024Keypair")
            .field("algorithm", &ML_KEM_1024_ALG)
            .field("key_id", &self.key_id())
            .field("secret_key", &"[REDACTED]")
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredDeviceKem {
    version: u32,
    algorithm: String,
    public_key_b64: String,
    secret_key_b64: String,
}

impl MlKem1024Keypair {
    /// Generates a fresh FIPS 203 ML-KEM-1024 keypair using `aws-lc-rs`.
    pub fn generate() -> Result<Self> {
        let dk = DecapsulationKey::generate(&ML_KEM_1024).map_err(|_| Error::Random)?;
        let sk = dk.key_bytes().map_err(|_| Error::Encrypt)?;
        let ek = dk.encapsulation_key().map_err(|_| Error::Encrypt)?;
        let pk = ek.key_bytes().map_err(|_| Error::Encrypt)?;
        Self::from_parts(pk.as_ref().to_vec(), sk.as_ref().to_vec())
    }

    /// Constructs a validated ML-KEM-1024 keypair from raw public and secret key bytes.
    pub fn from_parts(public_key: Vec<u8>, secret_key: Vec<u8>) -> Result<Self> {
        if public_key.len() != ML_KEM_1024_PK_BYTES || secret_key.len() != ML_KEM_1024_SK_BYTES {
            return Err(Error::Format("invalid ML-KEM-1024 key length"));
        }
        // Validate both halves with aws-lc-rs up front.
        EncapsulationKey::new(&ML_KEM_1024, &public_key)
            .map_err(|_| Error::Format("invalid ML-KEM-1024 public key"))?;
        DecapsulationKey::new(&ML_KEM_1024, &secret_key)
            .map_err(|_| Error::Format("invalid ML-KEM-1024 secret key"))?;
        Ok(Self {
            public_key,
            secret_key: Zeroizing::new(secret_key),
        })
    }

    /// Loads an existing ML-KEM-1024 keypair from `path`, or generates and atomically saves one
    /// with mode `0o600` if `path` does not exist.
    pub fn load_or_create(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(bytes) => {
                let mut stored: StoredDeviceKem = serde_json::from_slice(&bytes)
                    .map_err(|_| Error::Format("invalid device KEM keypair JSON"))?;
                if stored.version != DEVICE_KEM_FILE_VERSION || stored.algorithm != ML_KEM_1024_ALG {
                    return Err(Error::Unsupported);
                }
                let pk = STANDARD
                    .decode(&stored.public_key_b64)
                    .map_err(|_| Error::Format("invalid device KEM public key base64"))?;
                let sk = STANDARD
                    .decode(&stored.secret_key_b64)
                    .map_err(|_| Error::Format("invalid device KEM secret key base64"))?;
                zeroize::Zeroize::zeroize(&mut stored.secret_key_b64);
                Self::from_parts(pk, sk)
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let pair = Self::generate()?;
                pair.save(path)?;
                Ok(pair)
            }
            Err(err) => Err(Error::Io(err)),
        }
    }

    /// Atomically persists the keypair with mode `0o600`.
    pub fn save(&self, path: &Path) -> Result<()> {
        let stored = StoredDeviceKem {
            version: DEVICE_KEM_FILE_VERSION,
            algorithm: ML_KEM_1024_ALG.to_owned(),
            public_key_b64: STANDARD.encode(&self.public_key),
            secret_key_b64: STANDARD.encode(self.secret_key.as_slice()),
        };
        let bytes = Zeroizing::new(
            serde_json::to_vec_pretty(&stored)
                .map_err(|_| Error::Format("cannot serialize device KEM keypair"))?,
        );
        atomic_write_private(path, &bytes)
    }

    pub fn public_key(&self) -> &[u8] {
        &self.public_key
    }

    pub fn secret_key(&self) -> &[u8] {
        self.secret_key.as_slice()
    }

    pub fn public_key_b64(&self) -> String {
        STANDARD.encode(&self.public_key)
    }

    pub fn key_id(&self) -> String {
        mlkem1024_key_id(&self.public_key)
    }
}

/// One ML-KEM-1024 + HKDF-SHA256 + AES-256-GCM wrapped 32-byte key slot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WrappedSlot {
    pub algorithm: String,
    pub key_id: String,
    pub kem_ct_b64: String,
    pub nonce_b64: String,
    pub wrapped_b64: String,
}

fn derive_kek(kem_ct: &[u8], recipient_pk: &[u8], shared_secret: &[u8]) -> Result<Zeroizing<[u8; 32]>> {
    let mut salt_hash = Sha256::new();
    salt_hash.update(kem_ct);
    salt_hash.update(recipient_pk);
    let salt = salt_hash.finalize();

    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &salt).extract(shared_secret);
    let okm = prk
        .expand(&[WRAP_HKDF_INFO], hkdf::HKDF_SHA256)
        .map_err(|_| Error::Encrypt)?;
    let mut kek = Zeroizing::new([0u8; 32]);
    okm.fill(&mut *kek).map_err(|_| Error::Encrypt)?;
    Ok(kek)
}

/// Wraps a 32-byte symmetric key `key` for an ML-KEM-1024 encapsulation public key `recipient_pk`
/// bound to `aad`.
pub fn wrap_key_mlkem1024(key: &[u8; 32], recipient_pk: &[u8], aad: &[u8]) -> Result<WrappedSlot> {
    if recipient_pk.len() != ML_KEM_1024_PK_BYTES {
        return Err(Error::Format("invalid ML-KEM-1024 public key length"));
    }
    let ek = EncapsulationKey::new(&ML_KEM_1024, recipient_pk).map_err(|_| Error::Encrypt)?;
    let (ct, ss) = ek.encapsulate().map_err(|_| Error::Encrypt)?;
    let kek = derive_kek(ct.as_ref(), recipient_pk, ss.as_ref())?;

    let mut nonce = [0u8; 12];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|_| Error::Random)?;

    let cipher = LessSafeKey::new(UnboundKey::new(&AES_256_GCM, &*kek).map_err(|_| Error::Encrypt)?);
    let mut buf = Zeroizing::new(Vec::with_capacity(32 + 16));
    buf.extend_from_slice(key);
    cipher
        .seal_in_place_append_tag(Nonce::assume_unique_for_key(nonce), Aad::from(aad), &mut *buf)
        .map_err(|_| Error::Encrypt)?;

    Ok(WrappedSlot {
        algorithm: ML_KEM_1024_ALG.to_owned(),
        key_id: mlkem1024_key_id(recipient_pk),
        kem_ct_b64: STANDARD.encode(ct.as_ref()),
        nonce_b64: STANDARD.encode(nonce),
        wrapped_b64: STANDARD.encode(buf.as_slice()),
    })
}

/// Unwraps a 32-byte symmetric key from `slot` using an ML-KEM-1024 decapsulation secret key,
/// its matching public key, and the expected `aad`.
pub fn unwrap_key_mlkem1024(
    slot: &WrappedSlot,
    secret_key: &[u8],
    recipient_pk: &[u8],
    aad: &[u8],
) -> Result<Zeroizing<[u8; 32]>> {
    if slot.algorithm != ML_KEM_1024_ALG {
        return Err(Error::Unsupported);
    }
    if secret_key.len() != ML_KEM_1024_SK_BYTES || recipient_pk.len() != ML_KEM_1024_PK_BYTES {
        return Err(Error::Unlock);
    }
    if slot.key_id != mlkem1024_key_id(recipient_pk) {
        return Err(Error::Unlock);
    }
    let ct_bytes = STANDARD.decode(&slot.kem_ct_b64).map_err(|_| Error::Unlock)?;
    if ct_bytes.len() != ML_KEM_1024_CT_BYTES {
        return Err(Error::Unlock);
    }
    let nonce_vec = STANDARD.decode(&slot.nonce_b64).map_err(|_| Error::Unlock)?;
    let nonce: [u8; 12] = nonce_vec.try_into().map_err(|_| Error::Unlock)?;
    let mut wrapped = Zeroizing::new(STANDARD.decode(&slot.wrapped_b64).map_err(|_| Error::Unlock)?);
    if wrapped.len() != 32 + 16 {
        return Err(Error::Unlock);
    }

    let dk = DecapsulationKey::new(&ML_KEM_1024, secret_key).map_err(|_| Error::Unlock)?;
    let ss = dk
        .decapsulate(Ciphertext::from(ct_bytes.as_slice()))
        .map_err(|_| Error::Unlock)?;
    let kek = derive_kek(&ct_bytes, recipient_pk, ss.as_ref())?;

    let cipher = LessSafeKey::new(UnboundKey::new(&AES_256_GCM, &*kek).map_err(|_| Error::Unlock)?);
    let opened = cipher
        .open_in_place(Nonce::assume_unique_for_key(nonce), Aad::from(aad), &mut *wrapped)
        .map_err(|_| Error::Unlock)?;
    let raw: [u8; 32] = opened.try_into().map_err(|_| Error::Unlock)?;
    Ok(Zeroizing::new(raw))
}

/// On-disk ciphertext-only keybag for one encrypted worker vault scope (`__rental__` or
/// `project:<opaque_id>`).
///
/// - For device-key-wrapped scopes (`client_key_only: false`, e.g. `__rental__`), `slots` holds
///   ML-KEM-1024 wrapped copies of `K_scope` keyed by recipient `key_id` so authorized account
///   devices can auto-unlock after engine restart.
/// - For encrypted project-secret-bound scopes (`client_key_only: true`), `slots` is ALWAYS empty:
///   no device key on the worker can ever unwrap `K_scope`; only a client holding the project's
///   `ProjectSecret` can derive and supply `K_scope`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerKeybag {
    pub version: u32,
    pub scope_id: String,
    #[serde(default)]
    pub client_key_only: bool,
    /// Hex-encoded `HMAC-SHA256(K_scope, "cozy-worker-keycheck/1\0" || scope_id)`.
    pub key_check_mac: String,
    /// ML-KEM-1024 `key_id` -> wrapped slot (ALWAYS empty when `client_key_only == true`).
    #[serde(default)]
    pub slots: BTreeMap<String, WrappedSlot>,
}

impl WorkerKeybag {
    /// Creates a new `WorkerKeybag` for `scope_id` authenticated by `key`.
    pub fn new(scope_id: &str, key: &[u8; 32], client_key_only: bool) -> Self {
        Self {
            version: WORKER_KEYBAG_VERSION,
            scope_id: scope_id.to_owned(),
            client_key_only,
            key_check_mac: Self::compute_key_check_mac(scope_id, key),
            slots: BTreeMap::new(),
        }
    }

    /// Canonical AAD bound into every ML-KEM-1024 wrapped slot for `scope_id`.
    pub fn wrap_aad(scope_id: &str) -> Vec<u8> {
        let mut aad = Vec::with_capacity(SCOPE_WRAP_AAD_DOMAIN.len() + scope_id.len());
        aad.extend_from_slice(SCOPE_WRAP_AAD_DOMAIN);
        aad.extend_from_slice(scope_id.as_bytes());
        aad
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

    /// Adds or updates a single ML-KEM-1024 recipient slot.
    ///
    /// Strictly refuses (returns `Ok(false)` and leaves `slots` empty) when `self.client_key_only`
    /// is `true`.
    pub fn add_recipient(&mut self, key: &[u8; 32], recipient_pk: &[u8]) -> Result<bool> {
        if self.client_key_only {
            self.slots.clear();
            return Ok(false);
        }
        if !self.verify_key(key) {
            return Err(Error::Unlock);
        }
        let key_id = mlkem1024_key_id(recipient_pk);
        if self.slots.contains_key(&key_id) {
            return Ok(false);
        }
        let aad = Self::wrap_aad(&self.scope_id);
        let slot = wrap_key_mlkem1024(key, recipient_pk, &aad)?;
        self.slots.insert(key_id, slot);
        Ok(true)
    }

    /// Synchronizes `self.slots` to match the exact set of authorized ML-KEM-1024 public keys:
    /// prunes revoked recipients and wraps `key` for newly added recipients.
    ///
    /// Always keeps `slots` empty when `self.client_key_only` is `true`.
    pub fn sync_recipients(&mut self, key: &[u8; 32], recipients: &[Vec<u8>]) -> Result<bool> {
        if self.client_key_only {
            let had = !self.slots.is_empty();
            self.slots.clear();
            return Ok(had);
        }
        if !self.verify_key(key) {
            return Err(Error::Unlock);
        }
        let mut desired: BTreeMap<String, &[u8]> = BTreeMap::new();
        for pk in recipients {
            if pk.len() != ML_KEM_1024_PK_BYTES {
                return Err(Error::Format("invalid ML-KEM-1024 recipient public key length"));
            }
            desired.insert(mlkem1024_key_id(pk), pk.as_slice());
        }
        let desired_ids: BTreeSet<String> = desired.keys().cloned().collect();
        let before_len = self.slots.len();
        self.slots.retain(|id, _| desired_ids.contains(id));
        let mut changed = self.slots.len() != before_len;

        let aad = Self::wrap_aad(&self.scope_id);
        for (key_id, pk) in desired {
            if !self.slots.contains_key(&key_id) {
                let slot = wrap_key_mlkem1024(key, pk, &aad)?;
                self.slots.insert(key_id, slot);
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Removes a specific recipient `key_id` from `slots`.
    pub fn remove_recipient(&mut self, key_id: &str) -> bool {
        self.slots.remove(key_id).is_some()
    }

    /// Returns the wrapped slot for `key_id`, if present (always `None` for `client_key_only`).
    pub fn slot_for_key_id(&self, key_id: &str) -> Option<&WrappedSlot> {
        if self.client_key_only {
            return None;
        }
        self.slots.get(key_id)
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
        if self.client_key_only && !self.slots.is_empty() {
            return Err(Error::Format(
                "client_key_only worker keybag must not contain wrapped slots",
            ));
        }
        for (id, slot) in &self.slots {
            if slot.algorithm != ML_KEM_1024_ALG || &slot.key_id != id {
                return Err(Error::Format("invalid worker keybag slot entry"));
            }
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

/// Deterministic opaque remote worker scope ID derived from raw project secret bytes:
/// `project:<32 lowercase hex chars>`.
///
/// The worker never learns plaintext project IDs or names.
pub fn worker_scope_id_from_raw(
    secret_bytes: &[u8],
    project_id: &str,
    generation: u64,
) -> Result<String> {
    if secret_bytes.is_empty() || project_id.is_empty() || generation == 0 {
        return Err(Error::Format("invalid worker project scope parameters"));
    }
    let mut salt = Vec::with_capacity(project_id.len() + 8);
    salt.extend_from_slice(project_id.as_bytes());
    salt.extend_from_slice(&generation.to_be_bytes());
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &salt).extract(secret_bytes);
    let okm = prk
        .expand(&[WORKER_SCOPE_ID_INFO], hkdf::HKDF_SHA256)
        .map_err(|_| Error::Encrypt)?;
    let mut raw = [0u8; 32];
    okm.fill(&mut raw).map_err(|_| Error::Encrypt)?;
    Ok(format!("project:{}", hex::encode(&raw[..16])))
}

/// Deterministic 32-byte remote worker vault key (`K_proj_remote`) derived via HKDF-SHA256 from
/// raw project secret bytes and `scope_id`. Never stored on disk on either client or worker.
pub fn worker_vault_key_from_raw(secret_bytes: &[u8], scope_id: &str) -> Result<BlobKey> {
    if secret_bytes.is_empty() || scope_id.is_empty() {
        return Err(Error::Format("invalid worker vault key parameters"));
    }
    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, scope_id.as_bytes()).extract(secret_bytes);
    let okm = prk
        .expand(&[WORKER_VAULT_KEY_INFO], hkdf::HKDF_SHA256)
        .map_err(|_| Error::Encrypt)?;
    let mut raw = Zeroizing::new([0u8; 32]);
    okm.fill(&mut *raw).map_err(|_| Error::Encrypt)?;
    Ok(BlobKey::from_bytes(*raw))
}

/// Deterministic opaque remote worker scope ID derived from an unlocked [`crate::ProjectSecret`].
#[cfg(feature = "keybag")]
pub fn worker_scope_id(secret: &crate::ProjectSecret, project_id: &str) -> Result<String> {
    if secret.project_id() != project_id {
        return Err(Error::WrongProject);
    }
    secret.with_bytes(|ikm| worker_scope_id_from_raw(ikm, project_id, secret.generation()))
}

/// Deterministic 32-byte remote worker vault key (`K_proj_remote`) derived from an unlocked
/// [`crate::ProjectSecret`] and `scope_id`.
#[cfg(feature = "keybag")]
pub fn worker_vault_key(secret: &crate::ProjectSecret, scope_id: &str) -> Result<BlobKey> {
    secret.with_bytes(|ikm| worker_vault_key_from_raw(ikm, scope_id))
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

    #[test]
    fn mlkem1024_wrap_unwrap_roundtrip_and_rejections() {
        let alice = MlKem1024Keypair::generate().unwrap();
        let bob = MlKem1024Keypair::generate().unwrap();

        let mut key = [0u8; 32];
        SystemRandom::new().fill(&mut key).unwrap();
        let aad = WorkerKeybag::wrap_aad("__rental__");

        let slot = wrap_key_mlkem1024(&key, alice.public_key(), &aad).unwrap();
        assert_eq!(slot.algorithm, ML_KEM_1024_ALG);
        assert_eq!(slot.key_id, alice.key_id());

        // Right key unwraps exact bytes.
        let unwrapped = unwrap_key_mlkem1024(&slot, alice.secret_key(), alice.public_key(), &aad).unwrap();
        assert_eq!(*unwrapped, key);

        // Wrong key pair fails.
        assert!(unwrap_key_mlkem1024(&slot, bob.secret_key(), bob.public_key(), &aad).is_err());
        // Mismatched secret key with Alice's public key fails (implicit rejection -> wrong KEK -> GCM tag mismatch).
        assert!(unwrap_key_mlkem1024(&slot, bob.secret_key(), alice.public_key(), &aad).is_err());
        // Tampered AAD fails.
        assert!(
            unwrap_key_mlkem1024(
                &slot,
                alice.secret_key(),
                alice.public_key(),
                &WorkerKeybag::wrap_aad("project:other"),
            )
            .is_err()
        );
        // Tampered ciphertext fails.
        let mut tampered = slot.clone();
        let mut ct = STANDARD.decode(&tampered.kem_ct_b64).unwrap();
        ct[0] ^= 0xFF;
        tampered.kem_ct_b64 = STANDARD.encode(ct);
        assert!(unwrap_key_mlkem1024(&tampered, alice.secret_key(), alice.public_key(), &aad).is_err());
    }

    #[test]
    fn worker_keybag_sync_recipients_and_client_key_only_invariant() {
        let dev_a = MlKem1024Keypair::generate().unwrap();
        let dev_b = MlKem1024Keypair::generate().unwrap();
        let dev_c = MlKem1024Keypair::generate().unwrap();

        let key = [0x5Au8; 32];
        let wrong_key = [0xA5u8; 32];

        // 1. Device-key-wrapped scope (__rental__)
        let mut rental_bag = WorkerKeybag::new("__rental__", &key, false);
        assert!(rental_bag.verify_key(&key));
        assert!(!rental_bag.verify_key(&wrong_key));

        assert!(
            rental_bag
                .sync_recipients(&key, &[dev_a.public_key().to_vec(), dev_b.public_key().to_vec()])
                .unwrap()
        );
        assert_eq!(rental_bag.slots.len(), 2);
        let aad = WorkerKeybag::wrap_aad("__rental__");
        for dev in [&dev_a, &dev_b] {
            let slot = rental_bag.slot_for_key_id(&dev.key_id()).unwrap();
            let k = unwrap_key_mlkem1024(slot, dev.secret_key(), dev.public_key(), &aad).unwrap();
            assert_eq!(*k, key);
        }

        // Sync again with dev_a removed and dev_c added -> dev_a pruned, dev_b kept, dev_c added.
        assert!(
            rental_bag
                .sync_recipients(&key, &[dev_b.public_key().to_vec(), dev_c.public_key().to_vec()])
                .unwrap()
        );
        assert!(rental_bag.slot_for_key_id(&dev_a.key_id()).is_none());
        assert!(rental_bag.slot_for_key_id(&dev_b.key_id()).is_some());
        let slot_c = rental_bag.slot_for_key_id(&dev_c.key_id()).unwrap();
        assert_eq!(
            *unwrap_key_mlkem1024(slot_c, dev_c.secret_key(), dev_c.public_key(), &aad).unwrap(),
            key
        );

        // Save + load round-trip.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keybag.json");
        rental_bag.save(&path).unwrap();
        let loaded = WorkerKeybag::load(&path).unwrap();
        assert_eq!(loaded, rental_bag);

        // 2. Project-secret-bound scope (client_key_only = true) MUST NEVER wrap to device keys.
        let mut proj_bag = WorkerKeybag::new("project:deadbeef", &key, true);
        assert!(proj_bag.verify_key(&key));
        assert!(!proj_bag.add_recipient(&key, dev_a.public_key()).unwrap());
        assert!(!proj_bag.sync_recipients(&key, &[dev_a.public_key().to_vec()]).unwrap());
        assert!(proj_bag.slots.is_empty());
        assert!(proj_bag.slot_for_key_id(&dev_a.key_id()).is_none());
    }

    #[test]
    fn device_kem_load_or_create_persists_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("device_kem.json");
        let first = MlKem1024Keypair::load_or_create(&path).unwrap();
        let second = MlKem1024Keypair::load_or_create(&path).unwrap();
        assert_eq!(first.public_key(), second.public_key());
        assert_eq!(first.secret_key(), second.secret_key());
        assert_eq!(first.key_id(), second.key_id());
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
    fn project_secret_derives_deterministic_opaque_worker_scope_and_key() {
        let created_a = crate::Keybag::create("proj-alpha", crate::SecretString::from("pass-alpha".to_owned())).unwrap();
        let created_b = crate::Keybag::create("proj-beta", crate::SecretString::from("pass-beta".to_owned())).unwrap();

        let scope_a = worker_scope_id(&created_a.secret, "proj-alpha").unwrap();
        let scope_a2 = worker_scope_id(&created_a.secret, "proj-alpha").unwrap();
        let scope_b = worker_scope_id(&created_b.secret, "proj-beta").unwrap();
        assert!(scope_a.starts_with("project:"));
        assert!(!scope_a.contains("proj-alpha"));
        assert_eq!(scope_a, scope_a2);
        assert_ne!(scope_a, scope_b);

        let key_a = worker_vault_key(&created_a.secret, &scope_a).unwrap();
        let key_a2 = worker_vault_key(&created_a.secret, &scope_a).unwrap();
        let key_b = worker_vault_key(&created_b.secret, &scope_b).unwrap();
        assert_eq!(key_a.as_bytes(), key_a2.as_bytes());
        assert_ne!(key_a.as_bytes(), key_b.as_bytes());

        // Wrong project_id rejected.
        assert!(worker_scope_id(&created_a.secret, "proj-beta").is_err());
    }
}
