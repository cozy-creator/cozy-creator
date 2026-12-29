//! Client-held portable volume encryption keys, post-quantum host key-proof verification,
//! local host identity pinning, and zero-knowledge volume key sealing.
//!
//! Strictly NIST post-quantum + symmetric AEAD via `aws-lc-rs` (zero ECC):
//! - Volume key: 512-bit (`64`-byte) OS CSPRNG secret stored strictly on the user's computer
//!   per `(hub_origin, account_id, region)` at
//!   `~/.cozy/keys/volumes/account-<sha256(hub_origin || "\0" || account_id || "\0" || region)>.json`
//!   (mode `0o600`, atomic create-new + `hard_link`).
//! - First-use loss disclosure: before creating a user's persistent encrypted volume key for the
//!   first time, callers must obtain explicit user acknowledgement of [`VOLUME_KEY_LOSS_DISCLOSURE`].
//! - Host identity & key-proof verification: before sealing any volume key to a host, the client
//!   connects directly to the host over pure PQ-TLS (`MLKEM1024` + `ML_DSA_65`), extracts the TLS
//!   leaf's raw `ML-DSA-65` SPKI, verifies the host's `ML-DSA-65` signature over a fresh 32-byte
//!   client challenge and `(host_id, kem_key_id, kem_public_key)`, and checks/pins the host's
//!   identity fingerprint locally (TOFU + optional allowlist anchor).
//! - Sealed volume key envelope (`v1`, fixed `1684` raw bytes -> `2248` standard Base64 chars):
//!   `magic ("CZVSEAL1", 8B) || kem_key_id_hash (16B) || kem_ciphertext (1568B) || nonce (12B) || aes256gcm_ct_and_tag (80B)`
//!   using `ML-KEM-1024` + `HKDF-SHA256` + `AES-256-GCM` with AAD binding
//!   `(scoped_volume_id, host_id, kem_key_id)`.
use std::{
    collections::BTreeMap,
    fmt,
    io::Write as _,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use aws_lc_rs::{
    aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey},
    constant_time::verify_slices_are_equal,
    hkdf,
    kem::{Ciphertext, DecapsulationKey, EncapsulationKey, ML_KEM_1024},
    rand::{SecureRandom as _, SystemRandom},
    signature::{ML_DSA_65, UnparsedPublicKey},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use platform::{durable, paths::Home};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::{
    config::{Origin, normalize_volume_region},
    error::{Error, Kind},
};

/// Plain-English disclosure surfaced before creating a user's persistent encrypted volume key for
/// the first time.
pub const VOLUME_KEY_LOSS_DISCLOSURE: &str = "Your encrypted volume key lives only on this computer. If you delete or lose this file, anything left on a parked remote volume becomes permanently unreadable and cannot be recovered by Cozy or TensorHub.";

/// Exact byte length of a client-held 512-bit volume key.
pub const VOLUME_KEY_BYTES: usize = 64;
/// Fixed 8-byte ASCII magic header for v1 ML-KEM-1024 + HKDF-SHA256 + AES-256-GCM sealed envelopes.
pub const SEAL_MAGIC_V1: &[u8; 8] = b"CZVSEAL1";
/// Domain prefix for `kem_key_id` derivation (`"mlkem1024:" + hex(sha256(domain || pk)[..16])`).
pub const KEM_KEY_ID_DOMAIN: &[u8] = b"cozy.volume.kem-key-id/1\0";
/// Key-ID prefix for FIPS 203 `ML-KEM-1024` public keys.
pub const KEM_KEY_ID_PREFIX: &str = "mlkem1024:";
/// Domain prefix for host key-proof `ML-DSA-65` signatures.
pub const KEY_PROOF_DOMAIN: &[u8] = b"cozy.volume.key-proof/1\0";
/// Domain prefix for sealed volume key AAD.
pub const SEAL_AAD_DOMAIN: &[u8] = b"cozy.volume.seal.aad/1\0";
/// Domain prefix for HKDF-SHA256 AES-256-GCM sealing key expansion.
pub const SEAL_HKDF_INFO_DOMAIN: &[u8] = b"cozy.volume.seal.aes256gcm/1\0";
/// Domain prefix for owner-scoped wire volume ID derivation.
pub const SCOPED_VOLUME_ID_DOMAIN: &[u8] = b"cozy.volume/1\0";

/// Exact byte lengths for NIST FIPS 203 `ML-KEM-1024` and FIPS 204 `ML-DSA-65`.
pub const ML_KEM_1024_PUBLIC_KEY_BYTES: usize = 1568;
pub const ML_KEM_1024_CIPHERTEXT_BYTES: usize = 1568;
pub const ML_DSA_65_PUBLIC_KEY_BYTES: usize = 1952;
pub const ML_DSA_65_SIGNATURE_BYTES: usize = 3309;
pub const KEY_PROOF_CHALLENGE_BYTES: usize = 32;
pub const KEM_KEY_ID_HASH_BYTES: usize = 16;
pub const AES_GCM_NONCE_BYTES: usize = 12;
pub const AES_GCM_TAG_BYTES: usize = 16;

/// Exact decoded byte length of a `v1` sealed 512-bit volume key envelope (`1684` bytes).
pub const SEALED_ENVELOPE_BYTES: usize = SEAL_MAGIC_V1.len()
    + KEM_KEY_ID_HASH_BYTES
    + ML_KEM_1024_CIPHERTEXT_BYTES
    + AES_GCM_NONCE_BYTES
    + VOLUME_KEY_BYTES
    + AES_GCM_TAG_BYTES;

const VOLUME_KEY_FILE_VERSION: u32 = 1;
const LOSS_ACK_FILE_VERSION: u32 = 1;
const HOST_PINS_FILE_VERSION: u32 = 1;
const HOST_PINS_FILENAME: &str = "host-pins.json";
const HOST_ALLOWLIST_FILENAME: &str = "host-allowlist.json";

/// Non-secret post-quantum host attestation metadata advertised by the Hub so clients can connect
/// directly to the target host over PQ-TLS to prove its `ML-DSA-65` identity and `ML-KEM-1024`
/// public key before sealing any volume key.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HostKeyProof {
    pub host_id: String,
    pub key_proof_endpoint: String,
    pub kem_key_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity_fingerprint_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scoped_volume_id: Option<String>,
}

/// Request payload sent directly to a host's PQ-TLS `POST /v1/host/key-proof` endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HostKeyProofRequest {
    pub challenge_b64: String,
}

/// Signed attestation response from a host's PQ-TLS `POST /v1/host/key-proof` endpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostKeyProofResponse {
    pub host_id: String,
    pub kem_key_id: String,
    pub kem_public_key_b64: String,
    pub identity_public_key_b64: String,
    pub challenge_b64: String,
    pub signature_b64: String,
}

/// A user's locally held 512-bit portable volume encryption key for one `(hub, account_id, region)`.
///
/// The raw secret bytes never leave this computer unencrypted and are zeroized on drop.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct VolumeKey {
    #[zeroize(skip)]
    pub hub: String,
    #[zeroize(skip)]
    pub account_id: String,
    #[zeroize(skip)]
    pub region: String,
    #[zeroize(skip)]
    pub volume_id: String,
    key_bytes: [u8; VOLUME_KEY_BYTES],
}

impl fmt::Debug for VolumeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VolumeKey")
            .field("hub", &self.hub)
            .field("account_id", &self.account_id)
            .field("region", &self.region)
            .field("volume_id", &self.volume_id)
            .field("key_bytes", &"[REDACTED]")
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredVolumeKey {
    version: u32,
    hub: String,
    account_id: String,
    region: String,
    volume_id: String,
    key_b64: String,
    created_at_s: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredLossAck {
    version: u32,
    hub: String,
    account_id: String,
    acknowledged_at_s: u64,
    disclosure_sha256: String,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct StoredHostPins {
    version: u32,
    /// `host_id` -> lowercase 64-hex `SHA-256(raw_1952B_mldsa65_identity_pk)`.
    pins: BTreeMap<String, String>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct StoredHostAllowlist {
    /// Optional explicit anchor mapping `host_id` -> allowed lowercase 64-hex `ML-DSA-65`
    /// identity fingerprint(s). When present for a host (or when `require_listed` is true),
    /// any host identity outside this allowlist is rejected loudly.
    hosts: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    require_listed: bool,
}

impl VolumeKey {
    /// Constructs a [`VolumeKey`] in memory from raw components (primarily for tests).
    pub fn from_raw(
        hub: impl Into<String>,
        account_id: impl Into<String>,
        region: impl Into<String>,
        volume_id: impl Into<String>,
        key_bytes: [u8; VOLUME_KEY_BYTES],
    ) -> Result<Self, Error> {
        let volume_id = volume_id.into();
        validate_volume_id(&volume_id)?;
        let account_id = validate_account_id(&account_id.into())?;
        Ok(Self {
            hub: hub.into(),
            account_id,
            region: normalize_volume_region(Some(&region.into())),
            volume_id,
            key_bytes,
        })
    }

    /// Raw 512-bit secret key bytes (for sealing strictly in local RAM).
    pub fn key_bytes(&self) -> &[u8; VOLUME_KEY_BYTES] {
        &self.key_bytes
    }

    /// Computes the owner-scoped wire volume ID (`"vol-" || hex(sha256("cozy.volume/1\0user:" || account_id || "\0" || volume_id)[..16])`)
    /// bound into sealed volume key AAD.
    pub fn scoped_volume_id(&self) -> Result<String, Error> {
        scope_volume_id(&self.account_id, &self.volume_id)
    }

    /// Seals this 512-bit volume key to a directly verified target host's `ML-KEM-1024` public key
    /// using `ML-KEM-1024` + `HKDF-SHA256` + `AES-256-GCM` with AAD binding
    /// `(scoped_volume_id, host_id, kem_key_id)`.
    pub fn seal_for_host(
        &self,
        kem_public_key: &[u8],
        scoped_volume_id: &str,
        host_id: &str,
        kem_key_id: &str,
    ) -> Result<String, Error> {
        seal_volume_key(
            &self.key_bytes,
            kem_public_key,
            scoped_volume_id,
            host_id,
            kem_key_id,
        )
    }

    /// Loads an existing per-account volume key file if present, returning `Ok(None)` when absent.
    pub fn load_for_account(
        hub: &Origin,
        home: &Home,
        account_id: &str,
        region: Option<&str>,
    ) -> Result<Option<Self>, Error> {
        let account_id = validate_account_id(account_id)?;
        let region = normalize_volume_region(region);
        let path = hub.account_volume_key(home, &account_id, &region);
        match std::fs::read(&path) {
            Ok(raw) => Self::parse_stored(&raw, &path, hub.as_str(), &account_id, &region).map(Some),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(Error::new(
                Kind::Internal,
                "volume_key_unreadable",
                format!("cannot read volume key at {}: {e}", path.display()),
            )),
        }
    }

    /// Loads the existing per-account volume key for `(hub, account_id, region)`, or generates and
    /// atomically persists a new 512-bit key (mode `0o600`, create-new + `hard_link`) after
    /// verifying that first-use loss disclosure has been acknowledged for `(hub, account_id)`.
    ///
    /// NEVER overwrites an existing volume key file on disk!
    pub fn load_or_create_for_account(
        hub: &Origin,
        home: &Home,
        account_id: &str,
        region: Option<&str>,
        acknowledge_loss: bool,
    ) -> Result<Self, Error> {
        let account_id = validate_account_id(account_id)?;
        let region = normalize_volume_region(region);
        let path = hub.account_volume_key(home, &account_id, &region);

        if let Some(existing) = Self::load_for_account(hub, home, &account_id, Some(&region))? {
            return Ok(existing);
        }

        ensure_loss_acknowledged(hub, home, &account_id, acknowledge_loss)?;

        let dir = home.volumes_dir();
        durable::private_dir(&dir).map_err(|e| {
            Error::new(
                Kind::Internal,
                "volume_key_write",
                format!("cannot create volume key directory {}: {e}", dir.display()),
            )
        })?;

        let mut key_bytes = Zeroizing::new([0u8; VOLUME_KEY_BYTES]);
        fill_random(key_bytes.as_mut())?;
        let mut id_rand = [0u8; 16];
        fill_random(&mut id_rand)?;
        let volume_id = format!("vol-{}", hex::encode(id_rand));

        let mut stored = StoredVolumeKey {
            version: VOLUME_KEY_FILE_VERSION,
            hub: hub.as_str().to_owned(),
            account_id: account_id.clone(),
            region: region.clone(),
            volume_id: volume_id.clone(),
            key_b64: STANDARD.encode(key_bytes.as_slice()),
            created_at_s: now_unix_s(),
        };
        let encoded = Zeroizing::new(serde_json::to_vec_pretty(&stored).map_err(|e| {
            Error::new(
                Kind::Internal,
                "volume_key_write",
                format!("cannot serialize volume key: {e}"),
            )
        })?);
        stored.key_b64.zeroize();

        let mut tmp_nonce = [0u8; 12];
        fill_random(&mut tmp_nonce)?;
        let tmp_path = dir.join(format!(".volume-key-{}.tmp", hex::encode(tmp_nonce)));
        let write_result = durable::create_private_new(&tmp_path)
            .map_err(|e| format!("{e}"))
            .and_then(|mut file| {
                file.write_all(&encoded).map_err(|e| format!("{e}"))?;
                file.sync_all().map_err(|e| format!("{e}"))
            });
        if let Err(reason) = write_result {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(Error::new(
                Kind::Internal,
                "volume_key_write",
                format!("cannot write temporary volume key: {reason}"),
            ));
        }

        // Atomic create-new via hard_link so two concurrent processes can NEVER clobber an
        // existing key file and orphan data on a parked remote volume.
        match std::fs::hard_link(&tmp_path, &path) {
            Ok(()) => {
                let _ = std::fs::remove_file(&tmp_path);
                let _ = durable::sync_dir(&dir);
                let mut raw_key = [0u8; VOLUME_KEY_BYTES];
                raw_key.copy_from_slice(key_bytes.as_slice());
                Ok(Self {
                    hub: hub.as_str().to_owned(),
                    account_id,
                    region,
                    volume_id,
                    key_bytes: raw_key,
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let _ = std::fs::remove_file(&tmp_path);
                Self::load_for_account(hub, home, &account_id, Some(&region))?.ok_or_else(|| {
                    Error::new(
                        Kind::Internal,
                        "volume_key_unreadable",
                        format!("volume key disappeared at {}", path.display()),
                    )
                })
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp_path);
                Err(Error::new(
                    Kind::Internal,
                    "volume_key_write",
                    format!("cannot install volume key at {}: {e}", path.display()),
                ))
            }
        }
    }

    /// Scans `~/.cozy/keys/volumes/account-*.json` strictly for keys belonging to `(hub, account_id)`
    /// whose `volume_id` matches `volume_id` (used when waking a parked rental without naming a
    /// region explicitly). Never returns another account's volume key!
    pub fn find_by_volume_id_for_account(
        hub: &Origin,
        home: &Home,
        account_id: &str,
        volume_id: &str,
    ) -> Result<Option<Self>, Error> {
        let account_id = validate_account_id(account_id)?;
        validate_volume_id(volume_id)?;
        let dir = home.volumes_dir();
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(Error::new(
                    Kind::Internal,
                    "volume_key_unreadable",
                    format!("cannot read {}: {e}", dir.display()),
                ));
            }
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.starts_with("account-") || !name.ends_with(".json") {
                continue;
            }
            let Ok(raw) = std::fs::read(&path) else {
                continue;
            };
            let raw = Zeroizing::new(raw);
            let Ok(mut stored) = serde_json::from_slice::<StoredVolumeKey>(&raw) else {
                continue;
            };
            let matches = stored.version == VOLUME_KEY_FILE_VERSION
                && stored.hub == hub.as_str()
                && stored.account_id == account_id
                && stored.volume_id == volume_id;
            if !matches {
                stored.key_b64.zeroize();
                continue;
            }
            let region = stored.region.clone();
            stored.key_b64.zeroize();
            // Verify canonical path binding so a stray/renamed file cannot spoof another account.
            if hub.account_volume_key(home, &account_id, &region) != path {
                continue;
            }
            return Self::parse_stored(&raw, &path, hub.as_str(), &account_id, &region).map(Some);
        }
        Ok(None)
    }

    fn parse_stored(
        raw: &[u8],
        path: &Path,
        expected_hub: &str,
        expected_account_id: &str,
        expected_region: &str,
    ) -> Result<Self, Error> {
        let corrupt = |why: &str| {
            Error::new(
                Kind::Validation,
                "volume_key_corrupt",
                format!("volume key file {} is invalid: {why}", path.display()),
            )
        };
        let mut stored: StoredVolumeKey = serde_json::from_slice(raw).map_err(|_| corrupt("malformed JSON"))?;
        let decoded = STANDARD.decode(stored.key_b64.trim()).map(Zeroizing::new);
        stored.key_b64.zeroize();
        if stored.version != VOLUME_KEY_FILE_VERSION {
            return Err(corrupt("unsupported version"));
        }
        if stored.hub != expected_hub {
            return Err(corrupt("hub origin mismatch"));
        }
        if stored.account_id != expected_account_id {
            return Err(corrupt("account mismatch"));
        }
        if normalize_volume_region(Some(&stored.region)) != expected_region {
            return Err(corrupt("region mismatch"));
        }
        validate_volume_id(&stored.volume_id)?;
        let decoded = decoded.map_err(|_| corrupt("malformed key_b64"))?;
        if decoded.len() != VOLUME_KEY_BYTES {
            return Err(corrupt("volume key must be exactly 64 bytes"));
        }
        let mut key_bytes = [0u8; VOLUME_KEY_BYTES];
        key_bytes.copy_from_slice(decoded.as_slice());
        Ok(Self {
            hub: stored.hub,
            account_id: stored.account_id,
            region: normalize_volume_region(Some(&stored.region)),
            volume_id: stored.volume_id,
            key_bytes,
        })
    }
}

/// Returns whether `(hub, account_id)` has already acknowledged [`VOLUME_KEY_LOSS_DISCLOSURE`] on
/// this computer.
pub fn has_loss_acknowledgement(hub: &Origin, home: &Home, account_id: &str) -> bool {
    let Ok(account_id) = validate_account_id(account_id) else {
        return false;
    };
    let path = hub.account_volume_key_ack(home, &account_id);
    let Ok(raw) = std::fs::read(&path) else {
        return false;
    };
    let Ok(stored) = serde_json::from_slice::<StoredLossAck>(&raw) else {
        return false;
    };
    stored.version == LOSS_ACK_FILE_VERSION
        && stored.hub == hub.as_str()
        && stored.account_id == account_id
        && stored.disclosure_sha256 == disclosure_sha256()
}

/// Persists the per-account first-use volume key loss acknowledgement marker (`0o600`, atomic).
pub fn record_loss_acknowledgement(hub: &Origin, home: &Home, account_id: &str) -> Result<(), Error> {
    let account_id = validate_account_id(account_id)?;
    let dir = home.volumes_dir();
    durable::private_dir(&dir).map_err(|e| {
        Error::new(
            Kind::Internal,
            "volume_key_write",
            format!("cannot create {}: {e}", dir.display()),
        )
    })?;
    let ack = StoredLossAck {
        version: LOSS_ACK_FILE_VERSION,
        hub: hub.as_str().to_owned(),
        account_id: account_id.clone(),
        acknowledged_at_s: now_unix_s(),
        disclosure_sha256: disclosure_sha256(),
    };
    let bytes = serde_json::to_vec_pretty(&ack).map_err(|e| {
        Error::new(
            Kind::Internal,
            "volume_key_write",
            format!("cannot serialize volume key acknowledgement: {e}"),
        )
    })?;
    let path = hub.account_volume_key_ack(home, &account_id);
    durable::replace(&path, &bytes, 0o600).map_err(|e| {
        Error::new(
            Kind::Internal,
            "volume_key_write",
            format!("cannot persist acknowledgement at {}: {e}", path.display()),
        )
    })
}

/// Ensures `(hub, account_id)` has explicitly acknowledged [`VOLUME_KEY_LOSS_DISCLOSURE`] before
/// creating a first persistent volume key, recording the marker when `acknowledged_now` is true.
pub fn ensure_loss_acknowledged(
    hub: &Origin,
    home: &Home,
    account_id: &str,
    acknowledged_now: bool,
) -> Result<(), Error> {
    if has_loss_acknowledgement(hub, home, account_id) {
        return Ok(());
    }
    if acknowledged_now {
        return record_loss_acknowledgement(hub, home, account_id);
    }
    Err(Error::new(
        Kind::Usage,
        "volume_key_loss_acknowledgement_required",
        VOLUME_KEY_LOSS_DISCLOSURE,
    )
    .remedy("Re-run with --acknowledge-volume-key-loss after confirming you understand this key lives only on this computer."))
}

/// Returns true when creating a volume key for `(hub, account_id, region)` requires showing and
/// acknowledging [`VOLUME_KEY_LOSS_DISCLOSURE`] first (i.e., neither the key file nor the account
/// acknowledgement marker exists yet).
pub fn needs_loss_acknowledgement(
    hub: &Origin,
    home: &Home,
    account_id: &str,
    region: Option<&str>,
) -> bool {
    let Ok(account_id) = validate_account_id(account_id) else {
        return true;
    };
    let region = normalize_volume_region(region);
    if hub.account_volume_key(home, &account_id, &region).is_file() {
        return false;
    }
    !has_loss_acknowledgement(hub, home, &account_id)
}

/// Validates a portable volume ID (`^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$`).
pub fn validate_volume_id(volume_id: &str) -> Result<(), Error> {
    let bytes = volume_id.as_bytes();
    let valid = !bytes.is_empty()
        && bytes.len() <= 63
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !valid {
        return Err(Error::new(
            Kind::Validation,
            "volume_id_invalid",
            "volume_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$",
        ));
    }
    Ok(())
}

/// Derives the deterministic owner-scoped wire volume ID (`"vol-" || hex(sha256(...)[..16])`)
/// matching the Hub's `user:<account_id>` owner scoping.
pub fn scope_volume_id(account_id: &str, client_volume_id: &str) -> Result<String, Error> {
    let account_id = validate_account_id(account_id)?;
    validate_volume_id(client_volume_id)?;
    let record_owner = if account_id.starts_with("user:") {
        account_id
    } else {
        format!("user:{account_id}")
    };
    let mut h = Sha256::new();
    h.update(SCOPED_VOLUME_ID_DOMAIN);
    h.update(record_owner.as_bytes());
    h.update([0u8]);
    h.update(client_volume_id.as_bytes());
    let digest = h.finalize();
    Ok(format!("vol-{}", hex::encode(&digest[..16])))
}

/// Computes the 16-byte raw digest and `"mlkem1024:<32 hex>"` key identifier for an `ML-KEM-1024`
/// public encapsulation key.
pub fn derive_kem_key_id(kem_public_key: &[u8]) -> ([u8; KEM_KEY_ID_HASH_BYTES], String) {
    let mut h = Sha256::new();
    h.update(KEM_KEY_ID_DOMAIN);
    h.update(kem_public_key);
    let digest = h.finalize();
    let mut hash = [0u8; KEM_KEY_ID_HASH_BYTES];
    hash.copy_from_slice(&digest[..KEM_KEY_ID_HASH_BYTES]);
    let id = format!("{KEM_KEY_ID_PREFIX}{}", hex::encode(hash));
    (hash, id)
}

/// Computes the lowercase 64-hex SHA-256 fingerprint of a raw 1952-byte `ML-DSA-65` public key.
pub fn identity_fingerprint_sha256(identity_public_key: &[u8]) -> String {
    hex::encode(Sha256::digest(identity_public_key))
}

/// Builds the exact domain-separated message signed by `ML-DSA-65` on `POST /v1/host/key-proof`:
/// `"cozy.volume.key-proof/1\0" || host_id || kem_key_id || kem_public_key || challenge`.
pub fn build_key_proof_message(
    host_id: &str,
    kem_key_id: &str,
    kem_public_key: &[u8],
    challenge: &[u8; KEY_PROOF_CHALLENGE_BYTES],
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(
        KEY_PROOF_DOMAIN.len()
            + host_id.len()
            + kem_key_id.len()
            + kem_public_key.len()
            + challenge.len(),
    );
    msg.extend_from_slice(KEY_PROOF_DOMAIN);
    msg.extend_from_slice(host_id.as_bytes());
    msg.extend_from_slice(kem_key_id.as_bytes());
    msg.extend_from_slice(kem_public_key);
    msg.extend_from_slice(challenge);
    msg
}

/// Builds length-prefixed AAD binding `(scoped_volume_id, host_id, kem_key_id)` unambiguously.
pub fn build_seal_aad(scoped_volume_id: &str, host_id: &str, kem_key_id: &str) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        SEAL_AAD_DOMAIN.len() + 12 + scoped_volume_id.len() + host_id.len() + kem_key_id.len(),
    );
    aad.extend_from_slice(SEAL_AAD_DOMAIN);
    for field in [
        scoped_volume_id.as_bytes(),
        host_id.as_bytes(),
        kem_key_id.as_bytes(),
    ] {
        aad.extend_from_slice(&(field.len() as u32).to_be_bytes());
        aad.extend_from_slice(field);
    }
    aad
}

fn derive_seal_aes_key(
    shared_secret: &[u8],
    kem_ct: &[u8],
    nonce: &[u8; AES_GCM_NONCE_BYTES],
    aad: &[u8],
) -> Result<Zeroizing<[u8; 32]>, Error> {
    let mut salt_hasher = Sha256::new();
    salt_hasher.update(kem_ct);
    salt_hasher.update(nonce);
    let salt: [u8; 32] = salt_hasher.finalize().into();

    let prk = hkdf::Salt::new(hkdf::HKDF_SHA256, &salt).extract(shared_secret);
    let info_slices = [SEAL_HKDF_INFO_DOMAIN, aad];
    let okm = prk.expand(&info_slices, hkdf::HKDF_SHA256).map_err(|_| {
        Error::new(
            Kind::Internal,
            "volume_key_seal_failed",
            "HKDF-SHA256 key derivation failed",
        )
    })?;
    let mut aes_key = Zeroizing::new([0u8; 32]);
    okm.fill(aes_key.as_mut()).map_err(|_| {
        Error::new(
            Kind::Internal,
            "volume_key_seal_failed",
            "HKDF-SHA256 key expansion failed",
        )
    })?;
    Ok(aes_key)
}

/// Seals a 512-bit (`64`-byte) volume key to a target host's verified `ML-KEM-1024` public key
/// using `ML-KEM-1024` + `HKDF-SHA256` + `AES-256-GCM` with AAD
/// `(scoped_volume_id, host_id, kem_key_id)`.
pub fn seal_volume_key(
    volume_key: &[u8; VOLUME_KEY_BYTES],
    kem_public_key: &[u8],
    scoped_volume_id: &str,
    host_id: &str,
    kem_key_id: &str,
) -> Result<String, Error> {
    if kem_public_key.len() != ML_KEM_1024_PUBLIC_KEY_BYTES {
        return Err(Error::new(
            Kind::Validation,
            "volume_key_seal_failed",
            "invalid ML-KEM-1024 public key length",
        ));
    }
    let (expected_hash, expected_id) = derive_kem_key_id(kem_public_key);
    if expected_id != kem_key_id {
        return Err(Error::new(
            Kind::Validation,
            "volume_key_seal_failed",
            "kem_key_id does not match ML-KEM-1024 public key",
        ));
    }
    let ek = EncapsulationKey::new(&ML_KEM_1024, kem_public_key).map_err(|_| {
        Error::new(
            Kind::Validation,
            "volume_key_seal_failed",
            "malformed ML-KEM-1024 public key",
        )
    })?;
    let (kem_ct, shared_secret) = ek.encapsulate().map_err(|_| {
        Error::new(
            Kind::Internal,
            "volume_key_seal_failed",
            "ML-KEM-1024 encapsulation failed",
        )
    })?;
    let kem_ct_bytes = kem_ct.as_ref();
    if kem_ct_bytes.len() != ML_KEM_1024_CIPHERTEXT_BYTES {
        return Err(Error::new(
            Kind::Internal,
            "volume_key_seal_failed",
            "unexpected ML-KEM-1024 ciphertext length",
        ));
    }

    let mut nonce = [0u8; AES_GCM_NONCE_BYTES];
    fill_random(&mut nonce)?;

    let aad = build_seal_aad(scoped_volume_id, host_id, kem_key_id);
    let aes_key = derive_seal_aes_key(shared_secret.as_ref(), kem_ct_bytes, &nonce, &aad)?;
    let unbound = UnboundKey::new(&AES_256_GCM, aes_key.as_ref()).map_err(|_| {
        Error::new(
            Kind::Internal,
            "volume_key_seal_failed",
            "AES-256-GCM key initialization failed",
        )
    })?;
    let aead = LessSafeKey::new(unbound);

    let mut in_out = Zeroizing::new(Vec::with_capacity(VOLUME_KEY_BYTES + AES_GCM_TAG_BYTES));
    in_out.extend_from_slice(volume_key);
    aead.seal_in_place_append_tag(
        Nonce::assume_unique_for_key(nonce),
        Aad::from(&aad),
        &mut *in_out,
    )
    .map_err(|_| {
        Error::new(
            Kind::Internal,
            "volume_key_seal_failed",
            "AES-256-GCM sealing failed",
        )
    })?;

    let mut envelope = Vec::with_capacity(SEALED_ENVELOPE_BYTES);
    envelope.extend_from_slice(SEAL_MAGIC_V1);
    envelope.extend_from_slice(&expected_hash);
    envelope.extend_from_slice(kem_ct_bytes);
    envelope.extend_from_slice(&nonce);
    envelope.extend_from_slice(&in_out);
    debug_assert_eq!(envelope.len(), SEALED_ENVELOPE_BYTES);

    Ok(STANDARD.encode(&envelope))
}

/// Verified host key-proof material returned by [`verify_host_key_proof`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedHostKeyProof {
    pub host_id: String,
    pub kem_key_id: String,
    pub kem_public_key: Vec<u8>,
    pub identity_fingerprint_sha256: String,
}

/// Verifies a direct [`HostKeyProofResponse`] against the expected host ID, optional advertised
/// `kem_key_id` / `identity_fingerprint_sha256`, the fresh 32-byte client challenge, and the raw
/// 1952-byte `ML-DSA-65` public key extracted from the peer's PQ-TLS leaf certificate SPKI.
pub fn verify_host_key_proof(
    proof: &HostKeyProofResponse,
    advertised: &HostKeyProof,
    expected_challenge: &[u8; KEY_PROOF_CHALLENGE_BYTES],
    tls_leaf_mldsa65_pk: &[u8],
) -> Result<VerifiedHostKeyProof, Error> {
    let bad = |msg: String| Error::new(Kind::Validation, "host_key_proof_invalid", msg);

    if advertised.host_id.trim().is_empty() || proof.host_id != advertised.host_id {
        return Err(bad(format!(
            "host_id mismatch: expected '{}', got '{}'",
            advertised.host_id, proof.host_id
        )));
    }
    let challenge = STANDARD
        .decode(proof.challenge_b64.trim())
        .map_err(|_| bad("malformed challenge_b64 in host key proof".into()))?;
    if challenge.len() != KEY_PROOF_CHALLENGE_BYTES
        || verify_slices_are_equal(&challenge, expected_challenge).is_err()
    {
        return Err(bad(
            "host key proof challenge_b64 does not match client challenge".into(),
        ));
    }

    let identity_pk = STANDARD
        .decode(proof.identity_public_key_b64.trim())
        .map_err(|_| bad("malformed identity_public_key_b64 in host key proof".into()))?;
    if identity_pk.len() != ML_DSA_65_PUBLIC_KEY_BYTES {
        return Err(bad(
            "host key proof identity_public_key_b64 has invalid ML-DSA-65 length".into(),
        ));
    }
    if tls_leaf_mldsa65_pk.len() != ML_DSA_65_PUBLIC_KEY_BYTES
        || verify_slices_are_equal(&identity_pk, tls_leaf_mldsa65_pk).is_err()
    {
        return Err(bad(
            "TLS leaf certificate ML-DSA-65 SPKI does not match host key proof identity_public_key_b64"
                .into(),
        ));
    }

    let kem_pk = STANDARD
        .decode(proof.kem_public_key_b64.trim())
        .map_err(|_| bad("malformed kem_public_key_b64 in host key proof".into()))?;
    if kem_pk.len() != ML_KEM_1024_PUBLIC_KEY_BYTES {
        return Err(bad(
            "host key proof kem_public_key_b64 has invalid ML-KEM-1024 length".into(),
        ));
    }
    let (_, derived_kem_id) = derive_kem_key_id(&kem_pk);
    if derived_kem_id != proof.kem_key_id {
        return Err(bad(
            "host key proof kem_key_id does not match kem_public_key_b64".into(),
        ));
    }
    if !advertised.kem_key_id.trim().is_empty() && advertised.kem_key_id != proof.kem_key_id {
        return Err(bad(format!(
            "host key proof kem_key_id '{}' does not match advertised '{}'",
            proof.kem_key_id, advertised.kem_key_id
        )));
    }

    let sig = STANDARD
        .decode(proof.signature_b64.trim())
        .map_err(|_| bad("malformed signature_b64 in host key proof".into()))?;
    if sig.len() != ML_DSA_65_SIGNATURE_BYTES {
        return Err(bad(
            "host key proof signature_b64 has invalid ML-DSA-65 signature length".into(),
        ));
    }

    let msg = build_key_proof_message(
        &proof.host_id,
        &proof.kem_key_id,
        &kem_pk,
        expected_challenge,
    );
    UnparsedPublicKey::new(&ML_DSA_65, &identity_pk)
        .verify(&msg, &sig)
        .map_err(|_| bad("host key proof ML-DSA-65 signature verification failed".into()))?;

    let fp = identity_fingerprint_sha256(&identity_pk);
    if let Some(expected_fp) = advertised
        .identity_fingerprint_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !expected_fp.eq_ignore_ascii_case(&fp)
    {
        return Err(bad(format!(
            "host ML-DSA-65 identity fingerprint '{fp}' does not match advertised '{expected_fp}'"
        )));
    }

    Ok(VerifiedHostKeyProof {
        host_id: proof.host_id.clone(),
        kem_key_id: proof.kem_key_id.clone(),
        kem_public_key: kem_pk,
        identity_fingerprint_sha256: fp,
    })
}

/// Extracts the raw 1952-byte FIPS 204 `ML-DSA-65` public key from a DER-encoded X.509 certificate's
/// `SubjectPublicKeyInfo`, strictly requiring RFC 9881 OID `id-ml-dsa-65` (`2.16.840.1.101.3.4.3.18`)
/// with absent parameters.
pub fn extract_mldsa65_spki_public_key(cert_der: &[u8]) -> Result<Vec<u8>, Error> {
    const OID_ML_DSA_65: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12];
    let bad = |why: &str| Error::new(Kind::Validation, "host_key_proof_invalid", why);

    let (cert_tag, cert_body, cert_rest) = read_der_tlv(cert_der)?;
    if cert_tag != 0x30 || !cert_rest.is_empty() {
        return Err(bad("TLS leaf certificate must be a single DER SEQUENCE"));
    }
    let (tbs_tag, mut cursor, _) = read_der_tlv(cert_body)?;
    if tbs_tag != 0x30 {
        return Err(bad("TLS leaf TBSCertificate must be a DER SEQUENCE"));
    }
    if cursor.first() == Some(&0xA0) {
        let (_, _, rest) = read_der_tlv(cursor)?;
        cursor = rest;
    }
    let (serial_tag, _, rest) = read_der_tlv(cursor)?;
    if serial_tag != 0x02 {
        return Err(bad("TLS leaf serialNumber must be a DER INTEGER"));
    }
    cursor = rest;
    for _ in 0..4 {
        let (tag, _, rest) = read_der_tlv(cursor)?;
        if tag != 0x30 {
            return Err(bad("TLS leaf TBSCertificate field must be a DER SEQUENCE"));
        }
        cursor = rest;
    }
    let (spki_tag, spki_body, _) = read_der_tlv(cursor)?;
    if spki_tag != 0x30 {
        return Err(bad("TLS leaf SubjectPublicKeyInfo must be a DER SEQUENCE"));
    }
    let (alg_tag, alg_body, after_alg) = read_der_tlv(spki_body)?;
    if alg_tag != 0x30 {
        return Err(bad("TLS leaf SPKI algorithm must be a DER SEQUENCE"));
    }
    let (oid_tag, oid_bytes, alg_rest) = read_der_tlv(alg_body)?;
    if oid_tag != 0x06 || oid_bytes != OID_ML_DSA_65 || !alg_rest.is_empty() {
        return Err(bad(
            "TLS leaf certificate key algorithm is not ML-DSA-65 (OID 2.16.840.1.101.3.4.3.18)",
        ));
    }
    let (pk_tag, pk_body, after_pk) = read_der_tlv(after_alg)?;
    if pk_tag != 0x03 || pk_body.is_empty() || pk_body[0] != 0 || !after_pk.is_empty() {
        return Err(bad("TLS leaf SPKI public key must be a byte-aligned BIT STRING"));
    }
    let pk = &pk_body[1..];
    if pk.len() != ML_DSA_65_PUBLIC_KEY_BYTES {
        return Err(bad("TLS leaf ML-DSA-65 SPKI has unexpected length"));
    }
    Ok(pk.to_vec())
}

/// Local TOFU + optional allowlist pin store for remote volume hosts (`~/.cozy/keys/volumes/host-pins.json`).
///
/// Once a `host_id` has been pinned to its `ML-DSA-65` identity fingerprint, any silent identity
/// change on subsequent creates or wakes fails loudly with `host_identity_key_changed`, preventing
/// MITM key substitution.
pub struct HostPinStore {
    pins_path: PathBuf,
    allowlist_path: PathBuf,
}

impl HostPinStore {
    pub fn open(home: &Home) -> Self {
        let dir = home.volumes_dir();
        Self {
            pins_path: dir.join(HOST_PINS_FILENAME),
            allowlist_path: dir.join(HOST_ALLOWLIST_FILENAME),
        }
    }

    /// Checks optional allowlist anchor and local TOFU pin for `host_id` -> `fingerprint_sha256`.
    /// Pins `host_id` atomically (`0o600`) on first verified contact; refuses loudly if an existing
    /// pin or configured allowlist disagrees.
    pub fn verify_or_pin(&self, host_id: &str, fingerprint_sha256: &str) -> Result<(), Error> {
        let host_id = host_id.trim();
        let fp = fingerprint_sha256.trim().to_ascii_lowercase();
        if host_id.is_empty() || fp.len() != 64 || !fp.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::new(
                Kind::Validation,
                "host_key_proof_invalid",
                "invalid host_id or identity fingerprint for host pin verification",
            ));
        }

        // 1. Optional allowlist anchor check (`host-allowlist.json`).
        if let Some(allowlist) = self.load_allowlist()? {
            match allowlist.hosts.get(host_id) {
                Some(allowed) => {
                    if !allowed.iter().any(|entry| entry.trim().eq_ignore_ascii_case(&fp)) {
                        return Err(Error::new(
                            Kind::Conflict,
                            "host_identity_key_changed",
                            format!(
                                "Refused to seal volume key: host '{host_id}' presented ML-DSA-65 identity fingerprint '{fp}', which is not permitted by {}",
                                self.allowlist_path.display()
                            ),
                        )
                        .remedy("Verify the host's identity out of band before updating the allowlist; do not proceed if an unexpected key swap occurred."));
                    }
                }
                None if allowlist.require_listed => {
                    return Err(Error::new(
                        Kind::Conflict,
                        "host_identity_unlisted",
                        format!(
                            "Refused to seal volume key: host '{host_id}' is not present in required allowlist {}",
                            self.allowlist_path.display()
                        ),
                    ));
                }
                None => {}
            }
        }

        // 2. Local TOFU pin check (`host-pins.json`).
        let mut store = self.load_pins()?;
        if let Some(pinned) = store.pins.get(host_id) {
            if !pinned.eq_ignore_ascii_case(&fp) {
                return Err(Error::new(
                    Kind::Conflict,
                    "host_identity_key_changed",
                    format!(
                        "SECURITY ERROR: host '{host_id}' ML-DSA-65 identity key changed (pinned '{pinned}', observed '{fp}'). Refusing to seal volume key to prevent key substitution."
                    ),
                )
                .remedy(format!(
                    "Do not proceed unless the host was intentionally re-keyed. Inspect and remove the old pin in {} only after verifying the new host fingerprint out of band.",
                    self.pins_path.display()
                )));
            }
            return Ok(());
        }

        store.version = HOST_PINS_FILE_VERSION;
        store.pins.insert(host_id.to_owned(), fp);
        self.save_pins(&store)
    }

    /// Returns the currently pinned `ML-DSA-65` identity fingerprint for `host_id`, if any.
    pub fn pinned(&self, host_id: &str) -> Result<Option<String>, Error> {
        let store = self.load_pins()?;
        Ok(store.pins.get(host_id.trim()).cloned())
    }

    fn load_pins(&self) -> Result<StoredHostPins, Error> {
        match std::fs::read(&self.pins_path) {
            Ok(raw) => serde_json::from_slice(&raw).map_err(|e| {
                Error::new(
                    Kind::Validation,
                    "host_pins_corrupt",
                    format!("cannot parse host pin store {}: {e}", self.pins_path.display()),
                )
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(StoredHostPins {
                version: HOST_PINS_FILE_VERSION,
                pins: BTreeMap::new(),
            }),
            Err(e) => Err(Error::new(
                Kind::Internal,
                "host_pins_unreadable",
                format!("cannot read host pin store {}: {e}", self.pins_path.display()),
            )),
        }
    }

    fn save_pins(&self, store: &StoredHostPins) -> Result<(), Error> {
        if let Some(dir) = self.pins_path.parent() {
            durable::private_dir(dir).map_err(|e| {
                Error::new(
                    Kind::Internal,
                    "host_pins_write",
                    format!("cannot create {}: {e}", dir.display()),
                )
            })?;
        }
        let bytes = serde_json::to_vec_pretty(store).map_err(|e| {
            Error::new(
                Kind::Internal,
                "host_pins_write",
                format!("cannot serialize host pins: {e}"),
            )
        })?;
        durable::replace(&self.pins_path, &bytes, 0o600).map_err(|e| {
            Error::new(
                Kind::Internal,
                "host_pins_write",
                format!("cannot write host pins {}: {e}", self.pins_path.display()),
            )
        })
    }

    fn load_allowlist(&self) -> Result<Option<StoredHostAllowlist>, Error> {
        match std::fs::read(&self.allowlist_path) {
            Ok(raw) => serde_json::from_slice(&raw).map(Some).map_err(|e| {
                Error::new(
                    Kind::Validation,
                    "host_allowlist_corrupt",
                    format!(
                        "cannot parse host allowlist {}: {e}",
                        self.allowlist_path.display()
                    ),
                )
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(Error::new(
                Kind::Internal,
                "host_allowlist_unreadable",
                format!(
                    "cannot read host allowlist {}: {e}",
                    self.allowlist_path.display()
                ),
            )),
        }
    }
}

/// Generates a fresh 32-byte CSPRNG challenge for `POST /v1/host/key-proof`.
pub fn generate_key_proof_challenge() -> Result<[u8; KEY_PROOF_CHALLENGE_BYTES], Error> {
    let mut challenge = [0u8; KEY_PROOF_CHALLENGE_BYTES];
    fill_random(&mut challenge)?;
    Ok(challenge)
}

/// Ephemeral FIPS 203 `ML-KEM-1024` decapsulation keypair capable of unsealing `v1` envelopes
/// produced by [`seal_volume_key`] (used in cross-crate end-to-end tests).
pub struct HostSealingKeypair {
    dk: DecapsulationKey,
    pk: Vec<u8>,
    kem_key_id: String,
    kem_key_id_hash: [u8; KEM_KEY_ID_HASH_BYTES],
}

impl HostSealingKeypair {
    pub fn generate() -> Result<Self, Error> {
        let dk = DecapsulationKey::generate(&ML_KEM_1024).map_err(|_| {
            Error::new(
                Kind::Internal,
                "volume_key_seal_failed",
                "ML-KEM-1024 key generation failed",
            )
        })?;
        let pk = dk
            .encapsulation_key()
            .and_then(|ek| ek.key_bytes())
            .map_err(|_| {
                Error::new(
                    Kind::Internal,
                    "volume_key_seal_failed",
                    "ML-KEM-1024 public key export failed",
                )
            })?
            .as_ref()
            .to_vec();
        let (kem_key_id_hash, kem_key_id) = derive_kem_key_id(&pk);
        Ok(Self {
            dk,
            pk,
            kem_key_id,
            kem_key_id_hash,
        })
    }

    pub fn kem_public_key(&self) -> &[u8] {
        &self.pk
    }

    pub fn kem_key_id(&self) -> &str {
        &self.kem_key_id
    }

    /// Decapsulates and opens a `v1` sealed volume key envelope, verifying AAD
    /// `(scoped_volume_id, host_id, kem_key_id)`.
    pub fn unseal_volume_key(
        &self,
        sealed_b64: &str,
        scoped_volume_id: &str,
        host_id: &str,
    ) -> Result<Zeroizing<[u8; VOLUME_KEY_BYTES]>, Error> {
        let bad = |msg: &str| Error::new(Kind::Validation, "volume_key_unseal_failed", msg);
        let raw = Zeroizing::new(
            STANDARD
                .decode(sealed_b64.trim())
                .map_err(|_| bad("malformed base64 sealed envelope"))?,
        );
        if raw.len() != SEALED_ENVELOPE_BYTES {
            return Err(bad("unexpected sealed envelope length"));
        }
        if verify_slices_are_equal(&raw[0..8], SEAL_MAGIC_V1).is_err() {
            return Err(bad("unsupported sealed envelope header"));
        }
        if verify_slices_are_equal(&raw[8..24], &self.kem_key_id_hash).is_err() {
            return Err(bad("sealed envelope key ID hash mismatch"));
        }
        let kem_ct = &raw[24..24 + ML_KEM_1024_CIPHERTEXT_BYTES];
        let nonce_off = 24 + ML_KEM_1024_CIPHERTEXT_BYTES;
        let mut nonce = [0u8; AES_GCM_NONCE_BYTES];
        nonce.copy_from_slice(&raw[nonce_off..nonce_off + AES_GCM_NONCE_BYTES]);
        let ct_and_tag = &raw[nonce_off + AES_GCM_NONCE_BYTES..];

        let ss = self
            .dk
            .decapsulate(Ciphertext::from(kem_ct))
            .map_err(|_| bad("ML-KEM-1024 decapsulation failed"))?;
        let aad = build_seal_aad(scoped_volume_id, host_id, &self.kem_key_id);
        let aes_key = derive_seal_aes_key(ss.as_ref(), kem_ct, &nonce, &aad)?;
        let unbound = UnboundKey::new(&AES_256_GCM, aes_key.as_ref())
            .map_err(|_| bad("AES-256-GCM init failed"))?;
        let aead = LessSafeKey::new(unbound);
        let mut buf = Zeroizing::new(ct_and_tag.to_vec());
        let plain = aead
            .open_in_place(Nonce::assume_unique_for_key(nonce), Aad::from(&aad), &mut buf)
            .map_err(|_| bad("AES-256-GCM authentication failed"))?;
        if plain.len() != VOLUME_KEY_BYTES {
            return Err(bad("unexpected unsealed key length"));
        }
        let mut out = Zeroizing::new([0u8; VOLUME_KEY_BYTES]);
        out.copy_from_slice(plain);
        Ok(out)
    }
}

fn fill_random(dest: &mut [u8]) -> Result<(), Error> {
    SystemRandom::new().fill(dest).map_err(|_| {
        Error::new(
            Kind::Internal,
            "csprng_unavailable",
            "OS cryptographic random source is unavailable",
        )
    })
}

fn validate_account_id(account_id: &str) -> Result<String, Error> {
    let trimmed = account_id.trim();
    if trimmed.is_empty() || trimmed.len() > 256 || trimmed.contains('\0') {
        return Err(Error::new(
            Kind::Validation,
            "account_id_invalid",
            "a signed-in account identifier is required for portable volume keys",
        ));
    }
    Ok(trimmed.to_owned())
}

fn disclosure_sha256() -> String {
    hex::encode(Sha256::digest(VOLUME_KEY_LOSS_DISCLOSURE.as_bytes()))
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn read_der_tlv(input: &[u8]) -> Result<(u8, &[u8], &[u8]), Error> {
    let err = || {
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            "malformed DER encoding in TLS leaf certificate",
        )
    };
    if input.len() < 2 {
        return Err(err());
    }
    let tag = input[0];
    let len_byte = input[1];
    let (len, header_len) = if len_byte < 0x80 {
        (len_byte as usize, 2usize)
    } else {
        let num_octets = (len_byte & 0x7F) as usize;
        if num_octets == 0 || num_octets > 4 || input.len() < 2 + num_octets {
            return Err(err());
        }
        let mut len = 0usize;
        for &b in &input[2..2 + num_octets] {
            len = (len << 8) | (b as usize);
        }
        (len, 2 + num_octets)
    };
    let end = header_len.checked_add(len).ok_or_else(err)?;
    if end > input.len() {
        return Err(err());
    }
    Ok((tag, &input[header_len..end], &input[end..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_lc_rs::{
        kem::{Ciphertext, DecapsulationKey},
        signature::{KeyPair as _, ML_DSA_65_SIGNING, PqdsaKeyPair},
    };

    fn test_unseal(
        dk: &DecapsulationKey,
        kem_pk: &[u8],
        sealed_b64: &str,
        scoped_volume_id: &str,
        host_id: &str,
    ) -> Result<Zeroizing<[u8; VOLUME_KEY_BYTES]>, String> {
        let raw = STANDARD
            .decode(sealed_b64.trim())
            .map_err(|_| "bad base64".to_owned())?;
        if raw.len() != SEALED_ENVELOPE_BYTES {
            return Err("bad length".into());
        }
        if &raw[0..8] != SEAL_MAGIC_V1 {
            return Err("bad magic".into());
        }
        let (expected_hash, kem_key_id) = derive_kem_key_id(kem_pk);
        if &raw[8..24] != expected_hash {
            return Err("kem_key_id_hash mismatch".into());
        }
        let kem_ct = &raw[24..24 + ML_KEM_1024_CIPHERTEXT_BYTES];
        let nonce_off = 24 + ML_KEM_1024_CIPHERTEXT_BYTES;
        let mut nonce = [0u8; AES_GCM_NONCE_BYTES];
        nonce.copy_from_slice(&raw[nonce_off..nonce_off + AES_GCM_NONCE_BYTES]);
        let ct_and_tag = &raw[nonce_off + AES_GCM_NONCE_BYTES..];

        let ss = dk
            .decapsulate(Ciphertext::from(kem_ct))
            .map_err(|_| "decapsulate failed".to_owned())?;
        let aad = build_seal_aad(scoped_volume_id, host_id, &kem_key_id);
        let aes_key = derive_seal_aes_key(ss.as_ref(), kem_ct, &nonce, &aad)
            .map_err(|e| e.message.clone())?;
        let aead = LessSafeKey::new(UnboundKey::new(&AES_256_GCM, aes_key.as_ref()).unwrap());
        let mut buf = ct_and_tag.to_vec();
        let plain = aead
            .open_in_place(Nonce::assume_unique_for_key(nonce), Aad::from(&aad), &mut buf)
            .map_err(|_| "AEAD auth failed".to_owned())?;
        let mut out = Zeroizing::new([0u8; VOLUME_KEY_BYTES]);
        out.copy_from_slice(plain);
        Ok(out)
    }

    #[test]
    fn per_account_isolation_same_hub_and_region_produces_independent_keys() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let hub = Origin::parse("https://hub.example.test").unwrap();

        let key_a =
            VolumeKey::load_or_create_for_account(&hub, &home, "acct-alice", Some("us-east"), true)
                .unwrap();
        let key_b =
            VolumeKey::load_or_create_for_account(&hub, &home, "acct-bob", Some("us-east"), true)
                .unwrap();

        assert_ne!(key_a.volume_id, key_b.volume_id);
        assert_ne!(key_a.key_bytes(), key_b.key_bytes());
        assert_ne!(
            hub.account_volume_key(&home, "acct-alice", "us-east"),
            hub.account_volume_key(&home, "acct-bob", "us-east")
        );

        // Reloading returns the exact same key per account (never overwrites).
        let key_a_reload =
            VolumeKey::load_or_create_for_account(&hub, &home, "acct-alice", Some("US-EAST"), false)
                .unwrap();
        assert_eq!(key_a.volume_id, key_a_reload.volume_id);
        assert_eq!(key_a.key_bytes(), key_a_reload.key_bytes());

        // Finding by volume_id is strictly account-scoped: Bob CANNOT load Alice's volume_id.
        assert!(
            VolumeKey::find_by_volume_id_for_account(&hub, &home, "acct-bob", &key_a.volume_id)
                .unwrap()
                .is_none()
        );
        let found_a =
            VolumeKey::find_by_volume_id_for_account(&hub, &home, "acct-alice", &key_a.volume_id)
                .unwrap()
                .expect("Alice finds her own volume key");
        assert_eq!(found_a.key_bytes(), key_a.key_bytes());

        // Debug representation NEVER leaks key material.
        let dbg = format!("{key_a:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&STANDARD.encode(key_a.key_bytes())));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(hub.account_volume_key(&home, "acct-alice", "us-east"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "volume key file must be mode 0600");
        }
    }

    #[test]
    fn first_use_loss_disclosure_blocks_creation_until_acknowledged_per_account() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let hub = Origin::parse("https://hub.example.test").unwrap();

        assert!(needs_loss_acknowledgement(&hub, &home, "acct-alice", Some("default")));
        let refused = VolumeKey::load_or_create_for_account(
            &hub,
            &home,
            "acct-alice",
            Some("default"),
            false,
        )
        .unwrap_err();
        assert_eq!(refused.code, "volume_key_loss_acknowledgement_required");
        assert_eq!(refused.message, VOLUME_KEY_LOSS_DISCLOSURE);
        assert!(!hub.account_volume_key(&home, "acct-alice", "default").exists());

        // Acknowledging for Alice persists her ack and lets her create keys in any region.
        let key_a = VolumeKey::load_or_create_for_account(
            &hub,
            &home,
            "acct-alice",
            Some("default"),
            true,
        )
        .unwrap();
        assert!(!needs_loss_acknowledgement(&hub, &home, "acct-alice", Some("default")));
        assert!(!needs_loss_acknowledgement(&hub, &home, "acct-alice", Some("eu-west")));
        let key_a_eu = VolumeKey::load_or_create_for_account(
            &hub,
            &home,
            "acct-alice",
            Some("eu-west"),
            false,
        )
        .unwrap();
        assert_ne!(key_a.volume_id, key_a_eu.volume_id);

        // Bob on the same Hub STILL must acknowledge independently!
        assert!(needs_loss_acknowledgement(&hub, &home, "acct-bob", Some("default")));
        let bob_refused = VolumeKey::load_or_create_for_account(
            &hub,
            &home,
            "acct-bob",
            Some("default"),
            false,
        )
        .unwrap_err();
        assert_eq!(bob_refused.code, "volume_key_loss_acknowledgement_required");
    }

    #[test]
    fn mlkem1024_seal_unseal_roundtrip_and_aad_binding() {
        let dk = DecapsulationKey::generate(&ML_KEM_1024).unwrap();
        let kem_pk = dk.encapsulation_key().unwrap().key_bytes().unwrap();
        let (_, kem_key_id) = derive_kem_key_id(kem_pk.as_ref());

        let vol_key = [0x5Au8; VOLUME_KEY_BYTES];
        let scoped_vol = scope_volume_id("acct-alice", "vol-0123456789abcdef").unwrap();
        assert!(scoped_vol.starts_with("vol-"));
        assert_eq!(scoped_vol.len(), 36);

        let sealed = seal_volume_key(&vol_key, kem_pk.as_ref(), &scoped_vol, "host-01", &kem_key_id)
            .unwrap();
        assert_eq!(STANDARD.decode(&sealed).unwrap().len(), SEALED_ENVELOPE_BYTES);

        let opened = test_unseal(&dk, kem_pk.as_ref(), &sealed, &scoped_vol, "host-01").unwrap();
        assert_eq!(&*opened, &vol_key);

        // AAD tamper checks: wrong scoped_volume_id, wrong host_id, wrong host key, flipped bit.
        assert!(test_unseal(&dk, kem_pk.as_ref(), &sealed, "vol-other", "host-01").is_err());
        assert!(test_unseal(&dk, kem_pk.as_ref(), &sealed, &scoped_vol, "host-02").is_err());

        let other_dk = DecapsulationKey::generate(&ML_KEM_1024).unwrap();
        let other_pk = other_dk.encapsulation_key().unwrap().key_bytes().unwrap();
        assert!(test_unseal(&other_dk, other_pk.as_ref(), &sealed, &scoped_vol, "host-01").is_err());

        let mut tampered = STANDARD.decode(&sealed).unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(
            test_unseal(
                &dk,
                kem_pk.as_ref(),
                &STANDARD.encode(&tampered),
                &scoped_vol,
                "host-01"
            )
            .is_err()
        );
    }

    #[test]
    fn host_key_proof_verification_and_tofu_pin_blocks_mitm_key_swap() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();

        let id_kp = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        let id_pk = id_kp.public_key().as_ref().to_vec();
        let id_fp = identity_fingerprint_sha256(&id_pk);

        let dk = DecapsulationKey::generate(&ML_KEM_1024).unwrap();
        let kem_pk = dk.encapsulation_key().unwrap().key_bytes().unwrap();
        let (_, kem_key_id) = derive_kem_key_id(kem_pk.as_ref());

        let challenge = generate_key_proof_challenge().unwrap();
        let msg = build_key_proof_message("host-01", &kem_key_id, kem_pk.as_ref(), &challenge);
        let mut sig = vec![0u8; ML_DSA_65_SIGNATURE_BYTES];
        let sig_len = id_kp.sign(&msg, &mut sig).unwrap();
        sig.truncate(sig_len);

        let advertised = HostKeyProof {
            host_id: "host-01".into(),
            key_proof_endpoint: "https://127.0.0.1:8444/v1/host/key-proof".into(),
            kem_key_id: kem_key_id.clone(),
            identity_fingerprint_sha256: Some(id_fp.clone()),
            scoped_volume_id: None,
        };
        let resp = HostKeyProofResponse {
            host_id: "host-01".into(),
            kem_key_id: kem_key_id.clone(),
            kem_public_key_b64: STANDARD.encode(kem_pk.as_ref()),
            identity_public_key_b64: STANDARD.encode(&id_pk),
            challenge_b64: STANDARD.encode(challenge),
            signature_b64: STANDARD.encode(&sig),
        };

        let verified = verify_host_key_proof(&resp, &advertised, &challenge, &id_pk).unwrap();
        assert_eq!(verified.identity_fingerprint_sha256, id_fp);
        assert_eq!(verified.kem_public_key, kem_pk.as_ref());

        // TLS leaf SPKI mismatch is rejected!
        let attacker_kp = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        assert_eq!(
            verify_host_key_proof(&resp, &advertised, &challenge, attacker_kp.public_key().as_ref())
                .unwrap_err()
                .code,
            "host_key_proof_invalid"
        );

        // Replayed/wrong challenge is rejected!
        let other_challenge = generate_key_proof_challenge().unwrap();
        assert_eq!(
            verify_host_key_proof(&resp, &advertised, &other_challenge, &id_pk)
                .unwrap_err()
                .code,
            "host_key_proof_invalid"
        );

        // TOFU pin accepts first contact and persists pin; subsequent MITM identity swap is refused!
        let pins = HostPinStore::open(&home);
        pins.verify_or_pin("host-01", &id_fp).unwrap();
        assert_eq!(pins.pinned("host-01").unwrap().as_deref(), Some(id_fp.as_str()));
        pins.verify_or_pin("host-01", &id_fp).unwrap();

        let mitm_fp = identity_fingerprint_sha256(attacker_kp.public_key().as_ref());
        let err = pins.verify_or_pin("host-01", &mitm_fp).unwrap_err();
        assert_eq!(err.code, "host_identity_key_changed");

        // Optional allowlist anchor enforces explicit fingerprints even before TOFU!
        let allowlist = serde_json::json!({
            "hosts": { "host-02": [id_fp] },
            "require_listed": true
        });
        std::fs::write(
            home.volumes_dir().join(HOST_ALLOWLIST_FILENAME),
            serde_json::to_vec(&allowlist).unwrap(),
        )
        .unwrap();
        assert_eq!(
            pins.verify_or_pin("host-02", &mitm_fp).unwrap_err().code,
            "host_identity_key_changed"
        );
        assert_eq!(
            pins.verify_or_pin("host-unlisted", &mitm_fp)
                .unwrap_err()
                .code,
            "host_identity_unlisted"
        );
        pins.verify_or_pin("host-02", &id_fp).unwrap();
    }

    #[test]
    fn extract_mldsa65_spki_parses_minted_leaf_cert() {
        let (cert_pem, _) = crate::tls::mint_mldsa65_leaf("host-01.example.test").unwrap();
        let b64: String = cert_pem
            .lines()
            .filter(|l| !l.starts_with("-----"))
            .collect();
        let der = STANDARD.decode(b64).unwrap();
        let pk = extract_mldsa65_spki_public_key(&der).unwrap();
        assert_eq!(pk.len(), ML_DSA_65_PUBLIC_KEY_BYTES);
    }
}
