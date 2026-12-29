//! Client-held portable volume encryption keys, post-quantum host key-proof verification,
//! hub-scoped host identity pinning with optional offline pure-PQ Fleet Root CA trust, and
//! zero-knowledge volume key sealing.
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
//!   leaf's raw `ML-DSA-65` SPKI, sends a fresh 32-byte CSPRNG challenge, verifies the host's
//!   `ML-DSA-65` signature over length-prefixed `(host_id, kem_key_id, kem_public_key, challenge,
//!   seal_nonce)`, authorizes the host identity (hub-scoped TOFU / Fleet Root CA / allowlist /
//!   explicit user approval, failing closed on never-before-seen hosts for existing volume keys),
//!   and only then seals the 512-bit volume key to the directly verified `ML-KEM-1024` public key.
//! - Sealed volume key envelope (`v1`, fixed `1716` raw bytes -> `2288` standard Base64 chars):
//!   `magic ("CZVSEAL1", 8B) || kem_key_id_hash (16B) || seal_nonce (32B) || kem_ciphertext (1568B) || nonce (12B) || aes256gcm_ct_and_tag (80B)`
//!   using `ML-KEM-1024` + `HKDF-SHA256` + `AES-256-GCM` with length-prefixed AAD binding
//!   `(scoped_volume_id, host_id, kem_key_id, seal_nonce, creator_public_key)`.
use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    io::Write as _,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use aws_lc_rs::{
    aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey},
    constant_time::verify_slices_are_equal,
    hkdf,
    kem::{Ciphertext, DecapsulationKey, EncapsulationKey, ML_KEM_1024},
    rand::{SecureRandom as _, SystemRandom},
    signature::{ML_DSA_65, ML_DSA_87, UnparsedPublicKey},
};
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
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

/// Exact byte lengths for NIST FIPS 203 `ML-KEM-1024` and FIPS 204 `ML-DSA-65` / `ML-DSA-87`.
pub const ML_KEM_1024_PUBLIC_KEY_BYTES: usize = 1568;
pub const ML_KEM_1024_CIPHERTEXT_BYTES: usize = 1568;
pub const ML_DSA_65_PUBLIC_KEY_BYTES: usize = 1952;
pub const ML_DSA_65_SIGNATURE_BYTES: usize = 3309;
pub const ML_DSA_87_PUBLIC_KEY_BYTES: usize = 2592;
pub const ML_DSA_87_SIGNATURE_BYTES: usize = 4627;
pub const KEY_PROOF_CHALLENGE_BYTES: usize = 32;
pub const SEAL_NONCE_BYTES: usize = 32;
pub const SEAL_NONCE_TTL_SECS: u64 = 120;
pub const MAX_PENDING_SEAL_NONCES: usize = 8192;
pub const KEM_KEY_ID_HASH_BYTES: usize = 16;
pub const AES_GCM_NONCE_BYTES: usize = 12;
pub const AES_GCM_TAG_BYTES: usize = 16;

/// Exact decoded byte length of a `v1` sealed 512-bit volume key envelope (`1716` bytes).
pub const SEALED_ENVELOPE_BYTES: usize = SEAL_MAGIC_V1.len()
    + KEM_KEY_ID_HASH_BYTES
    + SEAL_NONCE_BYTES
    + ML_KEM_1024_CIPHERTEXT_BYTES
    + AES_GCM_NONCE_BYTES
    + VOLUME_KEY_BYTES
    + AES_GCM_TAG_BYTES;

const VOLUME_KEY_FILE_VERSION: u32 = 1;
const LOSS_ACK_FILE_VERSION: u32 = 1;
const HOST_PINS_FILE_VERSION: u32 = 2;
const RENTAL_HOSTS_FILE_VERSION: u32 = 1;
const HOST_PINS_FILENAME: &str = "host-pins.json";
const RENTAL_HOSTS_FILENAME: &str = "rental-hosts.json";
const HOST_ALLOWLIST_FILENAME: &str = "host-allowlist.json";
const FLEET_ROOT_CA_DER_FILENAME: &str = "fleet-root-ca.der";
const FLEET_ROOT_CA_PEM_FILENAME: &str = "fleet-root-ca.pem";

// RFC 9881 pure post-quantum ML-DSA OIDs (zero ECC).
const OID_ML_DSA_65: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12];
const OID_ML_DSA_87: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x13];
const OID_COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03];
const OID_SUBJECT_ALT_NAME: &[u8] = &[0x55, 0x1D, 0x11];
const OID_BASIC_CONSTRAINTS: &[u8] = &[0x55, 0x1D, 0x13];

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
    pub seal_nonce_b64: String,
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

#[derive(Serialize, Deserialize, Zeroize, ZeroizeOnDrop)]
#[serde(deny_unknown_fields)]
struct StoredVolumeKey {
    #[zeroize(skip)]
    version: u32,
    #[zeroize(skip)]
    hub: String,
    #[zeroize(skip)]
    account_id: String,
    #[zeroize(skip)]
    region: String,
    #[zeroize(skip)]
    volume_id: String,
    key_b64: String,
    #[zeroize(skip)]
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
    /// `hub_origin` -> (`host_id` -> lowercase 64-hex `SHA-256(raw_1952B_mldsa65_identity_pk)`).
    hubs: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct StoredRentalHosts {
    version: u32,
    /// `hub_origin` -> (`rental_id` -> verified `host_id`).
    hubs: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct StoredHostAllowlist {
    /// Hub-scoped allowlist: `hub_origin` -> (`host_id` -> allowed lowercase 64-hex fingerprints).
    hubs: BTreeMap<String, BTreeMap<String, Vec<String>>>,
    /// Optional fallback allowlist across Hubs: `host_id` -> allowed fingerprints.
    hosts: BTreeMap<String, Vec<String>>,
    /// Optional DER-encoded pure-PQ Fleet Root CA (`ML-DSA-65` / `ML-DSA-87`) in standard Base64.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fleet_root_ca_b64: Option<String>,
    /// Optional list of DER-encoded pure-PQ Fleet Root CAs in standard Base64.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    fleet_root_cas_b64: Vec<String>,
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
        let region = normalize_volume_region(Some(&region.into()))?;
        Ok(Self {
            hub: hub.into(),
            account_id,
            region,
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
    /// `(scoped_volume_id, host_id, kem_key_id, seal_nonce, creator_public_key)`.
    pub fn seal_for_host(
        &self,
        kem_public_key: &[u8],
        scoped_volume_id: &str,
        host_id: &str,
        kem_key_id: &str,
        seal_nonce: &[u8; SEAL_NONCE_BYTES],
        creator_public_key: &str,
    ) -> Result<String, Error> {
        seal_volume_key(
            &self.key_bytes,
            kem_public_key,
            scoped_volume_id,
            host_id,
            kem_key_id,
            seal_nonce,
            creator_public_key,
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
        let region = normalize_volume_region(region)?;
        let path = hub.account_volume_key(home, &account_id, &region)?;
        match std::fs::read(&path) {
            Ok(raw) => {
                let raw = Zeroizing::new(raw);
                Self::parse_stored(&raw, &path, hub.as_str(), &account_id, &region).map(Some)
            }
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
        let region = normalize_volume_region(region)?;
        let path = hub.account_volume_key(home, &account_id, &region)?;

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

        let stored = StoredVolumeKey {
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
        drop(stored);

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
            let Ok(stored) = serde_json::from_slice::<StoredVolumeKey>(&raw) else {
                continue;
            };
            let matches = stored.version == VOLUME_KEY_FILE_VERSION
                && stored.hub == hub.as_str()
                && stored.account_id == account_id
                && stored.volume_id == volume_id;
            if !matches {
                continue;
            }
            let region = stored.region.clone();
            drop(stored);
            // Verify canonical path binding so a stray/renamed file cannot spoof another account.
            let Ok(expected_path) = hub.account_volume_key(home, &account_id, &region) else {
                continue;
            };
            if expected_path != path {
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
        let stored: StoredVolumeKey =
            serde_json::from_slice(raw).map_err(|_| corrupt("malformed JSON"))?;
        let decoded = STANDARD.decode(stored.key_b64.trim()).map(Zeroizing::new);
        if stored.version != VOLUME_KEY_FILE_VERSION {
            return Err(corrupt("unsupported version"));
        }
        if stored.hub != expected_hub {
            return Err(corrupt("hub origin mismatch"));
        }
        if stored.account_id != expected_account_id {
            return Err(corrupt("account mismatch"));
        }
        let parsed_region = normalize_volume_region(Some(&stored.region))
            .map_err(|_| corrupt("invalid region"))?;
        if parsed_region != expected_region {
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
            hub: stored.hub.clone(),
            account_id: stored.account_id.clone(),
            region: parsed_region,
            volume_id: stored.volume_id.clone(),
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
    let Ok(region) = normalize_volume_region(region) else {
        return true;
    };
    if hub
        .account_volume_key(home, &account_id, &region)
        .is_ok_and(|path| path.is_file())
    {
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

/// Validates canonical unpadded base64url encoding of a raw 1952-byte FIPS 204 `ML-DSA-65`
/// rental owner public key.
pub fn validate_creator_public_key_b64url(creator_public_key: &str) -> Result<String, Error> {
    let trimmed = creator_public_key.trim();
    if trimmed.is_empty() {
        return Err(Error::new(
            Kind::Validation,
            "creator_public_key_invalid",
            "creator_public_key must be non-empty unpadded base64url ML-DSA-65 public key",
        ));
    }
    let decoded = URL_SAFE_NO_PAD.decode(trimmed).map_err(|_| {
        Error::new(
            Kind::Validation,
            "creator_public_key_invalid",
            "creator_public_key must be valid unpadded base64url",
        )
    })?;
    if decoded.len() != ML_DSA_65_PUBLIC_KEY_BYTES || URL_SAFE_NO_PAD.encode(&decoded) != trimmed {
        return Err(Error::new(
            Kind::Validation,
            "creator_public_key_invalid",
            "creator_public_key must be canonical unpadded base64url encoding of a 1952-byte ML-DSA-65 public key",
        ));
    }
    Ok(trimmed.to_owned())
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

/// Builds the exact domain-separated length-prefixed message signed by `ML-DSA-65` on
/// `POST /v1/host/key-proof`:
/// `"cozy.volume.key-proof/1\0" || len(host_id) || host_id || len(kem_key_id) || kem_key_id || len(kem_pk) || kem_pk || len(challenge) || challenge || len(seal_nonce) || seal_nonce`.
pub fn build_key_proof_message(
    host_id: &str,
    kem_key_id: &str,
    kem_public_key: &[u8],
    challenge: &[u8; KEY_PROOF_CHALLENGE_BYTES],
    seal_nonce: &[u8; SEAL_NONCE_BYTES],
) -> Vec<u8> {
    let mut msg = Vec::with_capacity(
        KEY_PROOF_DOMAIN.len()
            + 20
            + host_id.len()
            + kem_key_id.len()
            + kem_public_key.len()
            + challenge.len()
            + seal_nonce.len(),
    );
    msg.extend_from_slice(KEY_PROOF_DOMAIN);
    for field in [
        host_id.as_bytes(),
        kem_key_id.as_bytes(),
        kem_public_key,
        challenge.as_slice(),
        seal_nonce.as_slice(),
    ] {
        msg.extend_from_slice(&(field.len() as u32).to_be_bytes());
        msg.extend_from_slice(field);
    }
    msg
}

/// Builds length-prefixed AAD binding
/// `(scoped_volume_id, host_id, kem_key_id, seal_nonce, creator_public_key)` unambiguously.
pub fn build_seal_aad(
    scoped_volume_id: &str,
    host_id: &str,
    kem_key_id: &str,
    seal_nonce: &[u8; SEAL_NONCE_BYTES],
    creator_public_key: &str,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        SEAL_AAD_DOMAIN.len()
            + 20
            + scoped_volume_id.len()
            + host_id.len()
            + kem_key_id.len()
            + seal_nonce.len()
            + creator_public_key.len(),
    );
    aad.extend_from_slice(SEAL_AAD_DOMAIN);
    for field in [
        scoped_volume_id.as_bytes(),
        host_id.as_bytes(),
        kem_key_id.as_bytes(),
        seal_nonce.as_slice(),
        creator_public_key.as_bytes(),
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
/// `(scoped_volume_id, host_id, kem_key_id, seal_nonce, creator_public_key)`.
pub fn seal_volume_key(
    volume_key: &[u8; VOLUME_KEY_BYTES],
    kem_public_key: &[u8],
    scoped_volume_id: &str,
    host_id: &str,
    kem_key_id: &str,
    seal_nonce: &[u8; SEAL_NONCE_BYTES],
    creator_public_key: &str,
) -> Result<String, Error> {
    let creator_pk = validate_creator_public_key_b64url(creator_public_key)?;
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

    let aad = build_seal_aad(
        scoped_volume_id,
        host_id,
        kem_key_id,
        seal_nonce,
        &creator_pk,
    );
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
    envelope.extend_from_slice(seal_nonce);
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
    pub seal_nonce: [u8; SEAL_NONCE_BYTES],
    pub leaf_cert_der: Vec<u8>,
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

    let seal_nonce_raw = STANDARD
        .decode(proof.seal_nonce_b64.trim())
        .map_err(|_| bad("malformed seal_nonce_b64 in host key proof".into()))?;
    if seal_nonce_raw.len() != SEAL_NONCE_BYTES {
        return Err(bad(
            "host key proof seal_nonce_b64 must decode to 32 bytes".into(),
        ));
    }
    let mut seal_nonce = [0u8; SEAL_NONCE_BYTES];
    seal_nonce.copy_from_slice(&seal_nonce_raw);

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
        &seal_nonce,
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
        seal_nonce,
        leaf_cert_der: Vec::new(),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PqDsaAlg {
    MlDsa65,
    MlDsa87,
}

impl PqDsaAlg {
    fn from_oid(oid: &[u8]) -> Option<Self> {
        if oid == OID_ML_DSA_65 {
            Some(Self::MlDsa65)
        } else if oid == OID_ML_DSA_87 {
            Some(Self::MlDsa87)
        } else {
            None
        }
    }

    fn expected_pk_len(self) -> usize {
        match self {
            Self::MlDsa65 => ML_DSA_65_PUBLIC_KEY_BYTES,
            Self::MlDsa87 => ML_DSA_87_PUBLIC_KEY_BYTES,
        }
    }

    fn expected_sig_len(self) -> usize {
        match self {
            Self::MlDsa65 => ML_DSA_65_SIGNATURE_BYTES,
            Self::MlDsa87 => ML_DSA_87_SIGNATURE_BYTES,
        }
    }

    fn verify(self, pk: &[u8], msg: &[u8], sig: &[u8]) -> Result<(), ()> {
        if pk.len() != self.expected_pk_len() || sig.len() != self.expected_sig_len() {
            return Err(());
        }
        match self {
            Self::MlDsa65 => UnparsedPublicKey::new(&ML_DSA_65, pk)
                .verify(msg, sig)
                .map_err(|_| ()),
            Self::MlDsa87 => UnparsedPublicKey::new(&ML_DSA_87, pk)
                .verify(msg, sig)
                .map_err(|_| ()),
        }
    }
}

struct ParsedPqCert<'a> {
    tbs_tlv: &'a [u8],
    inner_sig_alg: PqDsaAlg,
    outer_sig_alg: PqDsaAlg,
    issuer_tlv: &'a [u8],
    not_before_unix: i64,
    not_after_unix: i64,
    subject_tlv: &'a [u8],
    subject_body: &'a [u8],
    spki_alg: PqDsaAlg,
    spki_pk: &'a [u8],
    extensions_body: Option<&'a [u8]>,
    signature: &'a [u8],
}

fn parse_pq_cert(cert_der: &[u8]) -> Result<ParsedPqCert<'_>, Error> {
    let bad = |why: &str| Error::new(Kind::Validation, "host_key_proof_invalid", why);

    let (cert_tag, cert_body, cert_rest) = read_der_tlv(cert_der)?;
    if cert_tag != 0x30 || !cert_rest.is_empty() {
        return Err(bad("X.509 certificate must be a single DER SEQUENCE"));
    }
    let (tbs_tag, tbs_tlv, mut cursor, after_tbs) = read_der_tlv_with_raw(cert_body)?;
    if tbs_tag != 0x30 {
        return Err(bad("X.509 TBSCertificate must be a DER SEQUENCE"));
    }
    let (outer_alg_tag, outer_alg_body, after_outer_alg) = read_der_tlv(after_tbs)?;
    if outer_alg_tag != 0x30 {
        return Err(bad("X.509 signatureAlgorithm must be a DER SEQUENCE"));
    }
    let outer_sig_alg = parse_pq_alg_id(outer_alg_body)?;
    let (sig_tag, sig_body, after_sig) = read_der_tlv(after_outer_alg)?;
    if sig_tag != 0x03 || sig_body.is_empty() || sig_body[0] != 0 || !after_sig.is_empty() {
        return Err(bad("X.509 signatureValue must be a byte-aligned BIT STRING"));
    }
    let signature = &sig_body[1..];

    // TBSCertificate: optional [0] version, serialNumber, signature, issuer, validity, subject, spki, optional [3] extensions.
    if cursor.first() == Some(&0xA0) {
        let (_, _, rest) = read_der_tlv(cursor)?;
        cursor = rest;
    }
    let (serial_tag, _, rest) = read_der_tlv(cursor)?;
    if serial_tag != 0x02 {
        return Err(bad("X.509 serialNumber must be a DER INTEGER"));
    }
    cursor = rest;

    let (inner_alg_tag, inner_alg_body, rest) = read_der_tlv(cursor)?;
    if inner_alg_tag != 0x30 {
        return Err(bad("X.509 TBS signature algorithm must be a DER SEQUENCE"));
    }
    let inner_sig_alg = parse_pq_alg_id(inner_alg_body)?;
    cursor = rest;

    let (issuer_tag, issuer_tlv, _, rest) = read_der_tlv_with_raw(cursor)?;
    if issuer_tag != 0x30 {
        return Err(bad("X.509 issuer must be a DER SEQUENCE"));
    }
    cursor = rest;

    let (val_tag, val_body, rest) = read_der_tlv(cursor)?;
    if val_tag != 0x30 {
        return Err(bad("X.509 validity must be a DER SEQUENCE"));
    }
    let (nb_tag, nb_body, after_nb) = read_der_tlv(val_body)?;
    let (na_tag, na_body, after_na) = read_der_tlv(after_nb)?;
    if !after_na.is_empty() {
        return Err(bad("X.509 validity contains trailing bytes"));
    }
    let not_before_unix = parse_x509_time(nb_tag, nb_body)?;
    let not_after_unix = parse_x509_time(na_tag, na_body)?;
    cursor = rest;

    let (subj_tag, subject_tlv, subject_body, rest) = read_der_tlv_with_raw(cursor)?;
    if subj_tag != 0x30 {
        return Err(bad("X.509 subject must be a DER SEQUENCE"));
    }
    cursor = rest;

    let (spki_tag, spki_body, mut rest) = read_der_tlv(cursor)?;
    if spki_tag != 0x30 {
        return Err(bad("X.509 SubjectPublicKeyInfo must be a DER SEQUENCE"));
    }
    let (spki_alg_tag, spki_alg_body, after_spki_alg) = read_der_tlv(spki_body)?;
    if spki_alg_tag != 0x30 {
        return Err(bad("X.509 SPKI algorithm must be a DER SEQUENCE"));
    }
    let spki_alg = parse_pq_alg_id(spki_alg_body)?;
    let (pk_tag, pk_body, after_pk) = read_der_tlv(after_spki_alg)?;
    if pk_tag != 0x03 || pk_body.is_empty() || pk_body[0] != 0 || !after_pk.is_empty() {
        return Err(bad("X.509 SPKI public key must be a byte-aligned BIT STRING"));
    }
    let spki_pk = &pk_body[1..];
    if spki_pk.len() != spki_alg.expected_pk_len() {
        return Err(bad("X.509 SPKI ML-DSA public key has unexpected length"));
    }

    let mut extensions_body = None;
    while !rest.is_empty() {
        let (tag, body, next) = read_der_tlv(rest)?;
        if tag == 0xA3 {
            let (ext_seq_tag, ext_seq_body, ext_trailing) = read_der_tlv(body)?;
            if ext_seq_tag != 0x30 || !ext_trailing.is_empty() {
                return Err(bad("X.509 extensions must be a DER SEQUENCE"));
            }
            extensions_body = Some(ext_seq_body);
        }
        rest = next;
    }

    Ok(ParsedPqCert {
        tbs_tlv,
        inner_sig_alg,
        outer_sig_alg,
        issuer_tlv,
        not_before_unix,
        not_after_unix,
        subject_tlv,
        subject_body,
        spki_alg,
        spki_pk,
        extensions_body,
        signature,
    })
}

fn parse_pq_alg_id(alg_body: &[u8]) -> Result<PqDsaAlg, Error> {
    let bad = |why: &str| Error::new(Kind::Validation, "host_key_proof_invalid", why);
    let (oid_tag, oid_bytes, rest) = read_der_tlv(alg_body)?;
    if oid_tag != 0x06 || !rest.is_empty() {
        return Err(bad(
            "X.509 algorithm identifier must be a pure ML-DSA OID with absent parameters",
        ));
    }
    PqDsaAlg::from_oid(oid_bytes).ok_or_else(|| {
        bad("X.509 certificate algorithm is not pure post-quantum ML-DSA-65 or ML-DSA-87")
    })
}

fn parse_x509_time(tag: u8, bytes: &[u8]) -> Result<i64, Error> {
    let bad = || {
        Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            "malformed X.509 certificate validity timestamp",
        )
    };
    let expected_len = match tag {
        0x17 => 13,
        0x18 => 15,
        _ => return Err(bad()),
    };
    if bytes.len() != expected_len
        || bytes[expected_len - 1] != b'Z'
        || !bytes[..expected_len - 1].iter().all(u8::is_ascii_digit)
    {
        return Err(bad());
    }
    let text = std::str::from_utf8(bytes).map_err(|_| bad())?;
    let (year, rest) = match tag {
        0x17 => {
            let yy: i64 = text[0..2].parse().map_err(|_| bad())?;
            let year = if yy >= 50 { 1900 + yy } else { 2000 + yy };
            (year, &text[2..12])
        }
        0x18 => {
            let yyyy: i64 = text[0..4].parse().map_err(|_| bad())?;
            (yyyy, &text[4..14])
        }
        _ => return Err(bad()),
    };
    let month: u32 = rest[0..2].parse().map_err(|_| bad())?;
    let day: u32 = rest[2..4].parse().map_err(|_| bad())?;
    let hour: u32 = rest[4..6].parse().map_err(|_| bad())?;
    let minute: u32 = rest[6..8].parse().map_err(|_| bad())?;
    let second: u32 = rest[8..10].parse().map_err(|_| bad())?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return Err(bad());
    }
    // RFC 5280 §4.1.2.5 sentinel `99991231235959Z` -> effectively never expires.
    if year >= 9999 {
        return Ok(i64::MAX / 2);
    }
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = if month > 2 { month - 3 } else { month + 9 } as u64;
    let doy = (153 * m + 2) / 5 + u64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe as i64 - 719_468;
    Ok(days * 86_400 + i64::from(hour) * 3_600 + i64::from(minute) * 60 + i64::from(second))
}

fn cert_is_ca(cert: &ParsedPqCert<'_>) -> bool {
    let Some(mut ext_cursor) = cert.extensions_body else {
        return false;
    };
    while !ext_cursor.is_empty() {
        let Ok((tag, ext_body, next)) = read_der_tlv(ext_cursor) else {
            return false;
        };
        ext_cursor = next;
        if tag != 0x30 {
            continue;
        }
        let Ok((oid_tag, oid, rest)) = read_der_tlv(ext_body) else {
            continue;
        };
        if oid_tag != 0x06 || oid != OID_BASIC_CONSTRAINTS {
            continue;
        }
        let Ok((next_tag, next_body, after_next)) = read_der_tlv(rest) else {
            continue;
        };
        let octets = if next_tag == 0x01 {
            match read_der_tlv(after_next) {
                Ok((0x04, body, _)) => body,
                _ => continue,
            }
        } else if next_tag == 0x04 {
            next_body
        } else {
            continue;
        };
        if let Ok((0x30, bc_body, _)) = read_der_tlv(octets)
            && let Ok((0x01, bool_val, _)) = read_der_tlv(bc_body)
        {
            return bool_val.first().copied().unwrap_or(0) != 0;
        }
    }
    false
}

fn extract_san_dns_names(cert: &ParsedPqCert<'_>) -> Result<Option<Vec<String>>, Error> {
    let Some(mut ext_cursor) = cert.extensions_body else {
        return Ok(None);
    };
    while !ext_cursor.is_empty() {
        let (tag, ext_body, next) = read_der_tlv(ext_cursor)?;
        ext_cursor = next;
        if tag != 0x30 {
            continue;
        }
        let (oid_tag, oid, rest) = read_der_tlv(ext_body)?;
        if oid_tag != 0x06 || oid != OID_SUBJECT_ALT_NAME {
            continue;
        }
        let (next_tag, next_body, after_next) = read_der_tlv(rest)?;
        let octets = if next_tag == 0x01 {
            let (val_tag, val_body, _) = read_der_tlv(after_next)?;
            if val_tag != 0x04 {
                return Err(Error::new(
                    Kind::Validation,
                    "host_key_proof_invalid",
                    "malformed SAN extension value",
                ));
            }
            val_body
        } else if next_tag == 0x04 {
            next_body
        } else {
            return Err(Error::new(
                Kind::Validation,
                "host_key_proof_invalid",
                "malformed SAN extension",
            ));
        };
        let (seq_tag, mut names_cursor, trailing) = read_der_tlv(octets)?;
        if seq_tag != 0x30 || !trailing.is_empty() {
            return Err(Error::new(
                Kind::Validation,
                "host_key_proof_invalid",
                "SAN extension must be a DER SEQUENCE",
            ));
        }
        let mut dns = Vec::new();
        while !names_cursor.is_empty() {
            let (name_tag, name_body, rest_names) = read_der_tlv(names_cursor)?;
            names_cursor = rest_names;
            if name_tag == 0x82
                && let Ok(s) = std::str::from_utf8(name_body)
            {
                dns.push(s.to_owned());
            }
        }
        return Ok(Some(dns));
    }
    Ok(None)
}

fn extract_subject_common_names(subject_body: &[u8]) -> Result<Vec<String>, Error> {
    let mut cursor = subject_body;
    let mut cns = Vec::new();
    while !cursor.is_empty() {
        let (set_tag, mut set_body, next_rdn) = read_der_tlv(cursor)?;
        cursor = next_rdn;
        if set_tag != 0x31 {
            continue;
        }
        while !set_body.is_empty() {
            let (atv_tag, atv_body, next_atv) = read_der_tlv(set_body)?;
            set_body = next_atv;
            if atv_tag != 0x30 {
                continue;
            }
            let (oid_tag, oid, after_oid) = read_der_tlv(atv_body)?;
            if oid_tag == 0x06 && oid == OID_COMMON_NAME {
                let (val_tag, val_body, _) = read_der_tlv(after_oid)?;
                if matches!(val_tag, 0x0C | 0x13 | 0x16)
                    && let Ok(s) = std::str::from_utf8(val_body)
                {
                    cns.push(s.to_owned());
                }
            }
        }
    }
    Ok(cns)
}

/// Verifies a leaf X.509 certificate (DER) against a pinned offline pure-PQ Fleet Root CA
/// (`ML-DSA-65` or `ML-DSA-87`, zero ECC) and checks that the leaf's SAN `dNSName` (or CN if no
/// SAN extension is present) matches `expected_host_id`.
pub fn verify_leaf_against_fleet_ca(
    leaf_cert_der: &[u8],
    ca_cert_der: &[u8],
    expected_host_id: &str,
) -> Result<(), Error> {
    let bad = |why: &str| Error::new(Kind::Validation, "fleet_ca_verification_failed", why);
    let expected_host_id = expected_host_id.trim();
    if expected_host_id.is_empty() {
        return Err(bad("expected host_id is empty"));
    }

    let ca = parse_pq_cert(ca_cert_der).map_err(|_| bad("malformed pure-PQ Fleet Root CA"))?;
    if !cert_is_ca(&ca) {
        return Err(bad("Fleet Root CA certificate is missing basicConstraints cA=TRUE"));
    }
    if ca.inner_sig_alg != ca.outer_sig_alg || ca.outer_sig_alg != ca.spki_alg {
        return Err(bad("Fleet Root CA signature algorithm mismatch"));
    }
    ca.spki_alg
        .verify(ca.spki_pk, ca.tbs_tlv, ca.signature)
        .map_err(|_| bad("Fleet Root CA self-signature verification failed"))?;

    let now = now_unix_s() as i64;
    if ca.not_before_unix > ca.not_after_unix || now < ca.not_before_unix || now > ca.not_after_unix
    {
        return Err(bad("Fleet Root CA certificate is not currently valid"));
    }

    let leaf = parse_pq_cert(leaf_cert_der).map_err(|_| bad("malformed pure-PQ leaf cert"))?;
    if cert_is_ca(&leaf) {
        return Err(bad("host leaf certificate must not have basicConstraints cA=TRUE"));
    }
    if leaf.spki_alg != PqDsaAlg::MlDsa65 {
        return Err(bad("host leaf certificate SPKI must be ML-DSA-65"));
    }
    if leaf.inner_sig_alg != leaf.outer_sig_alg || leaf.outer_sig_alg != ca.spki_alg {
        return Err(bad("leaf signature algorithm does not match Fleet Root CA"));
    }
    if leaf.issuer_tlv != ca.subject_tlv {
        return Err(bad("leaf issuer does not match Fleet Root CA subject"));
    }
    if leaf.not_before_unix > leaf.not_after_unix
        || now < leaf.not_before_unix
        || now > leaf.not_after_unix
    {
        return Err(bad("host leaf certificate is not currently valid"));
    }
    ca.spki_alg
        .verify(ca.spki_pk, leaf.tbs_tlv, leaf.signature)
        .map_err(|_| bad("host leaf certificate signature failed Fleet Root CA verification"))?;

    let matches_host = match extract_san_dns_names(&leaf)? {
        Some(dns_names) => dns_names
            .iter()
            .any(|name| name.eq_ignore_ascii_case(expected_host_id)),
        None => extract_subject_common_names(leaf.subject_body)?
            .iter()
            .any(|cn| cn.eq_ignore_ascii_case(expected_host_id)),
    };
    if !matches_host {
        return Err(bad(
            "host leaf certificate SAN/CN does not match advertised host_id",
        ));
    }
    Ok(())
}

/// Extracts the raw 1952-byte FIPS 204 `ML-DSA-65` public key from a DER-encoded X.509 certificate's
/// `SubjectPublicKeyInfo`, strictly requiring RFC 9881 OID `id-ml-dsa-65` (`2.16.840.1.101.3.4.3.18`)
/// with absent parameters.
pub fn extract_mldsa65_spki_public_key(cert_der: &[u8]) -> Result<Vec<u8>, Error> {
    let parsed = parse_pq_cert(cert_der)?;
    if parsed.spki_alg != PqDsaAlg::MlDsa65 {
        return Err(Error::new(
            Kind::Validation,
            "host_key_proof_invalid",
            "TLS leaf certificate key algorithm is not ML-DSA-65 (OID 2.16.840.1.101.3.4.3.18)",
        ));
    }
    Ok(parsed.spki_pk.to_vec())
}

/// Hub-scoped local host identity pin store, rental-to-host binding store, optional allowlist, and
/// optional offline pure-PQ Fleet Root CA verifier under `~/.cozy/keys/volumes/`.
pub struct HostPinStore {
    pins_path: PathBuf,
    rental_hosts_path: PathBuf,
    allowlist_path: PathBuf,
    fleet_ca_der_path: PathBuf,
    fleet_ca_pem_path: PathBuf,
}

impl HostPinStore {
    pub fn open(home: &Home) -> Self {
        let dir = home.volumes_dir();
        Self {
            pins_path: dir.join(HOST_PINS_FILENAME),
            rental_hosts_path: dir.join(RENTAL_HOSTS_FILENAME),
            allowlist_path: dir.join(HOST_ALLOWLIST_FILENAME),
            fleet_ca_der_path: dir.join(FLEET_ROOT_CA_DER_FILENAME),
            fleet_ca_pem_path: dir.join(FLEET_ROOT_CA_PEM_FILENAME),
        }
    }

    /// Authorizes `(hub_origin, host_id)` -> `fingerprint_sha256` before sealing a volume key:
    /// 1. If `expected_rental_host_id` is set and differs from `host_id` (a silent `host_id`
    ///    change on `wake`), refuses with `host_identity_unpinned` unless explicitly approved in
    ///    `trusted_host_fingerprints`.
    /// 2. Enforces optional `host-allowlist.json` (`hubs[hub][host_id]` or `hosts[host_id]`).
    /// 3. Enforces existing `(hub_origin, host_id)` pin in `host-pins.json` (`host_identity_key_changed`).
    /// 4. For a never-before-seen `(hub_origin, host_id)`:
    ///    - Authorized automatically if `leaf_cert_der` verifies against a configured pure-PQ
    ///      Fleet Root CA (`ML-DSA-65` / `ML-DSA-87`) with SAN/CN matching `host_id`.
    ///    - Authorized automatically if listed in `host-allowlist.json`.
    ///    - Authorized if explicitly approved in `trusted_host_fingerprints`.
    ///    - Authorized via TOFU ONLY when `!existing_volume_key` (first use of a brand-new key).
    ///    - Otherwise (`existing_volume_key == true`), **FAILS CLOSED** with structured error
    ///      `host_identity_unpinned` carrying `{ host_id, key_proof_endpoint, identity_fingerprint_sha256 }`.
    #[allow(clippy::too_many_arguments)]
    pub fn authorize_host(
        &self,
        hub_origin: &str,
        host_id: &str,
        key_proof_endpoint: &str,
        fingerprint_sha256: &str,
        leaf_cert_der: Option<&[u8]>,
        existing_volume_key: bool,
        expected_rental_host_id: Option<&str>,
        trusted_host_fingerprints: &BTreeMap<String, String>,
    ) -> Result<(), Error> {
        let hub = hub_origin.trim();
        let host_id = host_id.trim();
        let fp = fingerprint_sha256.trim().to_ascii_lowercase();
        if hub.is_empty()
            || host_id.is_empty()
            || fp.len() != 64
            || !fp.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(Error::new(
                Kind::Validation,
                "host_key_proof_invalid",
                "invalid hub_origin, host_id, or identity fingerprint for host pin verification",
            ));
        }

        let explicit_trust = match trusted_host_fingerprints.get(host_id) {
            Some(approved_fp) => {
                let approved = approved_fp.trim();
                if !approved.eq_ignore_ascii_case(&fp) {
                    return Err(Error::new(
                        Kind::Conflict,
                        "host_identity_key_changed",
                        format!(
                            "Refused to seal volume key: host '{host_id}' presented ML-DSA-65 identity fingerprint '{fp}', which does not match approved '{approved}'"
                        ),
                    ));
                }
                true
            }
            None => false,
        };

        // 1. Rental-to-host local binding: refuse silent host_id change during wake unless explicitly approved.
        if let Some(prev_host) = expected_rental_host_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && prev_host != host_id
            && !explicit_trust
        {
            return Err(Error::new(
                Kind::Conflict,
                "host_identity_unpinned",
                format!(
                    "Refused to wake encrypted volume on different host '{host_id}' (previously bound to '{prev_host}'; endpoint {key_proof_endpoint}, fingerprint {fp})."
                ),
            )
            .with_metadata(Some(serde_json::json!({
                "host_id": host_id,
                "previous_host_id": prev_host,
                "key_proof_endpoint": key_proof_endpoint,
                "identity_fingerprint_sha256": fp,
            })))
            .remedy(format!(
                "Verify the host change out of band, then re-run with `--trust-volume-host {host_id}={fp}`."
            )));
        }

        // 2. Optional allowlist anchor check (`host-allowlist.json`), scoped by hub first then global.
        let allowlist = self.load_allowlist()?;
        let mut allowlisted = false;
        if let Some(ref al) = allowlist {
            let entry = al
                .hubs
                .get(hub)
                .and_then(|m| m.get(host_id))
                .or_else(|| al.hosts.get(host_id));
            match entry {
                Some(allowed) => {
                    if !allowed
                        .iter()
                        .any(|candidate| candidate.trim().eq_ignore_ascii_case(&fp))
                    {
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
                    allowlisted = true;
                }
                None if al.require_listed => {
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

        // 3. Local hub-scoped pin check (`host-pins.json`).
        let mut store = self.load_pins()?;
        if let Some(pinned) = store.hubs.get(hub).and_then(|m| m.get(host_id)) {
            if !pinned.eq_ignore_ascii_case(&fp) {
                return Err(Error::new(
                    Kind::Conflict,
                    "host_identity_key_changed",
                    format!(
                        "SECURITY ERROR: host '{host_id}' on {hub} ML-DSA-65 identity key changed (pinned '{pinned}', observed '{fp}'). Refusing to seal volume key to prevent key substitution."
                    ),
                )
                .remedy(format!(
                    "Do not proceed unless the host was intentionally re-keyed. Inspect and remove the old pin in {} only after verifying the new host fingerprint out of band.",
                    self.pins_path.display()
                )));
            }
            return Ok(());
        }

        // 4. Optional offline pure-PQ Fleet Root CA verification (`ML-DSA-65` / `ML-DSA-87`).
        let fleet_ca_verified = match leaf_cert_der {
            Some(leaf_der) if !leaf_der.is_empty() => {
                let cas = self.load_fleet_root_cas(allowlist.as_ref())?;
                cas.iter()
                    .any(|ca_der| verify_leaf_against_fleet_ca(leaf_der, ca_der, host_id).is_ok())
            }
            _ => false,
        };

        // 5. Never-before-seen `(hub_origin, host_id)`: fail closed for EXISTING volume keys
        //    unless verified by Fleet Root CA, allowlist, or explicit user approval.
        if existing_volume_key && !fleet_ca_verified && !allowlisted && !explicit_trust {
            return Err(Error::new(
                Kind::Conflict,
                "host_identity_unpinned",
                format!(
                    "Refused to seal existing encrypted volume key to unpinned host '{host_id}' ({key_proof_endpoint}, fingerprint {fp})."
                ),
            )
            .with_metadata(Some(serde_json::json!({
                "host_id": host_id,
                "key_proof_endpoint": key_proof_endpoint,
                "identity_fingerprint_sha256": fp,
            })))
            .remedy(format!(
                "Verify this host's identity out of band, then re-run with `--trust-volume-host {host_id}={fp}`."
            )));
        }

        store.version = HOST_PINS_FILE_VERSION;
        store
            .hubs
            .entry(hub.to_owned())
            .or_default()
            .insert(host_id.to_owned(), fp);
        self.save_pins(&store)
    }

    /// Returns the currently pinned `ML-DSA-65` identity fingerprint for `(hub_origin, host_id)`, if any.
    pub fn pinned(&self, hub_origin: &str, host_id: &str) -> Result<Option<String>, Error> {
        let store = self.load_pins()?;
        Ok(store
            .hubs
            .get(hub_origin.trim())
            .and_then(|m| m.get(host_id.trim()))
            .cloned())
    }

    /// Persists the verified `(hub_origin, rental_id) -> host_id` binding so subsequent `wake`
    /// operations detect and block silent `host_id` substitution.
    pub fn record_rental_host(
        &self,
        hub_origin: &str,
        rental_id: &str,
        host_id: &str,
    ) -> Result<(), Error> {
        let hub = hub_origin.trim();
        let rental_id = rental_id.trim();
        let host_id = host_id.trim();
        if hub.is_empty() || rental_id.is_empty() || host_id.is_empty() {
            return Ok(());
        }
        let mut store = self.load_rental_hosts()?;
        store.version = RENTAL_HOSTS_FILE_VERSION;
        store
            .hubs
            .entry(hub.to_owned())
            .or_default()
            .insert(rental_id.to_owned(), host_id.to_owned());
        self.save_rental_hosts(&store)
    }

    /// Returns the locally recorded verified `host_id` for `(hub_origin, rental_id)`, if any.
    pub fn rental_host(&self, hub_origin: &str, rental_id: &str) -> Result<Option<String>, Error> {
        let store = self.load_rental_hosts()?;
        Ok(store
            .hubs
            .get(hub_origin.trim())
            .and_then(|m| m.get(rental_id.trim()))
            .cloned())
    }

    fn load_fleet_root_cas(
        &self,
        allowlist: Option<&StoredHostAllowlist>,
    ) -> Result<Vec<Vec<u8>>, Error> {
        let mut cas = Vec::new();
        match std::fs::read(&self.fleet_ca_der_path) {
            Ok(der) if !der.is_empty() => cas.push(der),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(Error::new(
                    Kind::Internal,
                    "fleet_ca_unreadable",
                    format!("cannot read {}: {e}", self.fleet_ca_der_path.display()),
                ));
            }
        }
        match std::fs::read_to_string(&self.fleet_ca_pem_path) {
            Ok(pem) => {
                cas.extend(decode_pem_certificates(&pem).map_err(|why| {
                    Error::new(
                        Kind::Validation,
                        "fleet_ca_corrupt",
                        format!("cannot parse {}: {why}", self.fleet_ca_pem_path.display()),
                    )
                })?);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(Error::new(
                    Kind::Internal,
                    "fleet_ca_unreadable",
                    format!("cannot read {}: {e}", self.fleet_ca_pem_path.display()),
                ));
            }
        }
        if let Some(al) = allowlist {
            for b64 in al
                .fleet_root_ca_b64
                .iter()
                .chain(al.fleet_root_cas_b64.iter())
            {
                let trimmed = b64.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let der = STANDARD.decode(trimmed).map_err(|_| {
                    Error::new(
                        Kind::Validation,
                        "fleet_ca_corrupt",
                        format!(
                            "malformed base64 Fleet Root CA in {}",
                            self.allowlist_path.display()
                        ),
                    )
                })?;
                cas.push(der);
            }
        }
        Ok(cas)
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
                hubs: BTreeMap::new(),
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

    fn load_rental_hosts(&self) -> Result<StoredRentalHosts, Error> {
        match std::fs::read(&self.rental_hosts_path) {
            Ok(raw) => serde_json::from_slice(&raw).map_err(|e| {
                Error::new(
                    Kind::Validation,
                    "rental_hosts_corrupt",
                    format!(
                        "cannot parse rental host store {}: {e}",
                        self.rental_hosts_path.display()
                    ),
                )
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(StoredRentalHosts {
                version: RENTAL_HOSTS_FILE_VERSION,
                hubs: BTreeMap::new(),
            }),
            Err(e) => Err(Error::new(
                Kind::Internal,
                "rental_hosts_unreadable",
                format!(
                    "cannot read rental host store {}: {e}",
                    self.rental_hosts_path.display()
                ),
            )),
        }
    }

    fn save_rental_hosts(&self, store: &StoredRentalHosts) -> Result<(), Error> {
        if let Some(dir) = self.rental_hosts_path.parent() {
            durable::private_dir(dir).map_err(|e| {
                Error::new(
                    Kind::Internal,
                    "rental_hosts_write",
                    format!("cannot create {}: {e}", dir.display()),
                )
            })?;
        }
        let bytes = serde_json::to_vec_pretty(store).map_err(|e| {
            Error::new(
                Kind::Internal,
                "rental_hosts_write",
                format!("cannot serialize rental host store: {e}"),
            )
        })?;
        durable::replace(&self.rental_hosts_path, &bytes, 0o600).map_err(|e| {
            Error::new(
                Kind::Internal,
                "rental_hosts_write",
                format!(
                    "cannot write rental host store {}: {e}",
                    self.rental_hosts_path.display()
                ),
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

fn decode_pem_certificates(pem: &str) -> Result<Vec<Vec<u8>>, String> {
    let mut certs = Vec::new();
    let mut current: Option<String> = None;
    for line in pem.lines() {
        let trimmed = line.trim();
        if trimmed == "-----BEGIN CERTIFICATE-----" {
            current = Some(String::new());
        } else if trimmed == "-----END CERTIFICATE-----" {
            let b64 = current
                .take()
                .ok_or_else(|| "unexpected END CERTIFICATE marker".to_owned())?;
            let der = STANDARD
                .decode(&b64)
                .map_err(|_| "malformed base64 in PEM certificate".to_owned())?;
            certs.push(der);
        } else if let Some(ref mut buf) = current {
            buf.push_str(trimmed);
        }
    }
    if current.is_some() {
        return Err("unterminated PEM certificate block".to_owned());
    }
    Ok(certs)
}

/// Generates a fresh 32-byte CSPRNG challenge for `POST /v1/host/key-proof`.
pub fn generate_key_proof_challenge() -> Result<[u8; KEY_PROOF_CHALLENGE_BYTES], Error> {
    let mut challenge = [0u8; KEY_PROOF_CHALLENGE_BYTES];
    fill_random(&mut challenge)?;
    Ok(challenge)
}

/// Ephemeral FIPS 203 `ML-KEM-1024` decapsulation keypair capable of minting single-use
/// `seal_nonce`s and unsealing `v1` envelopes produced by [`seal_volume_key`] (used in
/// cross-crate end-to-end tests).
pub struct HostSealingKeypair {
    dk: DecapsulationKey,
    pk: Vec<u8>,
    kem_key_id: String,
    kem_key_id_hash: [u8; KEM_KEY_ID_HASH_BYTES],
    pending_nonces: Mutex<HashMap<[u8; SEAL_NONCE_BYTES], (String, Instant)>>,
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
            pending_nonces: Mutex::new(HashMap::new()),
        })
    }

    pub fn kem_public_key(&self) -> &[u8] {
        &self.pk
    }

    pub fn kem_key_id(&self) -> &str {
        &self.kem_key_id
    }

    /// Mints a fresh single-use 32-byte `seal_nonce` valid for `SEAL_NONCE_TTL_SECS`.
    pub fn mint_seal_nonce(&self) -> Result<[u8; SEAL_NONCE_BYTES], Error> {
        self.mint_seal_nonce_with_ttl(Duration::from_secs(SEAL_NONCE_TTL_SECS))
    }

    /// Mints a fresh single-use 32-byte `seal_nonce` with a custom TTL (for expiry tests).
    pub fn mint_seal_nonce_with_ttl(
        &self,
        ttl: Duration,
    ) -> Result<[u8; SEAL_NONCE_BYTES], Error> {
        let mut nonce = [0u8; SEAL_NONCE_BYTES];
        fill_random(&mut nonce)?;
        let now = Instant::now();
        let expires_at = now.checked_add(ttl).unwrap_or(now);
        let mut pending = self.pending_nonces.lock().unwrap();
        pending.retain(|_, (_, exp)| *exp > now);
        if pending.len() >= MAX_PENDING_SEAL_NONCES
            && let Some(oldest) = pending
                .iter()
                .min_by_key(|(_, (_, exp))| *exp)
                .map(|(k, _)| *k)
        {
            pending.remove(&oldest);
        }
        pending.insert(nonce, (self.kem_key_id.clone(), expires_at));
        Ok(nonce)
    }

    /// Atomically burns the single-use `seal_nonce`, decapsulates, and opens a `v1` sealed volume
    /// key envelope, verifying AAD `(scoped_volume_id, host_id, kem_key_id, seal_nonce, creator_public_key)`.
    pub fn unseal_volume_key(
        &self,
        sealed_b64: &str,
        scoped_volume_id: &str,
        host_id: &str,
        creator_public_key: &str,
    ) -> Result<Zeroizing<[u8; VOLUME_KEY_BYTES]>, Error> {
        let bad = |msg: &str| Error::new(Kind::Validation, "volume_key_unseal_failed", msg);
        let creator_pk = validate_creator_public_key_b64url(creator_public_key)?;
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
        let mut seal_nonce = [0u8; SEAL_NONCE_BYTES];
        seal_nonce.copy_from_slice(&raw[24..56]);

        // Atomically burn the single-use server nonce before decapsulation.
        let now = Instant::now();
        {
            let mut pending = self.pending_nonces.lock().unwrap();
            let Some((expected_kem_id, expires_at)) = pending.remove(&seal_nonce) else {
                return Err(bad("unknown or already-used seal_nonce"));
            };
            if now > expires_at {
                return Err(bad("seal_nonce expired"));
            }
            if expected_kem_id != self.kem_key_id {
                return Err(bad("seal_nonce kem_key_id mismatch"));
            }
        }

        let kem_ct = &raw[56..56 + ML_KEM_1024_CIPHERTEXT_BYTES];
        let nonce_off = 56 + ML_KEM_1024_CIPHERTEXT_BYTES;
        let mut nonce = [0u8; AES_GCM_NONCE_BYTES];
        nonce.copy_from_slice(&raw[nonce_off..nonce_off + AES_GCM_NONCE_BYTES]);
        let ct_and_tag = &raw[nonce_off + AES_GCM_NONCE_BYTES..];

        let ss = self
            .dk
            .decapsulate(Ciphertext::from(kem_ct))
            .map_err(|_| bad("ML-KEM-1024 decapsulation failed"))?;
        let aad = build_seal_aad(
            scoped_volume_id,
            host_id,
            &self.kem_key_id,
            &seal_nonce,
            &creator_pk,
        );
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
    let (tag, _, body, rest) = read_der_tlv_with_raw(input)?;
    Ok((tag, body, rest))
}

fn read_der_tlv_with_raw(input: &[u8]) -> Result<(u8, &[u8], &[u8], &[u8]), Error> {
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
    Ok((tag, &input[..end], &input[header_len..end], &input[end..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_lc_rs::signature::{KeyPair as _, ML_DSA_65_SIGNING, ML_DSA_87_SIGNING, PqdsaKeyPair};

    fn test_creator_pk() -> String {
        let kp = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        URL_SAFE_NO_PAD.encode(kp.public_key().as_ref())
    }

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let len = content.len();
        let mut out = Vec::with_capacity(6 + len);
        out.push(tag);
        if len < 128 {
            out.push(len as u8);
        } else {
            let be = len.to_be_bytes();
            let first = be.iter().position(|&b| b != 0).unwrap_or(be.len() - 1);
            let lb = &be[first..];
            out.push(0x80 | lb.len() as u8);
            out.extend_from_slice(lb);
        }
        out.extend_from_slice(content);
        out
    }

    fn der_seq(parts: &[&[u8]]) -> Vec<u8> {
        let mut body = Vec::new();
        for p in parts {
            body.extend_from_slice(p);
        }
        der_tlv(0x30, &body)
    }

    fn der_oid(oid: &[u8]) -> Vec<u8> {
        der_tlv(0x06, oid)
    }

    fn der_bit_string(data: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(1 + data.len());
        body.push(0);
        body.extend_from_slice(data);
        der_tlv(0x03, &body)
    }

    fn der_ext(oid: &[u8], critical: bool, value: &[u8]) -> Vec<u8> {
        let o = der_oid(oid);
        let v = der_tlv(0x04, value);
        if critical {
            der_seq(&[&o, &der_tlv(0x01, &[0xFF]), &v])
        } else {
            der_seq(&[&o, &v])
        }
    }

    /// Mints a pure post-quantum (`ML-DSA-65` or `ML-DSA-87`, zero ECC) Fleet Root CA cert +
    /// CA-signed `ML-DSA-65` host leaf cert carrying `san_host_id` as DNS SAN (or CN if `use_san` is false).
    fn mint_pq_fleet_ca_and_leaf(
        ca_alg: PqDsaAlg,
        leaf_host_id: &str,
        use_san: bool,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let (ca_kp, ca_oid) = match ca_alg {
            PqDsaAlg::MlDsa65 => (
                PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap(),
                OID_ML_DSA_65,
            ),
            PqDsaAlg::MlDsa87 => (
                PqdsaKeyPair::generate(&ML_DSA_87_SIGNING).unwrap(),
                OID_ML_DSA_87,
            ),
        };
        let ca_alg_id = der_seq(&[&der_oid(ca_oid)]);
        let leaf_alg_id = der_seq(&[&der_oid(OID_ML_DSA_65)]);
        let version = der_tlv(0xA0, &der_tlv(0x02, &[2]));
        let validity = der_seq(&[
            &der_tlv(0x18, b"20250101000000Z"),
            &der_tlv(0x18, b"99991231235959Z"),
        ]);

        let ca_name = der_seq(&[&der_tlv(
            0x31,
            &der_seq(&[&der_oid(OID_COMMON_NAME), &der_tlv(0x0C, b"Cozy PQ Fleet Root")]),
        )]);
        let ca_spki = der_seq(&[&ca_alg_id, &der_bit_string(ca_kp.public_key().as_ref())]);
        let ca_bc = der_ext(
            OID_BASIC_CONSTRAINTS,
            true,
            &der_seq(&[&der_tlv(0x01, &[0xFF])]),
        );
        let ca_exts = der_tlv(0xA3, &der_seq(&[&ca_bc]));
        let ca_tbs = der_seq(&[
            &version,
            &der_tlv(0x02, &[1]),
            &ca_alg_id,
            &ca_name,
            &validity,
            &ca_name,
            &ca_spki,
            &ca_exts,
        ]);
        let mut ca_sig = vec![0u8; ca_alg.expected_sig_len()];
        let n = ca_kp.sign(&ca_tbs, &mut ca_sig).unwrap();
        ca_sig.truncate(n);
        let ca_der = der_seq(&[&ca_tbs, &ca_alg_id, &der_bit_string(&ca_sig)]);

        let leaf_kp = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        let leaf_pk = leaf_kp.public_key().as_ref().to_vec();
        let leaf_subject = der_seq(&[&der_tlv(
            0x31,
            &der_seq(&[
                &der_oid(OID_COMMON_NAME),
                &der_tlv(0x0C, leaf_host_id.as_bytes()),
            ]),
        )]);
        let leaf_spki = der_seq(&[&leaf_alg_id, &der_bit_string(&leaf_pk)]);
        let leaf_bc = der_ext(OID_BASIC_CONSTRAINTS, true, &der_seq(&[]));
        let leaf_exts = if use_san {
            let san = der_ext(
                OID_SUBJECT_ALT_NAME,
                false,
                &der_seq(&[&der_tlv(0x82, leaf_host_id.as_bytes())]),
            );
            der_tlv(0xA3, &der_seq(&[&leaf_bc, &san]))
        } else {
            der_tlv(0xA3, &der_seq(&[&leaf_bc]))
        };
        let leaf_tbs = der_seq(&[
            &version,
            &der_tlv(0x02, &[2]),
            &ca_alg_id,
            &ca_name,
            &validity,
            &leaf_subject,
            &leaf_spki,
            &leaf_exts,
        ]);
        let mut leaf_sig = vec![0u8; ca_alg.expected_sig_len()];
        let n = ca_kp.sign(&leaf_tbs, &mut leaf_sig).unwrap();
        leaf_sig.truncate(n);
        let leaf_der = der_seq(&[&leaf_tbs, &ca_alg_id, &der_bit_string(&leaf_sig)]);

        (ca_der, leaf_der, leaf_pk)
    }

    #[test]
    fn normalize_volume_region_fails_closed_on_invalid_inputs() {
        assert_eq!(normalize_volume_region(None).unwrap(), "default");
        assert_eq!(normalize_volume_region(Some("US-EAST")).unwrap(), "us-east");
        assert_eq!(
            normalize_volume_region(Some("  eu_west-1  ")).unwrap(),
            "eu_west-1"
        );
        assert_eq!(
            normalize_volume_region(Some(&"a".repeat(63))).unwrap(),
            "a".repeat(63)
        );

        for bad in [
            "",
            "   ",
            "../etc",
            "us/east",
            "us\\east",
            "us east",
            "us\neast",
            "us\0east",
            "-leading-dash",
            "_leading_underscore",
            "a.b",
            &"a".repeat(64),
        ] {
            let err = normalize_volume_region(Some(bad)).unwrap_err();
            assert_eq!(err.kind, Kind::Validation, "input {bad:?} must fail Validation");
            assert_eq!(
                err.code, "volume_region_invalid",
                "input {bad:?} must return volume_region_invalid"
            );
        }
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
            hub.account_volume_key(&home, "acct-alice", "us-east").unwrap(),
            hub.account_volume_key(&home, "acct-bob", "us-east").unwrap()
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
            let mode = std::fs::metadata(
                hub.account_volume_key(&home, "acct-alice", "us-east")
                    .unwrap(),
            )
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

        assert!(needs_loss_acknowledgement(
            &hub,
            &home,
            "acct-alice",
            Some("default")
        ));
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
        assert!(
            !hub.account_volume_key(&home, "acct-alice", "default")
                .unwrap()
                .exists()
        );

        let key_a = VolumeKey::load_or_create_for_account(
            &hub,
            &home,
            "acct-alice",
            Some("default"),
            true,
        )
        .unwrap();
        assert!(!needs_loss_acknowledgement(
            &hub,
            &home,
            "acct-alice",
            Some("default")
        ));
        assert!(!needs_loss_acknowledgement(
            &hub,
            &home,
            "acct-alice",
            Some("eu-west")
        ));
        let key_a_eu = VolumeKey::load_or_create_for_account(
            &hub,
            &home,
            "acct-alice",
            Some("eu-west"),
            false,
        )
        .unwrap();
        assert_ne!(key_a.volume_id, key_a_eu.volume_id);

        assert!(needs_loss_acknowledgement(
            &hub,
            &home,
            "acct-bob",
            Some("default")
        ));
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
    fn mlkem1024_seal_unseal_single_use_nonce_expiry_and_creator_pk_aad() {
        let host = HostSealingKeypair::generate().unwrap();
        let vol_key = [0x5Au8; VOLUME_KEY_BYTES];
        let scoped_vol = scope_volume_id("acct-alice", "vol-0123456789abcdef").unwrap();
        let creator_pk = test_creator_pk();
        let attacker_pk = test_creator_pk();

        // 1. Valid seal + unseal roundtrip succeeds once.
        let nonce = host.mint_seal_nonce().unwrap();
        let sealed = seal_volume_key(
            &vol_key,
            host.kem_public_key(),
            &scoped_vol,
            "host-01",
            host.kem_key_id(),
            &nonce,
            &creator_pk,
        )
        .unwrap();
        assert_eq!(
            STANDARD.decode(&sealed).unwrap().len(),
            SEALED_ENVELOPE_BYTES
        );
        let opened = host
            .unseal_volume_key(&sealed, &scoped_vol, "host-01", &creator_pk)
            .unwrap();
        assert_eq!(&*opened, &vol_key);

        // 2. Replay of the previously unsealed blob MUST FAIL!
        assert!(
            host.unseal_volume_key(&sealed, &scoped_vol, "host-01", &creator_pk)
                .is_err(),
            "replayed sealed volume key envelope must be rejected"
        );

        // 3. Expired seal_nonce MUST FAIL!
        let expired_nonce = host.mint_seal_nonce_with_ttl(Duration::ZERO).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let expired_sealed = seal_volume_key(
            &vol_key,
            host.kem_public_key(),
            &scoped_vol,
            "host-01",
            host.kem_key_id(),
            &expired_nonce,
            &creator_pk,
        )
        .unwrap();
        assert!(
            host.unseal_volume_key(&expired_sealed, &scoped_vol, "host-01", &creator_pk)
                .is_err(),
            "expired seal_nonce must be rejected"
        );

        // 4. Mismatched creator_public_key MUST FAIL AES-GCM unseal!
        let nonce_pk = host.mint_seal_nonce().unwrap();
        let sealed_pk = seal_volume_key(
            &vol_key,
            host.kem_public_key(),
            &scoped_vol,
            "host-01",
            host.kem_key_id(),
            &nonce_pk,
            &creator_pk,
        )
        .unwrap();
        assert!(
            host.unseal_volume_key(&sealed_pk, &scoped_vol, "host-01", &attacker_pk)
                .is_err(),
            "mismatched creator_public_key must fail AES-GCM authentication"
        );

        // 5. Wrong scoped_volume_id / host_id / flipped bit fail AEAD auth.
        let nonce_aad = host.mint_seal_nonce().unwrap();
        let sealed_aad = seal_volume_key(
            &vol_key,
            host.kem_public_key(),
            &scoped_vol,
            "host-01",
            host.kem_key_id(),
            &nonce_aad,
            &creator_pk,
        )
        .unwrap();
        assert!(
            host.unseal_volume_key(&sealed_aad, "vol-other", "host-01", &creator_pk)
                .is_err()
        );
    }

    #[test]
    fn key_proof_message_length_prefixes_prevent_field_boundary_ambiguity() {
        let ch = [0x11u8; KEY_PROOF_CHALLENGE_BYTES];
        let sn = [0x22u8; SEAL_NONCE_BYTES];
        let a = build_key_proof_message("ab", "cd", b"ef", &ch, &sn);
        let b = build_key_proof_message("a", "bcd", b"ef", &ch, &sn);
        assert_ne!(a, b);
    }

    #[test]
    fn host_pin_store_hub_scoping_fail_closed_existing_key_and_pq_fleet_ca() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::under(dir.path());
        home.open().unwrap();
        let pins = HostPinStore::open(&home);

        let hub_a = "https://hub-a.example.test";
        let hub_b = "https://hub-b.example.test";
        let fp_1 = "11".repeat(32);
        let fp_2 = "22".repeat(32);
        let fp_evil = "ee".repeat(32);
        let empty_trust = BTreeMap::new();

        // 1. First-use brand-new key (`existing_volume_key = false`) TOFU-pins (hub_a, host-01).
        pins.authorize_host(
            hub_a,
            "host-01",
            "https://198.51.100.1:8444/v1/host/key-proof",
            &fp_1,
            None,
            false,
            None,
            &empty_trust,
        )
        .unwrap();
        assert_eq!(pins.pinned(hub_a, "host-01").unwrap().as_deref(), Some(fp_1.as_str()));

        // 2. Hub scoping: hub_b using "host-01" with fp_2 does NOT collide with hub_a!
        pins.authorize_host(
            hub_b,
            "host-01",
            "https://198.51.100.2:8444/v1/host/key-proof",
            &fp_2,
            None,
            false,
            None,
            &empty_trust,
        )
        .unwrap();
        assert_eq!(pins.pinned(hub_a, "host-01").unwrap().as_deref(), Some(fp_1.as_str()));
        assert_eq!(pins.pinned(hub_b, "host-01").unwrap().as_deref(), Some(fp_2.as_str()));

        // 3. Compromised Hub returns brand-new host_id "host-evil-99" for an EXISTING volume key ->
        //    MUST FAIL CLOSED with `host_identity_unpinned` and structured metadata!
        let err = pins
            .authorize_host(
                hub_a,
                "host-evil-99",
                "https://evil.example.test/v1/host/key-proof",
                &fp_evil,
                None,
                true,
                None,
                &empty_trust,
            )
            .unwrap_err();
        assert_eq!(err.code, "host_identity_unpinned");
        let meta = err.metadata.as_ref().expect("structured error metadata");
        assert_eq!(meta["host_id"], "host-evil-99");
        assert_eq!(
            meta["key_proof_endpoint"],
            "https://evil.example.test/v1/host/key-proof"
        );
        assert_eq!(meta["identity_fingerprint_sha256"], fp_evil);

        // 4. Explicit approval allows pinning that exact (host_id, fingerprint).
        let approved = BTreeMap::from([("host-evil-99".to_owned(), fp_evil.clone())]);
        pins.authorize_host(
            hub_a,
            "host-evil-99",
            "https://evil.example.test/v1/host/key-proof",
            &fp_evil,
            None,
            true,
            None,
            &approved,
        )
        .unwrap();

        // 5. Rental-to-host binding blocks silent host_id change on wake even if target host is pinned!
        pins.record_rental_host(hub_a, "pr-1", "host-01").unwrap();
        assert_eq!(
            pins.rental_host(hub_a, "pr-1").unwrap().as_deref(),
            Some("host-01")
        );
        let wake_swap_err = pins
            .authorize_host(
                hub_a,
                "host-evil-99",
                "https://evil.example.test/v1/host/key-proof",
                &fp_evil,
                None,
                true,
                Some("host-01"),
                &empty_trust,
            )
            .unwrap_err();
        assert_eq!(wake_swap_err.code, "host_identity_unpinned");

        // 6. Pure-PQ Fleet Root CA (`ML-DSA-65` and `ML-DSA-87`, zero ECC) authorizes a fresh host
        //    for an EXISTING volume key without prompting when leaf SAN/CN matches host_id!
        for (alg, host_id, use_san) in [
            (PqDsaAlg::MlDsa65, "host-fleet-65", true),
            (PqDsaAlg::MlDsa87, "host-fleet-87", false),
        ] {
            let (ca_der, leaf_der, leaf_pk) = mint_pq_fleet_ca_and_leaf(alg, host_id, use_san);
            let leaf_fp = identity_fingerprint_sha256(&leaf_pk);
            std::fs::write(home.volumes_dir().join(FLEET_ROOT_CA_DER_FILENAME), &ca_der).unwrap();

            // Wrong host_id (SAN/CN mismatch) MUST fail closed!
            assert_eq!(
                pins.authorize_host(
                    hub_a,
                    "host-wrong-name",
                    "https://fleet.example.test/v1/host/key-proof",
                    &leaf_fp,
                    Some(&leaf_der),
                    true,
                    None,
                    &empty_trust,
                )
                .unwrap_err()
                .code,
                "host_identity_unpinned"
            );

            // Matching host_id is authorized cryptographically without prompting!
            pins.authorize_host(
                hub_a,
                host_id,
                "https://fleet.example.test/v1/host/key-proof",
                &leaf_fp,
                Some(&leaf_der),
                true,
                None,
                &empty_trust,
            )
            .unwrap();
        }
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

    #[test]
    fn parse_x509_time_rejects_multibyte_utf8_and_signed_digits_without_panicking() {
        // Malformed multi-byte UTF-8 UTCTime (13 bytes, non-char-boundary at index 2): MUST NOT panic!
        assert!(parse_x509_time(0x17, b"2\xc3\xa9234567890Z").is_err());
        assert!(parse_x509_time(0x18, b"202\xc3\xa9010100000Z").is_err());
        // Signed digits MUST be rejected even though Rust's `str::parse::<i64>` accepts leading +/-.
        assert!(parse_x509_time(0x17, b"-12345678901Z").is_err());
        assert!(parse_x509_time(0x17, b"+12345678901Z").is_err());
        assert!(parse_x509_time(0x18, b"-0260101000000Z").is_err());
        assert!(parse_x509_time(0x18, b"2026+101000000Z").is_err());
        // Valid UTCTime & GeneralizedTime still succeed.
        assert!(parse_x509_time(0x17, b"261229000000Z").is_ok());
        assert!(parse_x509_time(0x18, b"20261229000000Z").is_ok());
    }

    #[test]
    fn verify_leaf_against_fleet_ca_rejects_ca_true_leaf_cert() {
        let ca_kp = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        let alg_id = der_seq(&[&der_oid(OID_ML_DSA_65)]);
        let version = der_tlv(0xA0, &der_tlv(0x02, &[2]));
        let validity = der_seq(&[
            &der_tlv(0x18, b"20250101000000Z"),
            &der_tlv(0x18, b"99991231235959Z"),
        ]);
        let ca_name = der_seq(&[&der_tlv(
            0x31,
            &der_seq(&[&der_oid(OID_COMMON_NAME), &der_tlv(0x0C, b"Cozy PQ Fleet Root")]),
        )]);
        let ca_spki = der_seq(&[&alg_id, &der_bit_string(ca_kp.public_key().as_ref())]);
        let ca_bc = der_ext(
            OID_BASIC_CONSTRAINTS,
            true,
            &der_seq(&[&der_tlv(0x01, &[0xFF])]),
        );
        let ca_exts = der_tlv(0xA3, &der_seq(&[&ca_bc]));
        let ca_tbs = der_seq(&[
            &version,
            &der_tlv(0x02, &[1]),
            &alg_id,
            &ca_name,
            &validity,
            &ca_name,
            &ca_spki,
            &ca_exts,
        ]);
        let mut ca_sig = vec![0u8; ML_DSA_65_SIGNATURE_BYTES];
        let n = ca_kp.sign(&ca_tbs, &mut ca_sig).unwrap();
        ca_sig.truncate(n);
        let ca_der = der_seq(&[&ca_tbs, &alg_id, &der_bit_string(&ca_sig)]);

        // Leaf cert signed by Fleet Root CA with matching SAN, but illegally carrying cA=TRUE!
        let leaf_kp = PqdsaKeyPair::generate(&ML_DSA_65_SIGNING).unwrap();
        let leaf_subject = der_seq(&[&der_tlv(
            0x31,
            &der_seq(&[&der_oid(OID_COMMON_NAME), &der_tlv(0x0C, b"host-subca")]),
        )]);
        let leaf_spki = der_seq(&[&alg_id, &der_bit_string(leaf_kp.public_key().as_ref())]);
        let san = der_ext(
            OID_SUBJECT_ALT_NAME,
            false,
            &der_seq(&[&der_tlv(0x82, b"host-subca")]),
        );
        let leaf_exts = der_tlv(0xA3, &der_seq(&[&ca_bc, &san]));
        let leaf_tbs = der_seq(&[
            &version,
            &der_tlv(0x02, &[2]),
            &alg_id,
            &ca_name,
            &validity,
            &leaf_subject,
            &leaf_spki,
            &leaf_exts,
        ]);
        let mut leaf_sig = vec![0u8; ML_DSA_65_SIGNATURE_BYTES];
        let n = ca_kp.sign(&leaf_tbs, &mut leaf_sig).unwrap();
        leaf_sig.truncate(n);
        let leaf_der = der_seq(&[&leaf_tbs, &alg_id, &der_bit_string(&leaf_sig)]);

        let err = verify_leaf_against_fleet_ca(&leaf_der, &ca_der, "host-subca").unwrap_err();
        assert_eq!(err.code, "fleet_ca_verification_failed");
        assert!(err.message.contains("cA=TRUE"));
    }
}
