//! Dual-slot zero-knowledge `owner.bundle.v1.json` envelope and key management.
//!
//! Each bundle wraps the same [`OwnerBundlePlaintext`] independently in two `AES-256-GCM` slots:
//! 1. **Passphrase slot:** `Argon2id` (default `64 MiB, t = 4, p = 1`, validated against strict
//!    allowlisted bounds `64 MiB..=512 MiB`, `t = 2..=10`, `p = 1..=8`).
//! 2. **Recovery slot:** 256-bit `cozy1-...` [`RecoveryKey`] stretched via
//!    `HKDF-SHA256(ikm = recovery_bytes, salt = salt_32b, info = b"cozy-workspace-recovery-v1")`.
//!
//! Both slots authenticate `"cozy.owner.bundle/1\0" || slot_kind || "\0" || kdf_params_canonical`
//! as AAD, and unlock verifies that the outer public keys match the decrypted PQ seeds.
use std::fmt;

use argon2::{Algorithm, Argon2, Params, Version};
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use ml_kem::{DecapsulationKey, EncapsulationKey, Key as KemKey, KeyExport as _, MlKem1024, Seed as KemSeed};
use serde::{Deserialize, Serialize};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

use crate::{
    AES_256_GCM_NONCE_BYTES, AES_256_GCM_TAG_BYTES, Error, ML_DSA_65_PUBLIC_KEY_BYTES,
    ML_DSA_65_SEED_BYTES, ML_KEM_1024_PUBLIC_KEY_BYTES, ML_KEM_1024_SEED_BYTES, RecoveryKey,
    Result, aes_256_gcm_decrypt, aes_256_gcm_encrypt,
    auth::{dsa_public_key_from_seed, mldsa65_key_id, validate_machine_identity_fp},
    fill_random, hkdf_sha256_32,
};

/// Canonical filename for the encrypted owner bundle.
pub const OWNER_BUNDLE_FILE: &str = "owner.bundle.v1.json";
/// Current `owner.bundle.v1.json` format version.
pub const OWNER_BUNDLE_VERSION: u32 = 1;
/// Named cipher suite for `owner.bundle.v1.json`.
pub const OWNER_BUNDLE_SUITE: &str = "argon2id-v19-aes256gcm-v1";
/// Maximum accepted serialized `owner.bundle.v1.json` size (16 KiB).
pub const MAX_OWNER_BUNDLE_BYTES: usize = 16 * 1024;
/// AAD domain separator prefix for owner bundle slots.
pub const OWNER_BUNDLE_AAD_DOMAIN: &[u8] = b"cozy.owner.bundle/1\0";
/// HKDF info label for the workspace recovery slot.
pub const WORKSPACE_RECOVERY_INFO: &[u8] = b"cozy-workspace-recovery-v1";

/// Default browser-safe `Argon2id` memory cost (`64 MiB`, safe on iOS Safari & desktop WASM).
pub const DEFAULT_ARGON2_MEMORY_KIB: u32 = 65_536;
/// Default `Argon2id` time cost (`t = 4`).
pub const DEFAULT_ARGON2_ITERATIONS: u32 = 4;
/// Default `Argon2id` parallelism (`p = 1`).
pub const DEFAULT_ARGON2_LANES: u32 = 1;

/// Minimum allowed `Argon2id` memory cost (`64 MiB`).
pub const MIN_ARGON2_MEMORY_KIB: u32 = 65_536;
/// Maximum allowed `Argon2id` memory cost (`512 MiB`).
pub const MAX_ARGON2_MEMORY_KIB: u32 = 524_288;
/// Minimum allowed `Argon2id` time cost (`t = 2`).
pub const MIN_ARGON2_ITERATIONS: u32 = 2;
/// Maximum allowed `Argon2id` time cost (`t = 10`).
pub const MAX_ARGON2_ITERATIONS: u32 = 10;
/// Minimum allowed `Argon2id` parallelism (`p = 1`).
pub const MIN_ARGON2_LANES: u32 = 1;
/// Maximum allowed `Argon2id` parallelism (`p = 8`).
pub const MAX_ARGON2_LANES: u32 = 8;

const KDF_ARGON2ID: &str = "argon2id";
const KDF_HKDF_SHA256: &str = "hkdf-sha256";
const SLOT_PASSPHRASE: &str = "passphrase";
const SLOT_RECOVERY: &str = "recovery";
const MAX_PASSPHRASE_BYTES: usize = 4096;
const MAX_PLAINTEXT_PAYLOAD_BYTES: usize = 4096;

/// Validated `Argon2id` v19 parameters for the passphrase slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Argon2Params {
    pub memory_kib: u32,
    pub iterations: u32,
    pub lanes: u32,
}

impl Default for Argon2Params {
    fn default() -> Self {
        Self {
            memory_kib: DEFAULT_ARGON2_MEMORY_KIB,
            iterations: DEFAULT_ARGON2_ITERATIONS,
            lanes: DEFAULT_ARGON2_LANES,
        }
    }
}

impl Argon2Params {
    /// Strict production parameter allowlist (`64 MiB..=512 MiB`, `t = 2..=10`, `p = 1..=8`).
    pub fn validate(self) -> Result<()> {
        if !(MIN_ARGON2_MEMORY_KIB..=MAX_ARGON2_MEMORY_KIB).contains(&self.memory_kib)
            || !(MIN_ARGON2_ITERATIONS..=MAX_ARGON2_ITERATIONS).contains(&self.iterations)
            || !(MIN_ARGON2_LANES..=MAX_ARGON2_LANES).contains(&self.lanes)
        {
            return Err(Error::Format("argon2id parameters outside allowed bounds"));
        }
        Params::new(self.memory_kib, self.iterations, self.lanes, Some(32))
            .map(|_| ())
            .map_err(|_| Error::Format("invalid argon2id parameters"))
    }

    fn canonical_str(self) -> String {
        format!(
            "argon2id:v=19:m={}:t={}:p={}",
            self.memory_kib, self.iterations, self.lanes
        )
    }

    #[cfg(test)]
    pub(crate) const fn test_fast() -> Self {
        Self {
            memory_kib: 256,
            iterations: 1,
            lanes: 1,
        }
    }
}

/// Decrypted secret payload stored inside each slot of `owner.bundle.v1.json`.
///
/// Every field is zeroized on drop and redacted in `Debug`. Intentionally does not implement
/// `Serialize` or `Deserialize` so callers cannot inadvertently serialize raw secret seeds.
#[derive(Clone, Zeroize, ZeroizeOnDrop)]
pub struct OwnerBundlePlaintext {
    pub version: u32,
    /// 32-byte workspace master key (`mk_owner`).
    pub mk_owner: [u8; 32],
    /// 32-byte FIPS 204 `ML-DSA-65` seed (`xi`).
    pub dsa_owner_seed: [u8; ML_DSA_65_SEED_BYTES],
    /// 64-byte FIPS 203 `ML-KEM-1024` seed (`d || z`).
    pub kem_owner_seed: [u8; ML_KEM_1024_SEED_BYTES],
    /// Optional `xs-304` pinned workspace machine identity fingerprint.
    pub known_workspace_pin: Option<String>,
}

/// Private wire serializer for [`OwnerBundlePlaintext`] (borrows secrets with zero copies).
#[derive(Serialize)]
struct OwnerBundlePlaintextWireRef<'a> {
    version: u32,
    #[serde(with = "zeroizing_hex_32")]
    mk_owner: &'a [u8; 32],
    #[serde(with = "zeroizing_hex_32")]
    dsa_owner_seed: &'a [u8; ML_DSA_65_SEED_BYTES],
    #[serde(with = "zeroizing_hex_64")]
    kem_owner_seed: &'a [u8; ML_KEM_1024_SEED_BYTES],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    known_workspace_pin: Option<&'a str>,
}

/// Private wire deserializer for [`OwnerBundlePlaintext`] (zeroized on drop).
#[derive(Deserialize, Zeroize, ZeroizeOnDrop)]
#[serde(deny_unknown_fields)]
struct OwnerBundlePlaintextWire {
    version: u32,
    #[serde(with = "zeroizing_hex_32")]
    mk_owner: [u8; 32],
    #[serde(with = "zeroizing_hex_32")]
    dsa_owner_seed: [u8; ML_DSA_65_SEED_BYTES],
    #[serde(with = "zeroizing_hex_64")]
    kem_owner_seed: [u8; ML_KEM_1024_SEED_BYTES],
    #[serde(default)]
    known_workspace_pin: Option<String>,
}

impl fmt::Debug for OwnerBundlePlaintext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnerBundlePlaintext")
            .field("version", &self.version)
            .field("mk_owner", &"[REDACTED]")
            .field("dsa_owner_seed", &"[REDACTED]")
            .field("kem_owner_seed", &"[REDACTED]")
            .field("has_workspace_pin", &self.known_workspace_pin.is_some())
            .finish()
    }
}

/// Unlocked owner key material held strictly in volatile RAM and zeroized on drop.
#[derive(Clone)]
pub struct OwnerKeys {
    plaintext: OwnerBundlePlaintext,
    dsa_public_key: Box<[u8]>,
    kem_public_key: Box<[u8]>,
    dsa_key_id: String,
}

impl ZeroizeOnDrop for OwnerKeys {}

impl fmt::Debug for OwnerKeys {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnerKeys")
            .field("dsa_key_id", &self.dsa_key_id)
            .field("has_workspace_pin", &self.plaintext.known_workspace_pin.is_some())
            .field("secrets", &"[REDACTED]")
            .finish()
    }
}

impl OwnerKeys {
    /// Expands deterministic FIPS 204 `ML-DSA-65` and FIPS 203 `ML-KEM-1024` public keys from
    /// validated [`OwnerBundlePlaintext`].
    pub fn from_plaintext(plaintext: OwnerBundlePlaintext) -> Result<Self> {
        if plaintext.version != OWNER_BUNDLE_VERSION {
            return Err(Error::Unsupported);
        }
        if let Some(pin) = plaintext.known_workspace_pin.as_deref() {
            validate_machine_identity_fp(pin)?;
        }
        let dsa_public_key = dsa_public_key_from_seed(&plaintext.dsa_owner_seed);
        let dsa_key_id = mldsa65_key_id(&dsa_public_key)?;
        let kem_public_key = kem_public_key_from_seed(&plaintext.kem_owner_seed);
        Ok(Self {
            plaintext,
            dsa_public_key: dsa_public_key.into_boxed_slice(),
            kem_public_key: kem_public_key.into_boxed_slice(),
            dsa_key_id,
        })
    }

    /// 32-byte workspace master key (`mk_owner`).
    pub fn mk_owner(&self) -> &[u8; 32] {
        &self.plaintext.mk_owner
    }

    /// 32-byte FIPS 204 `ML-DSA-65` signing seed.
    pub fn dsa_owner_seed(&self) -> &[u8; ML_DSA_65_SEED_BYTES] {
        &self.plaintext.dsa_owner_seed
    }

    /// 64-byte FIPS 203 `ML-KEM-1024` decapsulation seed (`d || z`).
    pub fn kem_owner_seed(&self) -> &[u8; ML_KEM_1024_SEED_BYTES] {
        &self.plaintext.kem_owner_seed
    }

    /// Optional `xs-304` machine identity fingerprint pinned inside the bundle.
    pub fn known_workspace_pin(&self) -> Option<&str> {
        self.plaintext.known_workspace_pin.as_deref()
    }

    /// Raw 1952-byte FIPS 204 `ML-DSA-65` verifying key.
    pub fn dsa_public_key(&self) -> &[u8] {
        &self.dsa_public_key
    }

    /// Raw 1568-byte FIPS 203 `ML-KEM-1024` encapsulation key.
    pub fn kem_public_key(&self) -> &[u8] {
        &self.kem_public_key
    }

    /// Compact `ML-DSA-65` key identifier (`"mldsa65:<16 hex>"`).
    pub fn dsa_key_id(&self) -> &str {
        &self.dsa_key_id
    }

    /// Underlying plaintext payload reference.
    pub fn plaintext(&self) -> &OwnerBundlePlaintext {
        &self.plaintext
    }
}

/// Deterministically derives the raw 1568-byte FIPS 203 `ML-KEM-1024` encapsulation key from a
/// 64-byte seed (`d || z`).
pub fn kem_public_key_from_seed(kem_seed: &[u8; ML_KEM_1024_SEED_BYTES]) -> Vec<u8> {
    let mut seed = KemSeed::from(*kem_seed);
    let dk = DecapsulationKey::<MlKem1024>::from_seed(seed);
    seed.zeroize();
    let ek_bytes = dk.encapsulation_key().to_bytes();
    debug_assert_eq!(ek_bytes.len(), ML_KEM_1024_PUBLIC_KEY_BYTES);
    ek_bytes.as_slice().to_vec()
}

/// Credential accepted to unlock an [`OwnerBundleFile`] during passphrase or recovery rotation.
pub enum BundleCredential<'a> {
    Passphrase(&'a str),
    Recovery(&'a RecoveryKey),
}

impl fmt::Debug for BundleCredential<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Passphrase(_) => "BundleCredential::Passphrase([REDACTED])",
            Self::Recovery(_) => "BundleCredential::Recovery([REDACTED])",
        })
    }
}

/// One authenticated ciphertext slot in `owner.bundle.v1.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WrappedSlot {
    pub kdf: String,
    pub memory_kib: u32,
    pub iterations: u32,
    pub lanes: u32,
    pub salt: String,
    pub nonce: String,
    pub ciphertext: String,
}

impl WrappedSlot {
    fn kdf_params_canonical(&self) -> Result<String> {
        match self.kdf.as_str() {
            KDF_ARGON2ID => Ok(Argon2Params {
                memory_kib: self.memory_kib,
                iterations: self.iterations,
                lanes: self.lanes,
            }
            .canonical_str()),
            KDF_HKDF_SHA256 => Ok("hkdf-sha256:info=cozy-workspace-recovery-v1".to_owned()),
            _ => Err(Error::Unsupported),
        }
    }

    fn validate_with(&self, expected_kdf: &str, enforce_argon2_bounds: bool) -> Result<()> {
        if self.kdf != expected_kdf {
            return Err(Error::Format("unexpected slot KDF"));
        }
        match expected_kdf {
            KDF_ARGON2ID => {
                if enforce_argon2_bounds {
                    Argon2Params {
                        memory_kib: self.memory_kib,
                        iterations: self.iterations,
                        lanes: self.lanes,
                    }
                    .validate()?;
                } else {
                    Params::new(self.memory_kib, self.iterations, self.lanes, Some(32))
                        .map_err(|_| Error::Format("invalid argon2id parameters"))?;
                }
            }
            KDF_HKDF_SHA256 => {
                if self.memory_kib != 0 || self.iterations != 0 || self.lanes != 0 {
                    return Err(Error::Format("recovery slot must have zero argon2id parameters"));
                }
            }
            _ => return Err(Error::Unsupported),
        }
        if self.salt.len() != 64
            || self.nonce.len() != 24
            || !self
                .salt
                .bytes()
                .chain(self.nonce.bytes())
                .all(|b| b.is_ascii_hexdigit())
        {
            return Err(Error::Format("invalid slot salt or nonce"));
        }
        if self.ciphertext.len() > 8192 {
            return Err(Error::Format("slot ciphertext is too large"));
        }
        let decoded = STANDARD
            .decode(&self.ciphertext)
            .map_err(|_| Error::Format("invalid slot ciphertext base64"))?;
        if decoded.len() < AES_256_GCM_TAG_BYTES
            || decoded.len() > MAX_PLAINTEXT_PAYLOAD_BYTES + AES_256_GCM_TAG_BYTES
        {
            return Err(Error::Format("invalid slot ciphertext length"));
        }
        Ok(())
    }
}

/// Ciphertext-only `owner.bundle.v1.json` document safe for untrusted storage and blind
/// replication.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnerBundleFile {
    pub version: u32,
    pub suite: String,
    pub dsa_key_id: String,
    pub dsa_public_key: String,
    pub kem_public_key: String,
    pub passphrase_slot: WrappedSlot,
    pub recovery_slot: WrappedSlot,
}

impl OwnerBundleFile {
    /// Parses and strictly validates an `owner.bundle.v1.json` document from JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_OWNER_BUNDLE_BYTES {
            return Err(Error::Format("owner bundle exceeds maximum allowed size"));
        }
        let value: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|_| Error::Format("invalid owner bundle JSON"))?;
        if value.get("version").and_then(serde_json::Value::as_u64)
            != Some(u64::from(OWNER_BUNDLE_VERSION))
        {
            return Err(Error::Unsupported);
        }
        let bundle: Self =
            serde_json::from_value(value).map_err(|_| Error::Format("invalid owner bundle JSON"))?;
        bundle.validate()?;
        Ok(bundle)
    }

    /// Validates and serializes this bundle to pretty JSON bytes (`<= 16 KiB`).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|_| Error::Format("failed to serialize owner bundle"))?;
        if bytes.len() > MAX_OWNER_BUNDLE_BYTES {
            return Err(Error::Format("owner bundle exceeds maximum allowed size"));
        }
        Ok(bytes)
    }

    /// Validates version, suite, public keys, and both slot headers (including strict `Argon2id`
    /// parameter bounds) before performing any KDF work.
    pub fn validate(&self) -> Result<()> {
        self.validate_inner(true)
    }

    fn validate_inner(&self, enforce_argon2_bounds: bool) -> Result<()> {
        if self.version != OWNER_BUNDLE_VERSION || self.suite != OWNER_BUNDLE_SUITE {
            return Err(Error::Unsupported);
        }
        let dsa_pk = self.dsa_public_key_bytes()?;
        let expected_key_id = mldsa65_key_id(&dsa_pk)?;
        if self.dsa_key_id != expected_key_id {
            return Err(Error::Format("dsa_key_id does not match dsa_public_key"));
        }
        let _kem_pk = self.kem_public_key_bytes()?;
        self.passphrase_slot
            .validate_with(KDF_ARGON2ID, enforce_argon2_bounds)?;
        self.recovery_slot
            .validate_with(KDF_HKDF_SHA256, enforce_argon2_bounds)?;
        Ok(())
    }

    /// Decodes the raw 1952-byte FIPS 204 `ML-DSA-65` public key.
    pub fn dsa_public_key_bytes(&self) -> Result<Vec<u8>> {
        let bytes = URL_SAFE_NO_PAD
            .decode(&self.dsa_public_key)
            .map_err(|_| Error::InvalidDsaPublicKey)?;
        if bytes.len() != ML_DSA_65_PUBLIC_KEY_BYTES {
            return Err(Error::InvalidDsaPublicKey);
        }
        Ok(bytes)
    }

    /// Decodes and validates the raw 1568-byte FIPS 203 `ML-KEM-1024` public key (including the
    /// FIPS 203 modulus check).
    pub fn kem_public_key_bytes(&self) -> Result<Vec<u8>> {
        let bytes = URL_SAFE_NO_PAD
            .decode(&self.kem_public_key)
            .map_err(|_| Error::InvalidKemPublicKey)?;
        if bytes.len() != ML_KEM_1024_PUBLIC_KEY_BYTES {
            return Err(Error::InvalidKemPublicKey);
        }
        let ek_arr: &KemKey<EncapsulationKey<MlKem1024>> = bytes
            .as_slice()
            .try_into()
            .map_err(|_| Error::InvalidKemPublicKey)?;
        let _ = EncapsulationKey::<MlKem1024>::new(ek_arr)
            .map_err(|_| Error::InvalidKemPublicKey)?;
        Ok(bytes)
    }

    /// Compact `ML-DSA-65` key identifier (`"mldsa65:<16 hex>"`).
    pub fn dsa_key_id(&self) -> &str {
        &self.dsa_key_id
    }

    /// Configured `Argon2id` parameters for the passphrase slot.
    pub fn passphrase_kdf_params(&self) -> Argon2Params {
        Argon2Params {
            memory_kib: self.passphrase_slot.memory_kib,
            iterations: self.passphrase_slot.iterations,
            lanes: self.passphrase_slot.lanes,
        }
    }
}

/// Creates a brand-new `owner.bundle.v1.json` with default browser-safe `Argon2id(64 MiB, t=4, p=1)`
/// parameters and a fresh 256-bit `cozy1-...` [`RecoveryKey`].
pub fn create_bundle(
    passphrase: &str,
    known_workspace_pin: Option<String>,
) -> Result<(OwnerBundleFile, RecoveryKey, OwnerKeys)> {
    create_bundle_with_params(passphrase, known_workspace_pin, Argon2Params::default())
}

/// Creates a brand-new `owner.bundle.v1.json` with explicitly validated [`Argon2Params`].
pub fn create_bundle_with_params(
    passphrase: &str,
    known_workspace_pin: Option<String>,
    argon2_params: Argon2Params,
) -> Result<(OwnerBundleFile, RecoveryKey, OwnerKeys)> {
    argon2_params.validate()?;
    create_bundle_inner(passphrase, known_workspace_pin, argon2_params, true)
}

fn create_bundle_inner(
    passphrase: &str,
    known_workspace_pin: Option<String>,
    argon2_params: Argon2Params,
    enforce_argon2_bounds: bool,
) -> Result<(OwnerBundleFile, RecoveryKey, OwnerKeys)> {
    validate_passphrase(passphrase)?;
    if let Some(pin) = known_workspace_pin.as_deref() {
        validate_machine_identity_fp(pin)?;
    }

    let mut mk_owner = Zeroizing::new([0u8; 32]);
    let mut dsa_owner_seed = Zeroizing::new([0u8; ML_DSA_65_SEED_BYTES]);
    let mut kem_owner_seed = Zeroizing::new([0u8; ML_KEM_1024_SEED_BYTES]);
    fill_random(&mut *mk_owner)?;
    fill_random(&mut *dsa_owner_seed)?;
    fill_random(&mut *kem_owner_seed)?;

    let plaintext = OwnerBundlePlaintext {
        version: OWNER_BUNDLE_VERSION,
        mk_owner: *mk_owner,
        dsa_owner_seed: *dsa_owner_seed,
        kem_owner_seed: *kem_owner_seed,
        known_workspace_pin,
    };
    let keys = OwnerKeys::from_plaintext(plaintext)?;
    let recovery_key = RecoveryKey::generate()?;

    let encoded_plaintext = encode_plaintext(&keys.plaintext)?;
    let passphrase_slot = wrap_passphrase_slot(&encoded_plaintext, passphrase, argon2_params)?;
    let recovery_slot = wrap_recovery_slot(&encoded_plaintext, &recovery_key)?;

    let bundle = OwnerBundleFile {
        version: OWNER_BUNDLE_VERSION,
        suite: OWNER_BUNDLE_SUITE.to_owned(),
        dsa_key_id: keys.dsa_key_id.clone(),
        dsa_public_key: URL_SAFE_NO_PAD.encode(&keys.dsa_public_key),
        kem_public_key: URL_SAFE_NO_PAD.encode(&keys.kem_public_key),
        passphrase_slot,
        recovery_slot,
    };
    bundle.validate_inner(enforce_argon2_bounds)?;
    Ok((bundle, recovery_key, keys))
}

/// Unlocks an [`OwnerBundleFile`] using the workspace passphrase slot (`Argon2id` + `AES-256-GCM`).
pub fn unlock_with_passphrase(bundle: &OwnerBundleFile, passphrase: &str) -> Result<OwnerKeys> {
    unlock_with_passphrase_inner(bundle, passphrase, true)
}

fn unlock_with_passphrase_inner(
    bundle: &OwnerBundleFile,
    passphrase: &str,
    enforce_argon2_bounds: bool,
) -> Result<OwnerKeys> {
    bundle.validate_inner(enforce_argon2_bounds)?;
    validate_passphrase(passphrase)?;
    let salt = decode_salt_32(&bundle.passphrase_slot.salt)?;
    let nonce = decode_nonce_12(&bundle.passphrase_slot.nonce)?;
    let params = bundle.passphrase_kdf_params();
    let kek = derive_argon2id_kek(passphrase, &salt, params)?;
    let aad = build_slot_aad(SLOT_PASSPHRASE, &bundle.passphrase_slot.kdf_params_canonical()?);
    let ct = STANDARD
        .decode(&bundle.passphrase_slot.ciphertext)
        .map_err(|_| Error::Unlock)?;
    let pt_bytes = aes_256_gcm_decrypt(&kek, &nonce, &aad, &ct, Error::Unlock)?;
    decode_and_verify_keys(bundle, &pt_bytes)
}

/// Unlocks an [`OwnerBundleFile`] using the 256-bit `cozy1-...` recovery key slot
/// (`HKDF-SHA256` + `AES-256-GCM`, 0 MiB RAM).
pub fn unlock_with_recovery(
    bundle: &OwnerBundleFile,
    recovery_key: &RecoveryKey,
) -> Result<OwnerKeys> {
    unlock_with_recovery_inner(bundle, recovery_key, true)
}

fn unlock_with_recovery_inner(
    bundle: &OwnerBundleFile,
    recovery_key: &RecoveryKey,
    enforce_argon2_bounds: bool,
) -> Result<OwnerKeys> {
    bundle.validate_inner(enforce_argon2_bounds)?;
    let salt = decode_salt_32(&bundle.recovery_slot.salt)?;
    let nonce = decode_nonce_12(&bundle.recovery_slot.nonce)?;
    let kek = hkdf_sha256_32(recovery_key.as_bytes(), &salt, WORKSPACE_RECOVERY_INFO)?;
    let aad = build_slot_aad(SLOT_RECOVERY, &bundle.recovery_slot.kdf_params_canonical()?);
    let ct = STANDARD
        .decode(&bundle.recovery_slot.ciphertext)
        .map_err(|_| Error::Unlock)?;
    let pt_bytes = aes_256_gcm_decrypt(&kek, &nonce, &aad, &ct, Error::Unlock)?;
    decode_and_verify_keys(bundle, &pt_bytes)
}

/// Re-wraps the passphrase slot with `new_passphrase` after authenticating with either the
/// existing passphrase or the recovery key, preserving the existing slot's [`Argon2Params`] as
/// well as identical `mk_owner`, `DSA_owner`, `KEM_owner`, and `recovery_slot`.
pub fn rotate_passphrase(
    bundle: &OwnerBundleFile,
    credential: BundleCredential<'_>,
    new_passphrase: &str,
) -> Result<OwnerBundleFile> {
    let existing_params = bundle.passphrase_kdf_params();
    rotate_passphrase_with_params(bundle, credential, new_passphrase, existing_params)
}

/// Re-wraps the passphrase slot with `new_passphrase` and explicitly validated [`Argon2Params`]
/// after authenticating with either the existing passphrase or the recovery key, preserving
/// identical `mk_owner`, `DSA_owner`, `KEM_owner`, and `recovery_slot`.
pub fn rotate_passphrase_with_params(
    bundle: &OwnerBundleFile,
    credential: BundleCredential<'_>,
    new_passphrase: &str,
    new_params: Argon2Params,
) -> Result<OwnerBundleFile> {
    rotate_passphrase_inner(bundle, credential, new_passphrase, new_params, true)
}

fn rotate_passphrase_inner(
    bundle: &OwnerBundleFile,
    credential: BundleCredential<'_>,
    new_passphrase: &str,
    new_params: Argon2Params,
    enforce_argon2_bounds: bool,
) -> Result<OwnerBundleFile> {
    if enforce_argon2_bounds {
        new_params.validate()?;
    }
    validate_passphrase(new_passphrase)?;
    let keys = match credential {
        BundleCredential::Passphrase(old) => {
            unlock_with_passphrase_inner(bundle, old, enforce_argon2_bounds)?
        }
        BundleCredential::Recovery(rec) => {
            unlock_with_recovery_inner(bundle, rec, enforce_argon2_bounds)?
        }
    };
    let encoded_plaintext = encode_plaintext(&keys.plaintext)?;
    let new_passphrase_slot = wrap_passphrase_slot(&encoded_plaintext, new_passphrase, new_params)?;
    let mut updated = bundle.clone();
    updated.passphrase_slot = new_passphrase_slot;
    updated.validate_inner(enforce_argon2_bounds)?;
    Ok(updated)
}

/// Replaces only the recovery slot with a fresh 256-bit `cozy1-...` [`RecoveryKey`], preserving
/// identical `mk_owner`, `DSA_owner`, `KEM_owner`, and `passphrase_slot`.
pub fn rotate_recovery_key(
    bundle: &OwnerBundleFile,
    credential: BundleCredential<'_>,
) -> Result<(OwnerBundleFile, RecoveryKey)> {
    rotate_recovery_key_inner(bundle, credential, true)
}

fn rotate_recovery_key_inner(
    bundle: &OwnerBundleFile,
    credential: BundleCredential<'_>,
    enforce_argon2_bounds: bool,
) -> Result<(OwnerBundleFile, RecoveryKey)> {
    let keys = match credential {
        BundleCredential::Passphrase(pass) => {
            unlock_with_passphrase_inner(bundle, pass, enforce_argon2_bounds)?
        }
        BundleCredential::Recovery(rec) => {
            unlock_with_recovery_inner(bundle, rec, enforce_argon2_bounds)?
        }
    };
    let new_recovery = RecoveryKey::generate()?;
    let encoded_plaintext = encode_plaintext(&keys.plaintext)?;
    let new_recovery_slot = wrap_recovery_slot(&encoded_plaintext, &new_recovery)?;
    let mut updated = bundle.clone();
    updated.recovery_slot = new_recovery_slot;
    updated.validate_inner(enforce_argon2_bounds)?;
    Ok((updated, new_recovery))
}

fn build_slot_aad(slot_kind: &str, kdf_params_canonical: &str) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        OWNER_BUNDLE_AAD_DOMAIN.len() + slot_kind.len() + 1 + kdf_params_canonical.len(),
    );
    aad.extend_from_slice(OWNER_BUNDLE_AAD_DOMAIN);
    aad.extend_from_slice(slot_kind.as_bytes());
    aad.push(0);
    aad.extend_from_slice(kdf_params_canonical.as_bytes());
    aad
}

fn validate_passphrase(passphrase: &str) -> Result<()> {
    if passphrase.is_empty() {
        return Err(Error::EmptyPassphrase);
    }
    if passphrase.len() > MAX_PASSPHRASE_BYTES {
        return Err(Error::Format("passphrase exceeds maximum length"));
    }
    Ok(())
}

fn encode_plaintext(plaintext: &OwnerBundlePlaintext) -> Result<Zeroizing<Vec<u8>>> {
    let wire = OwnerBundlePlaintextWireRef {
        version: plaintext.version,
        mk_owner: &plaintext.mk_owner,
        dsa_owner_seed: &plaintext.dsa_owner_seed,
        kem_owner_seed: &plaintext.kem_owner_seed,
        known_workspace_pin: plaintext.known_workspace_pin.as_deref(),
    };
    // Pre-allocate full max payload capacity so `serde_json` never reallocates and frees an
    // unzeroized intermediate heap buffer containing secret hex material.
    let mut encoded = Zeroizing::new(Vec::with_capacity(MAX_PLAINTEXT_PAYLOAD_BYTES));
    serde_json::to_writer(&mut *encoded, &wire)
        .map_err(|_| Error::Format("cannot serialize plaintext"))?;
    if encoded.len() > MAX_PLAINTEXT_PAYLOAD_BYTES {
        return Err(Error::Format("bundle plaintext payload exceeds maximum size"));
    }
    Ok(encoded)
}

fn wrap_passphrase_slot(
    encoded_plaintext: &[u8],
    passphrase: &str,
    argon2_params: Argon2Params,
) -> Result<WrappedSlot> {
    let mut salt = [0u8; 32];
    let mut nonce = [0u8; AES_256_GCM_NONCE_BYTES];
    fill_random(&mut salt)?;
    fill_random(&mut nonce)?;
    let kek = derive_argon2id_kek(passphrase, &salt, argon2_params)?;
    let aad = build_slot_aad(SLOT_PASSPHRASE, &argon2_params.canonical_str());
    let ciphertext = aes_256_gcm_encrypt(&kek, &nonce, &aad, encoded_plaintext)?;
    Ok(WrappedSlot {
        kdf: KDF_ARGON2ID.to_owned(),
        memory_kib: argon2_params.memory_kib,
        iterations: argon2_params.iterations,
        lanes: argon2_params.lanes,
        salt: hex::encode(salt),
        nonce: hex::encode(nonce),
        ciphertext: STANDARD.encode(ciphertext),
    })
}

fn wrap_recovery_slot(
    encoded_plaintext: &[u8],
    recovery_key: &RecoveryKey,
) -> Result<WrappedSlot> {
    let mut salt = [0u8; 32];
    let mut nonce = [0u8; AES_256_GCM_NONCE_BYTES];
    fill_random(&mut salt)?;
    fill_random(&mut nonce)?;
    let kek = hkdf_sha256_32(recovery_key.as_bytes(), &salt, WORKSPACE_RECOVERY_INFO)?;
    let slot_meta = WrappedSlot {
        kdf: KDF_HKDF_SHA256.to_owned(),
        memory_kib: 0,
        iterations: 0,
        lanes: 0,
        salt: hex::encode(salt),
        nonce: hex::encode(nonce),
        ciphertext: String::new(),
    };
    let aad = build_slot_aad(SLOT_RECOVERY, &slot_meta.kdf_params_canonical()?);
    let ciphertext = aes_256_gcm_encrypt(&kek, &nonce, &aad, encoded_plaintext)?;
    Ok(WrappedSlot {
        ciphertext: STANDARD.encode(ciphertext),
        ..slot_meta
    })
}

fn derive_argon2id_kek(
    passphrase: &str,
    salt: &[u8; 32],
    params: Argon2Params,
) -> Result<Zeroizing<[u8; 32]>> {
    let argon2_params =
        Params::new(params.memory_kib, params.iterations, params.lanes, Some(32))
            .map_err(|_| Error::Kdf)?;
    // Explicitly own and zeroize the full Argon2id working memory arena on success and error.
    let mut memory = Zeroizing::new(Vec::<argon2::Block>::new());
    memory
        .try_reserve_exact(argon2_params.block_count())
        .map_err(|_| Error::Kdf)?;
    memory.resize(argon2_params.block_count(), argon2::Block::new());
    let mut key = Zeroizing::new([0u8; 32]);
    Argon2::new(Algorithm::Argon2id, Version::V0x13, argon2_params)
        .hash_password_into_with_memory(passphrase.as_bytes(), salt, &mut *key, &mut memory[..])
        .map_err(|_| Error::Kdf)?;
    Ok(key)
}

fn decode_and_verify_keys(bundle: &OwnerBundleFile, pt_bytes: &[u8]) -> Result<OwnerKeys> {
    let mut wire: OwnerBundlePlaintextWire =
        serde_json::from_slice(pt_bytes).map_err(|_| Error::Unlock)?;
    if wire.version != OWNER_BUNDLE_VERSION {
        return Err(Error::Unlock);
    }
    let plaintext = OwnerBundlePlaintext {
        version: wire.version,
        mk_owner: wire.mk_owner,
        dsa_owner_seed: wire.dsa_owner_seed,
        kem_owner_seed: wire.kem_owner_seed,
        known_workspace_pin: wire.known_workspace_pin.take(),
    };
    let keys = OwnerKeys::from_plaintext(plaintext).map_err(|_| Error::Unlock)?;
    let expected_dsa_pk = bundle.dsa_public_key_bytes().map_err(|_| Error::Unlock)?;
    let expected_kem_pk = bundle.kem_public_key_bytes().map_err(|_| Error::Unlock)?;
    if keys.dsa_public_key() != expected_dsa_pk.as_slice()
        || keys.kem_public_key() != expected_kem_pk.as_slice()
        || keys.dsa_key_id() != bundle.dsa_key_id()
    {
        return Err(Error::Unlock);
    }
    Ok(keys)
}

fn decode_salt_32(hex_salt: &str) -> Result<[u8; 32]> {
    let bytes = hex::decode(hex_salt).map_err(|_| Error::Unlock)?;
    bytes.try_into().map_err(|_| Error::Unlock)
}

fn decode_nonce_12(hex_nonce: &str) -> Result<[u8; AES_256_GCM_NONCE_BYTES]> {
    let bytes = hex::decode(hex_nonce).map_err(|_| Error::Unlock)?;
    bytes.try_into().map_err(|_| Error::Unlock)
}

mod zeroizing_hex_32 {
    use serde::{Deserializer, Serializer, de};
    use zeroize::Zeroizing;

    pub(super) fn serialize<S: Serializer>(bytes: &[u8; 32], s: S) -> Result<S::Ok, S::Error> {
        let encoded = Zeroizing::new(hex::encode(bytes));
        s.serialize_str(&encoded)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let encoded = Zeroizing::new(<String as serde::Deserialize>::deserialize(d)?);
        let decoded =
            Zeroizing::new(hex::decode(encoded.as_str()).map_err(de::Error::custom)?);
        decoded
            .as_slice()
            .try_into()
            .map_err(|_| de::Error::custom("expected 32 hex-encoded bytes"))
    }
}

mod zeroizing_hex_64 {
    use serde::{Deserializer, Serializer, de};
    use zeroize::Zeroizing;

    pub(super) fn serialize<S: Serializer>(bytes: &[u8; 64], s: S) -> Result<S::Ok, S::Error> {
        let encoded = Zeroizing::new(hex::encode(bytes));
        s.serialize_str(&encoded)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 64], D::Error> {
        let encoded = Zeroizing::new(<String as serde::Deserialize>::deserialize(d)?);
        let decoded =
            Zeroizing::new(hex::decode(encoded.as_str()).map_err(de::Error::custom)?);
        decoded
            .as_slice()
            .try_into()
            .map_err(|_| de::Error::custom("expected 64 hex-encoded bytes"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_bundle_roundtrip_tamper_and_rotation_invariants() {
        let pin = Some("sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_owned());
        let (bundle, recovery, created) =
            create_bundle_inner("initial-passphrase", pin.clone(), Argon2Params::test_fast(), false)
                .unwrap();

        assert_eq!(created.dsa_public_key().len(), ML_DSA_65_PUBLIC_KEY_BYTES);
        assert_eq!(created.kem_public_key().len(), ML_KEM_1024_PUBLIC_KEY_BYTES);
        assert_eq!(created.known_workspace_pin(), pin.as_deref());

        let by_pass = unlock_with_passphrase_inner(&bundle, "initial-passphrase", false).unwrap();
        let by_rec = unlock_with_recovery_inner(&bundle, &recovery, false).unwrap();
        assert_eq!(by_pass.mk_owner(), created.mk_owner());
        assert_eq!(by_pass.dsa_owner_seed(), created.dsa_owner_seed());
        assert_eq!(by_pass.kem_owner_seed(), created.kem_owner_seed());
        assert_eq!(by_rec.mk_owner(), created.mk_owner());
        assert_eq!(by_rec.dsa_public_key(), created.dsa_public_key());
        assert_eq!(by_rec.kem_public_key(), created.kem_public_key());

        // Wrong credentials fail closed.
        assert_eq!(
            unlock_with_passphrase_inner(&bundle, "wrong-passphrase", false).unwrap_err(),
            Error::Unlock
        );
        let wrong_recovery = RecoveryKey::generate().unwrap();
        assert_eq!(
            unlock_with_recovery_inner(&bundle, &wrong_recovery, false).unwrap_err(),
            Error::Unlock
        );

        // Slot-swap attack fails AAD + KDF validation.
        let mut swapped = bundle.clone();
        swapped.recovery_slot = bundle.passphrase_slot.clone();
        assert!(unlock_with_recovery_inner(&swapped, &recovery, false).is_err());

        // Tampered KDF parameter fails AEAD AAD authentication.
        let mut tampered_kdf = bundle.clone();
        tampered_kdf.passphrase_slot.iterations += 1;
        assert_eq!(
            unlock_with_passphrase_inner(&tampered_kdf, "initial-passphrase", false).unwrap_err(),
            Error::Unlock
        );

        // Tampered outer public key fails closed on unlock.
        let mut tampered_pk = bundle.clone();
        let other_kem = kem_public_key_from_seed(&[0x99u8; 64]);
        tampered_pk.kem_public_key = URL_SAFE_NO_PAD.encode(other_kem);
        assert_eq!(
            unlock_with_recovery_inner(&tampered_pk, &recovery, false).unwrap_err(),
            Error::Unlock
        );

        // Passphrase rotation via old passphrase preserves identical keys & recovery slot.
        let rotated = rotate_passphrase_inner(
            &bundle,
            BundleCredential::Passphrase("initial-passphrase"),
            "rotated-passphrase",
            Argon2Params::test_fast(),
            false,
        )
        .unwrap();
        assert_eq!(rotated.dsa_public_key, bundle.dsa_public_key);
        assert_eq!(rotated.kem_public_key, bundle.kem_public_key);
        assert_eq!(rotated.recovery_slot, bundle.recovery_slot);
        assert_ne!(rotated.passphrase_slot.ciphertext, bundle.passphrase_slot.ciphertext);
        assert_eq!(
            unlock_with_passphrase_inner(&rotated, "initial-passphrase", false).unwrap_err(),
            Error::Unlock
        );
        let unlocked_rot =
            unlock_with_passphrase_inner(&rotated, "rotated-passphrase", false).unwrap();
        assert_eq!(unlocked_rot.dsa_public_key(), created.dsa_public_key());
        assert_eq!(unlocked_rot.kem_public_key(), created.kem_public_key());
        assert_eq!(unlocked_rot.mk_owner(), created.mk_owner());

        // Passphrase rotation via recovery key works identically.
        let recovered_rot = rotate_passphrase_inner(
            &rotated,
            BundleCredential::Recovery(&recovery),
            "post-recovery-pass",
            Argon2Params::test_fast(),
            false,
        )
        .unwrap();
        let unlocked_post =
            unlock_with_passphrase_inner(&recovered_rot, "post-recovery-pass", false).unwrap();
        assert_eq!(unlocked_post.dsa_public_key(), created.dsa_public_key());
        assert_eq!(unlocked_post.kem_public_key(), created.kem_public_key());

        // Recovery key rotation invalidates old recovery key and keeps passphrase intact.
        let (rec_rot, new_recovery) = rotate_recovery_key_inner(
            &recovered_rot,
            BundleCredential::Passphrase("post-recovery-pass"),
            false,
        )
        .unwrap();
        assert_eq!(
            unlock_with_recovery_inner(&rec_rot, &recovery, false).unwrap_err(),
            Error::Unlock
        );
        let unlocked_new_rec = unlock_with_recovery_inner(&rec_rot, &new_recovery, false).unwrap();
        assert_eq!(unlocked_new_rec.mk_owner(), created.mk_owner());
    }

    #[test]
    fn strict_argon2_allowlist_rejects_out_of_bounds_params() {
        let valid_cases = [
            Argon2Params::default(),
            Argon2Params {
                memory_kib: MIN_ARGON2_MEMORY_KIB,
                iterations: MIN_ARGON2_ITERATIONS,
                lanes: MIN_ARGON2_LANES,
            },
            Argon2Params {
                memory_kib: MAX_ARGON2_MEMORY_KIB,
                iterations: MAX_ARGON2_ITERATIONS,
                lanes: MAX_ARGON2_LANES,
            },
        ];
        for params in valid_cases {
            params.validate().unwrap();
        }

        let invalid_cases = [
            Argon2Params {
                memory_kib: MIN_ARGON2_MEMORY_KIB - 1,
                iterations: 4,
                lanes: 1,
            },
            Argon2Params {
                memory_kib: MAX_ARGON2_MEMORY_KIB + 1,
                iterations: 4,
                lanes: 1,
            },
            Argon2Params {
                memory_kib: DEFAULT_ARGON2_MEMORY_KIB,
                iterations: 1,
                lanes: 1,
            },
            Argon2Params {
                memory_kib: DEFAULT_ARGON2_MEMORY_KIB,
                iterations: MAX_ARGON2_ITERATIONS + 1,
                lanes: 1,
            },
            Argon2Params {
                memory_kib: DEFAULT_ARGON2_MEMORY_KIB,
                iterations: 4,
                lanes: 0,
            },
            Argon2Params {
                memory_kib: DEFAULT_ARGON2_MEMORY_KIB,
                iterations: 4,
                lanes: MAX_ARGON2_LANES + 1,
            },
        ];
        for params in invalid_cases {
            assert!(matches!(params.validate(), Err(Error::Format(_))));
        }

        // A bundle crafted with test-fast params is rejected by strict `from_bytes` / `validate`.
        let (fast_bundle, _, _) =
            create_bundle_inner("pw", None, Argon2Params::test_fast(), false).unwrap();
        let raw_json = serde_json::to_vec(&fast_bundle).unwrap();
        assert!(matches!(
            OwnerBundleFile::from_bytes(&raw_json),
            Err(Error::Format(_))
        ));
    }
}
