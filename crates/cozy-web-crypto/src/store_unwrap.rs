//! 1-RTT ephemeral `ML-KEM-1024` store key unwrap and re-encapsulation (`xs-303`).
//!
//! Protocol flow (strictly zero ECC, pure NIST FIPS 203 `ML-KEM-1024` + `HKDF-SHA256` + `AES-256-GCM`):
//! 1. **Owner-wrapped store slot (`WrappedStoreSlot`):** Store key `K_S` (32 B) is sealed under a
//!    KEK derived from `ML-KEM-1024` encapsulation to `KEM_owner_pk` and optional per-project HKDF
//!    salt, authenticated with AAD binding `(account_id, workspace_id, store_id, machine_identity_fp,
//!    project_salt)`.
//! 2. **1-RTT browser open (`unwrap_and_reencapsulate_store_key`):** Inside volatile WASM RAM,
//!    decapsulates `WrappedStoreSlot` using `kem_owner_seed`, verifies AAD and optional per-project
//!    salt, immediately re-encapsulates `K_S` to the VM's one-time `ephemeral_mlkem1024_pk` (bound
//!    to the same AAD plus `SHA-256(ephemeral_mlkem1024_pk)`), and zeroizes `K_S` before returning
//!    [`EphemeralStoreOpen`].
//! 3. **Live VM RAM open (`decapsulate_ephemeral_store_open*`):** Only the live VM holding the
//!    one-time `ephemeral_mlkem1024_sk` in RAM can decapsulate [`EphemeralStoreOpen`] and recover
//!    `K_S`; captured traffic cannot replay an unlock against another session or VM.
use std::fmt;

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use ml_kem::{
    B32, Ciphertext, Decapsulate as _, DecapsulationKey, EncapsulationKey, Key, MlKem1024,
    Seed as KemSeed,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq as _;
use zeroize::{Zeroize as _, ZeroizeOnDrop, Zeroizing};

use crate::{
    AES_256_GCM_NONCE_BYTES, AES_256_GCM_TAG_BYTES, Error, ML_KEM_1024_CIPHERTEXT_BYTES,
    ML_KEM_1024_PUBLIC_KEY_BYTES, ML_KEM_1024_SEED_BYTES, ML_KEM_1024_SHARED_SECRET_BYTES, Result,
    aes_256_gcm_decrypt, aes_256_gcm_encrypt, fill_random, hkdf_sha256_32,
};

/// Length in bytes of a store encryption key `K_S`.
pub const STORE_KEY_BYTES: usize = 32;
/// Format version for [`WrappedStoreSlot`] and [`EphemeralStoreOpen`].
pub const STORE_EXCHANGE_VERSION: u32 = 1;
/// Maximum serialized JSON envelope size for store key exchange payloads (8 KiB).
pub const MAX_STORE_ENVELOPE_BYTES: usize = 8 * 1024;

const OWNER_SLOT_AAD_DOMAIN: &[u8] = b"cozy.store.slot/1\0";
const OWNER_SLOT_SALT_DOMAIN: &[u8] = b"cozy.store.slot.salt/1\0";
const OWNER_SLOT_KEK_INFO: &[u8] = b"cozy.store.slot.kek/1";

const EPHEMERAL_OPEN_AAD_DOMAIN: &[u8] = b"cozy.store.open/1\0";
const EPHEMERAL_OPEN_SALT_DOMAIN: &[u8] = b"cozy.store.open.salt/1\0";
const EPHEMERAL_OPEN_KEK_INFO: &[u8] = b"cozy.store.open.kek/1";

const MAX_CONTEXT_FIELD_BYTES: usize = 256;
const MAX_PROJECT_SALT_BYTES: usize = 256;
const WRAPPED_STORE_KEY_CIPHERTEXT_BYTES: usize = STORE_KEY_BYTES + AES_256_GCM_TAG_BYTES;

/// Redacted, zeroizing 32-byte store key `K_S`.
#[derive(Clone)]
pub struct StoreKey(Zeroizing<[u8; STORE_KEY_BYTES]>);

impl ZeroizeOnDrop for StoreKey {}

impl fmt::Debug for StoreKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StoreKey([REDACTED])")
    }
}

impl StoreKey {
    /// Generates a fresh 32-byte store key from CSPRNG.
    pub fn generate() -> Result<Self> {
        let mut raw = Zeroizing::new([0u8; STORE_KEY_BYTES]);
        fill_random(&mut *raw)?;
        Ok(Self(raw))
    }

    /// Wraps raw 32-byte store key material.
    pub fn from_bytes(bytes: [u8; STORE_KEY_BYTES]) -> Self {
        Self(Zeroizing::new(bytes))
    }

    /// Exposes the raw 32-byte store key slice.
    pub fn as_bytes(&self) -> &[u8; STORE_KEY_BYTES] {
        &self.0
    }
}

/// Authenticated binding context for a project/workspace store key exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreKeyContext<'a> {
    pub account_id: &'a str,
    pub workspace_id: &'a str,
    pub store_id: &'a str,
    pub machine_identity_fp: &'a str,
}

impl StoreKeyContext<'_> {
    /// Validates all context fields (non-empty, bounded, printable ASCII without NUL/control).
    pub fn validate(&self) -> Result<()> {
        validate_context_field(self.account_id, "account_id")?;
        validate_context_field(self.workspace_id, "workspace_id")?;
        validate_context_field(self.store_id, "store_id")?;
        validate_context_field(self.machine_identity_fp, "machine_identity_fp")?;
        Ok(())
    }

    fn append_canonical(&self, out: &mut Vec<u8>) {
        for field in [
            self.account_id,
            self.workspace_id,
            self.store_id,
            self.machine_identity_fp,
        ] {
            out.extend_from_slice(&(field.len() as u32).to_be_bytes());
            out.extend_from_slice(field.as_bytes());
        }
    }
}

/// Store key `K_S` encapsulated to the owner's `ML-KEM-1024` public key (`KEM_owner_pk`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WrappedStoreSlot {
    pub version: u32,
    /// Unpadded base64url-encoded 1568-byte FIPS 203 `ML-KEM-1024` ciphertext.
    pub kem_ciphertext: String,
    /// Hex-encoded 12-byte `AES-256-GCM` nonce.
    pub nonce: String,
    /// Unpadded base64url-encoded 48-byte `AES-256-GCM` ciphertext (`32 B K_S || 16 B tag`).
    pub ciphertext: String,
}

impl WrappedStoreSlot {
    /// Parses and validates a [`WrappedStoreSlot`] from JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_STORE_ENVELOPE_BYTES {
            return Err(Error::Format("wrapped store slot exceeds maximum size"));
        }
        let value: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|_| Error::Format("invalid wrapped store slot JSON"))?;
        if value.get("version").and_then(serde_json::Value::as_u64)
            != Some(u64::from(STORE_EXCHANGE_VERSION))
        {
            return Err(Error::Unsupported);
        }
        let slot: Self = serde_json::from_value(value)
            .map_err(|_| Error::Format("invalid wrapped store slot JSON"))?;
        slot.validate()?;
        Ok(slot)
    }

    /// Validates and serializes this [`WrappedStoreSlot`] to JSON bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|_| Error::Format("failed to serialize wrapped store slot"))
    }

    /// Validates structural bounds and encodings.
    pub fn validate(&self) -> Result<()> {
        if self.version != STORE_EXCHANGE_VERSION {
            return Err(Error::Unsupported);
        }
        let _ = self.kem_ciphertext_bytes()?;
        let _ = decode_nonce(&self.nonce)?;
        let _ = decode_wrapped_ct(&self.ciphertext)?;
        Ok(())
    }

    /// Decodes the raw 1568-byte `ML-KEM-1024` ciphertext.
    pub fn kem_ciphertext_bytes(&self) -> Result<Vec<u8>> {
        decode_kem_ciphertext(&self.kem_ciphertext)
    }
}

/// Replay-proof 1-RTT open payload carrying `K_S` re-encapsulated to a VM's one-time ephemeral
/// `ML-KEM-1024` public key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EphemeralStoreOpen {
    pub version: u32,
    /// Lowercase hex `SHA-256(ephemeral_mlkem1024_pk)`.
    pub ephemeral_pk_sha256: String,
    /// Unpadded base64url-encoded 1568-byte FIPS 203 `ML-KEM-1024` ciphertext.
    pub kem_ciphertext: String,
    /// Hex-encoded 12-byte `AES-256-GCM` nonce.
    pub nonce: String,
    /// Unpadded base64url-encoded 48-byte `AES-256-GCM` ciphertext (`32 B K_S || 16 B tag`).
    pub ciphertext: String,
}

impl EphemeralStoreOpen {
    /// Parses and validates an [`EphemeralStoreOpen`] from JSON bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_STORE_ENVELOPE_BYTES {
            return Err(Error::Format("ephemeral store open exceeds maximum size"));
        }
        let value: serde_json::Value = serde_json::from_slice(bytes)
            .map_err(|_| Error::Format("invalid ephemeral store open JSON"))?;
        if value.get("version").and_then(serde_json::Value::as_u64)
            != Some(u64::from(STORE_EXCHANGE_VERSION))
        {
            return Err(Error::Unsupported);
        }
        let open: Self = serde_json::from_value(value)
            .map_err(|_| Error::Format("invalid ephemeral store open JSON"))?;
        open.validate()?;
        Ok(open)
    }

    /// Validates and serializes this [`EphemeralStoreOpen`] to JSON bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        serde_json::to_vec(self)
            .map_err(|_| Error::Format("failed to serialize ephemeral store open"))
    }

    /// Validates structural bounds and encodings.
    pub fn validate(&self) -> Result<()> {
        if self.version != STORE_EXCHANGE_VERSION {
            return Err(Error::Unsupported);
        }
        let _ = decode_sha256_hex(&self.ephemeral_pk_sha256)?;
        let _ = self.kem_ciphertext_bytes()?;
        let _ = decode_nonce(&self.nonce)?;
        let _ = decode_wrapped_ct(&self.ciphertext)?;
        Ok(())
    }

    /// Decodes the raw 1568-byte `ML-KEM-1024` ciphertext for decapsulation by the live VM.
    pub fn kem_ciphertext_bytes(&self) -> Result<Vec<u8>> {
        decode_kem_ciphertext(&self.kem_ciphertext)
    }
}

/// Performs FIPS 203 `ML-KEM-1024` encapsulation against a raw 1568-byte encapsulation key,
/// returning `(kem_ciphertext [1568 B], shared_secret [32 B])`.
pub fn mlkem1024_encapsulate(
    encapsulation_key_bytes: &[u8],
) -> Result<(Vec<u8>, Zeroizing<[u8; ML_KEM_1024_SHARED_SECRET_BYTES]>)> {
    let ek_arr: &Key<EncapsulationKey<MlKem1024>> = encapsulation_key_bytes
        .try_into()
        .map_err(|_| Error::InvalidKemPublicKey)?;
    let ek = EncapsulationKey::<MlKem1024>::new(ek_arr).map_err(|_| Error::InvalidKemPublicKey)?;
    let mut m_raw = Zeroizing::new([0u8; 32]);
    fill_random(&mut *m_raw)?;
    let mut m = B32::from(*m_raw);
    let (ct, mut ss) = ek.encapsulate_deterministic(&m);
    m.zeroize();
    let mut shared = Zeroizing::new([0u8; ML_KEM_1024_SHARED_SECRET_BYTES]);
    shared.copy_from_slice(ss.as_slice());
    ss.zeroize();
    debug_assert_eq!(ct.len(), ML_KEM_1024_CIPHERTEXT_BYTES);
    Ok((ct.as_slice().to_vec(), shared))
}

/// Performs FIPS 203 `ML-KEM-1024` decapsulation using a 64-byte deterministic seed (`d || z`) and
/// raw 1568-byte ciphertext, returning the 32-byte shared secret.
pub fn mlkem1024_decapsulate(
    kem_seed: &[u8; ML_KEM_1024_SEED_BYTES],
    kem_ciphertext_bytes: &[u8],
) -> Result<Zeroizing<[u8; ML_KEM_1024_SHARED_SECRET_BYTES]>> {
    let ct: &Ciphertext<MlKem1024> = kem_ciphertext_bytes
        .try_into()
        .map_err(|_| Error::InvalidKemCiphertext)?;
    let mut seed = KemSeed::from(*kem_seed);
    let dk = DecapsulationKey::<MlKem1024>::from_seed(seed);
    seed.zeroize();
    let mut ss = dk.decapsulate(ct);
    let mut shared = Zeroizing::new([0u8; ML_KEM_1024_SHARED_SECRET_BYTES]);
    shared.copy_from_slice(ss.as_slice());
    ss.zeroize();
    Ok(shared)
}

/// Wraps a 32-byte [`StoreKey`] to `owner_kem_pk` under `ctx` and optional per-project HKDF salt.
pub fn wrap_store_key_for_owner(
    store_key: &StoreKey,
    owner_kem_pk: &[u8],
    ctx: &StoreKeyContext<'_>,
    project_salt: Option<&[u8]>,
) -> Result<WrappedStoreSlot> {
    ctx.validate()?;
    validate_project_salt(project_salt)?;
    let (kem_ct, shared_secret) = mlkem1024_encapsulate(owner_kem_pk)?;
    wrap_store_key_with_shared_secret(store_key, &kem_ct, &shared_secret, ctx, project_salt)
}

/// Wraps a 32-byte [`StoreKey`] using an externally produced `ML-KEM-1024` `(kem_ciphertext,
/// shared_secret)` pair (for example, from native `aws-lc-rs::kem::EncapsulationKey::encapsulate`).
pub fn wrap_store_key_with_shared_secret(
    store_key: &StoreKey,
    kem_ciphertext: &[u8],
    shared_secret: &[u8; ML_KEM_1024_SHARED_SECRET_BYTES],
    ctx: &StoreKeyContext<'_>,
    project_salt: Option<&[u8]>,
) -> Result<WrappedStoreSlot> {
    ctx.validate()?;
    validate_project_salt(project_salt)?;
    if kem_ciphertext.len() != ML_KEM_1024_CIPHERTEXT_BYTES {
        return Err(Error::InvalidKemCiphertext);
    }
    let kek = derive_owner_slot_kek(shared_secret, kem_ciphertext, project_salt)?;
    let aad = build_owner_slot_aad(ctx, project_salt);
    let mut nonce = [0u8; AES_256_GCM_NONCE_BYTES];
    fill_random(&mut nonce)?;
    let ciphertext = aes_256_gcm_encrypt(&kek, &nonce, &aad, store_key.as_bytes())?;
    debug_assert_eq!(ciphertext.len(), WRAPPED_STORE_KEY_CIPHERTEXT_BYTES);
    Ok(WrappedStoreSlot {
        version: STORE_EXCHANGE_VERSION,
        kem_ciphertext: URL_SAFE_NO_PAD.encode(kem_ciphertext),
        nonce: hex::encode(nonce),
        ciphertext: URL_SAFE_NO_PAD.encode(ciphertext),
    })
}

/// Unwraps store key `K_S` from a [`WrappedStoreSlot`] encapsulated to `KEM_owner_pk`, verifying
/// AAD `(account_id, workspace_id, store_id, machine_identity_fp)` and optional per-project salt.
pub fn unwrap_store_key(
    kem_owner_seed: &[u8; ML_KEM_1024_SEED_BYTES],
    wrapped_slot: &WrappedStoreSlot,
    ctx: &StoreKeyContext<'_>,
    project_salt: Option<&[u8]>,
) -> Result<StoreKey> {
    ctx.validate()?;
    validate_project_salt(project_salt)?;
    wrapped_slot.validate()?;
    let kem_ct = wrapped_slot.kem_ciphertext_bytes()?;
    let nonce = decode_nonce(&wrapped_slot.nonce)?;
    let ct = decode_wrapped_ct(&wrapped_slot.ciphertext)?;
    let shared_secret = mlkem1024_decapsulate(kem_owner_seed, &kem_ct)?;
    let kek = derive_owner_slot_kek(&shared_secret, &kem_ct, project_salt)?;
    let aad = build_owner_slot_aad(ctx, project_salt);
    let pt = aes_256_gcm_decrypt(&kek, &nonce, &aad, &ct, Error::Unwrap)?;
    let raw: [u8; STORE_KEY_BYTES] = pt.as_slice().try_into().map_err(|_| Error::Unwrap)?;
    Ok(StoreKey::from_bytes(raw))
}

/// Encapsulates a 32-byte [`StoreKey`] to a VM's one-time `ephemeral_mlkem1024_pk`, bound to
/// `ctx` and `SHA-256(ephemeral_mlkem1024_pk)` so the payload is replay-proof.
pub fn encapsulate_store_key_for_vm(
    store_key: &StoreKey,
    ctx: &StoreKeyContext<'_>,
    ephemeral_mlkem1024_pk: &[u8],
) -> Result<EphemeralStoreOpen> {
    ctx.validate()?;
    let (kem_ct, shared_secret) = mlkem1024_encapsulate(ephemeral_mlkem1024_pk)?;
    let ephemeral_pk_digest: [u8; 32] = Sha256::digest(ephemeral_mlkem1024_pk).into();
    let kek = derive_ephemeral_open_kek(&shared_secret, &ephemeral_pk_digest, &kem_ct)?;
    let aad = build_ephemeral_open_aad(ctx, &ephemeral_pk_digest);
    let mut nonce = [0u8; AES_256_GCM_NONCE_BYTES];
    fill_random(&mut nonce)?;
    let ciphertext = aes_256_gcm_encrypt(&kek, &nonce, &aad, store_key.as_bytes())?;
    debug_assert_eq!(ciphertext.len(), WRAPPED_STORE_KEY_CIPHERTEXT_BYTES);
    Ok(EphemeralStoreOpen {
        version: STORE_EXCHANGE_VERSION,
        ephemeral_pk_sha256: hex::encode(ephemeral_pk_digest),
        kem_ciphertext: URL_SAFE_NO_PAD.encode(kem_ct),
        nonce: hex::encode(nonce),
        ciphertext: URL_SAFE_NO_PAD.encode(ciphertext),
    })
}

/// Executes the complete 1-RTT browser-side `xs-303` open exchange:
/// unwraps `K_S` from `wrapped_slot` using `kem_owner_seed` and immediately re-encapsulates `K_S`
/// to the live VM's one-time `ephemeral_mlkem1024_pk`, zeroizing `K_S` before returning.
pub fn unwrap_and_reencapsulate_store_key(
    kem_owner_seed: &[u8; ML_KEM_1024_SEED_BYTES],
    wrapped_slot: &WrappedStoreSlot,
    ctx: &StoreKeyContext<'_>,
    project_salt: Option<&[u8]>,
    ephemeral_mlkem1024_pk: &[u8],
) -> Result<EphemeralStoreOpen> {
    let store_key = unwrap_store_key(kem_owner_seed, wrapped_slot, ctx, project_salt)?;
    encapsulate_store_key_for_vm(&store_key, ctx, ephemeral_mlkem1024_pk)
}

/// Decapsulates an [`EphemeralStoreOpen`] using a pure-Rust `ML-KEM-1024` 64-byte ephemeral seed.
pub fn decapsulate_ephemeral_store_open(
    ephemeral_kem_seed: &[u8; ML_KEM_1024_SEED_BYTES],
    open: &EphemeralStoreOpen,
    ctx: &StoreKeyContext<'_>,
) -> Result<StoreKey> {
    let ephemeral_pk = crate::bundle::kem_public_key_from_seed(ephemeral_kem_seed);
    let kem_ct = open.kem_ciphertext_bytes()?;
    let shared_secret = mlkem1024_decapsulate(ephemeral_kem_seed, &kem_ct)?;
    decapsulate_ephemeral_store_open_with_shared_secret(&ephemeral_pk, &shared_secret, open, ctx)
}

/// Opens an [`EphemeralStoreOpen`] using a shared secret decapsulated externally (for example, by
/// an in-VM native server running `aws-lc-rs::kem::DecapsulationKey::decapsulate`).
pub fn decapsulate_ephemeral_store_open_with_shared_secret(
    ephemeral_mlkem1024_pk: &[u8],
    shared_secret: &[u8; ML_KEM_1024_SHARED_SECRET_BYTES],
    open: &EphemeralStoreOpen,
    ctx: &StoreKeyContext<'_>,
) -> Result<StoreKey> {
    ctx.validate()?;
    open.validate()?;
    if ephemeral_mlkem1024_pk.len() != ML_KEM_1024_PUBLIC_KEY_BYTES {
        return Err(Error::InvalidKemPublicKey);
    }
    let expected_digest: [u8; 32] = Sha256::digest(ephemeral_mlkem1024_pk).into();
    let advertised_digest = decode_sha256_hex(&open.ephemeral_pk_sha256)?;
    if !bool::from(expected_digest.ct_eq(&advertised_digest)) {
        return Err(Error::Unwrap);
    }
    let kem_ct = open.kem_ciphertext_bytes()?;
    let nonce = decode_nonce(&open.nonce)?;
    let ct = decode_wrapped_ct(&open.ciphertext)?;
    let kek = derive_ephemeral_open_kek(shared_secret, &expected_digest, &kem_ct)?;
    let aad = build_ephemeral_open_aad(ctx, &expected_digest);
    let pt = aes_256_gcm_decrypt(&kek, &nonce, &aad, &ct, Error::Unwrap)?;
    let raw: [u8; STORE_KEY_BYTES] = pt.as_slice().try_into().map_err(|_| Error::Unwrap)?;
    Ok(StoreKey::from_bytes(raw))
}

fn derive_owner_slot_kek(
    shared_secret: &[u8; ML_KEM_1024_SHARED_SECRET_BYTES],
    kem_ciphertext: &[u8],
    project_salt: Option<&[u8]>,
) -> Result<Zeroizing<[u8; 32]>> {
    let mut salt_hasher = Sha256::new();
    salt_hasher.update(OWNER_SLOT_SALT_DOMAIN);
    salt_hasher.update(kem_ciphertext);
    match project_salt {
        None => salt_hasher.update([0u8]),
        Some(ps) => {
            salt_hasher.update([1u8]);
            salt_hasher.update((ps.len() as u32).to_be_bytes());
            salt_hasher.update(ps);
        }
    }
    let salt: [u8; 32] = salt_hasher.finalize().into();
    hkdf_sha256_32(shared_secret, &salt, OWNER_SLOT_KEK_INFO)
}

fn build_owner_slot_aad(ctx: &StoreKeyContext<'_>, project_salt: Option<&[u8]>) -> Vec<u8> {
    let salt_extra = project_salt.map_or(1, |s| 1 + 4 + s.len());
    let mut aad = Vec::with_capacity(
        OWNER_SLOT_AAD_DOMAIN.len()
            + 16
            + ctx.account_id.len()
            + ctx.workspace_id.len()
            + ctx.store_id.len()
            + ctx.machine_identity_fp.len()
            + salt_extra,
    );
    aad.extend_from_slice(OWNER_SLOT_AAD_DOMAIN);
    ctx.append_canonical(&mut aad);
    match project_salt {
        None => aad.push(0),
        Some(ps) => {
            aad.push(1);
            aad.extend_from_slice(&(ps.len() as u32).to_be_bytes());
            aad.extend_from_slice(ps);
        }
    }
    aad
}

fn derive_ephemeral_open_kek(
    shared_secret: &[u8; ML_KEM_1024_SHARED_SECRET_BYTES],
    ephemeral_pk_digest: &[u8; 32],
    kem_ciphertext: &[u8],
) -> Result<Zeroizing<[u8; 32]>> {
    let mut salt_hasher = Sha256::new();
    salt_hasher.update(EPHEMERAL_OPEN_SALT_DOMAIN);
    salt_hasher.update(ephemeral_pk_digest);
    salt_hasher.update(kem_ciphertext);
    let salt: [u8; 32] = salt_hasher.finalize().into();
    hkdf_sha256_32(shared_secret, &salt, EPHEMERAL_OPEN_KEK_INFO)
}

fn build_ephemeral_open_aad(ctx: &StoreKeyContext<'_>, ephemeral_pk_digest: &[u8; 32]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(
        EPHEMERAL_OPEN_AAD_DOMAIN.len()
            + 16
            + ctx.account_id.len()
            + ctx.workspace_id.len()
            + ctx.store_id.len()
            + ctx.machine_identity_fp.len()
            + 32,
    );
    aad.extend_from_slice(EPHEMERAL_OPEN_AAD_DOMAIN);
    ctx.append_canonical(&mut aad);
    aad.extend_from_slice(ephemeral_pk_digest);
    aad
}

fn validate_context_field(value: &str, _name: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_CONTEXT_FIELD_BYTES {
        return Err(Error::Format("store key context field must be 1..=256 bytes"));
    }
    if !value.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(Error::Format(
            "store key context field must contain printable ASCII without whitespace or NUL",
        ));
    }
    Ok(())
}

fn validate_project_salt(project_salt: Option<&[u8]>) -> Result<()> {
    if let Some(ps) = project_salt
        && (ps.is_empty() || ps.len() > MAX_PROJECT_SALT_BYTES)
    {
        return Err(Error::Format("project salt must be 1..=256 bytes when present"));
    }
    Ok(())
}

fn decode_kem_ciphertext(b64: &str) -> Result<Vec<u8>> {
    let bytes = URL_SAFE_NO_PAD
        .decode(b64)
        .map_err(|_| Error::InvalidKemCiphertext)?;
    if bytes.len() != ML_KEM_1024_CIPHERTEXT_BYTES {
        return Err(Error::InvalidKemCiphertext);
    }
    Ok(bytes)
}

fn decode_nonce(hex_nonce: &str) -> Result<[u8; AES_256_GCM_NONCE_BYTES]> {
    if hex_nonce.len() != AES_256_GCM_NONCE_BYTES * 2 {
        return Err(Error::Format("invalid store envelope nonce length"));
    }
    let bytes = hex::decode(hex_nonce).map_err(|_| Error::Format("invalid store envelope nonce"))?;
    bytes
        .try_into()
        .map_err(|_| Error::Format("invalid store envelope nonce length"))
}

fn decode_wrapped_ct(b64: &str) -> Result<Vec<u8>> {
    let bytes = URL_SAFE_NO_PAD
        .decode(b64)
        .map_err(|_| Error::Format("invalid store envelope ciphertext"))?;
    if bytes.len() != WRAPPED_STORE_KEY_CIPHERTEXT_BYTES {
        return Err(Error::Format("invalid store envelope ciphertext length"));
    }
    Ok(bytes)
}

fn decode_sha256_hex(hex_digest: &str) -> Result<[u8; 32]> {
    if hex_digest.len() != 64 {
        return Err(Error::Format("invalid sha256 digest length"));
    }
    let bytes = hex::decode(hex_digest).map_err(|_| Error::Format("invalid sha256 hex digest"))?;
    bytes
        .try_into()
        .map_err(|_| Error::Format("invalid sha256 digest length"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::kem_public_key_from_seed;

    #[test]
    fn one_rtt_store_unwrap_reencap_with_and_without_project_salt() {
        let owner_seed = [0x11u8; ML_KEM_1024_SEED_BYTES];
        let owner_pk = kem_public_key_from_seed(&owner_seed);
        let vm_ephemeral_seed = [0x22u8; ML_KEM_1024_SEED_BYTES];
        let vm_ephemeral_pk = kem_public_key_from_seed(&vm_ephemeral_seed);
        let store_key = StoreKey::generate().unwrap();
        let ctx = StoreKeyContext {
            account_id: "acct_01",
            workspace_id: "ws_01",
            store_id: "proj_01",
            machine_identity_fp: "sha256:abcdef0123456789",
        };

        for salt in [None, Some(b"per-project-hkdf-salt-32-bytes!!".as_slice())] {
            let slot = wrap_store_key_for_owner(&store_key, &owner_pk, &ctx, salt).unwrap();
            let slot_json = slot.to_bytes().unwrap();
            let parsed_slot = WrappedStoreSlot::from_bytes(&slot_json).unwrap();

            let open = unwrap_and_reencapsulate_store_key(
                &owner_seed,
                &parsed_slot,
                &ctx,
                salt,
                &vm_ephemeral_pk,
            )
            .unwrap();
            let open_json = open.to_bytes().unwrap();
            let parsed_open = EphemeralStoreOpen::from_bytes(&open_json).unwrap();

            let recovered =
                decapsulate_ephemeral_store_open(&vm_ephemeral_seed, &parsed_open, &ctx).unwrap();
            assert_eq!(recovered.as_bytes(), store_key.as_bytes());

            // Wrong project salt (present vs absent or flipped byte) fails closed.
            let wrong_salt = match salt {
                None => Some(b"unexpected-salt".as_slice()),
                Some(_) => None,
            };
            assert_eq!(
                unwrap_store_key(&owner_seed, &parsed_slot, &ctx, wrong_salt).unwrap_err(),
                Error::Unwrap
            );

            // Wrong AAD context fails closed on both unwrap and ephemeral open.
            let wrong_ctx = StoreKeyContext {
                store_id: "proj_02",
                ..ctx
            };
            assert_eq!(
                unwrap_store_key(&owner_seed, &parsed_slot, &wrong_ctx, salt).unwrap_err(),
                Error::Unwrap
            );
            assert_eq!(
                decapsulate_ephemeral_store_open(&vm_ephemeral_seed, &parsed_open, &wrong_ctx)
                    .unwrap_err(),
                Error::Unwrap
            );

            // Replay against a different ephemeral VM key fails closed.
            let other_vm_seed = [0x33u8; ML_KEM_1024_SEED_BYTES];
            assert_eq!(
                decapsulate_ephemeral_store_open(&other_vm_seed, &parsed_open, &ctx).unwrap_err(),
                Error::Unwrap
            );
        }
    }
}
